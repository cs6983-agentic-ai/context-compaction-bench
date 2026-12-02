"""LiteLLM error -> episode ending (spec §6.6; defect 8). No network."""

import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import litellm
import pytest
from litellm import exceptions as llm_exc

from harness.errors import (
    AgentTermination,
    ContextOverflow,
    EmptyAgentResponse,
    InfraError,
    ModelError,
    classify_llm_error,
)

KW = {"model": "m", "llm_provider": "hosted_vllm"}


@pytest.mark.parametrize(
    "exc",
    [
        llm_exc.ContextWindowExceededError(message="too long", **KW),
        llm_exc.BadRequestError(
            message="This model's maximum context length is 40960 tokens.", **KW
        ),
        llm_exc.BadRequestError(
            message="The decoder prompt (length 41000) is longer than the maximum model length of 40960.",
            **KW,
        ),
    ],
)
def test_context_overflow(exc):
    out = classify_llm_error(exc)
    assert isinstance(out, ContextOverflow)
    assert (out.label, out.reason, out.retryable) == (
        "context_window_exceeded",
        "CONTEXT_WINDOW_EXCEEDED",
        False,
    )


@pytest.mark.parametrize(
    "exc",
    [
        llm_exc.Timeout(message="timed out after 300 s", **KW),
        ConnectionResetError("reset by peer"),
        TimeoutError("timed out"),
    ],
)
def test_infrastructure_errors_are_retryable(exc):
    out = classify_llm_error(exc)
    assert isinstance(out, InfraError)
    assert (out.label, out.reason, out.retryable) == (
        "infrastructure_error",
        "INFRASTRUCTURE_ERROR",
        True,
    )


def test_malformed_tool_arguments_are_a_final_model_error():
    try:
        json.loads("{not json")
    except json.JSONDecodeError as e:
        out = classify_llm_error(e)
    assert isinstance(out, ModelError)
    assert (out.label, out.reason, out.retryable) == ("agent_error", "AGENT_ERROR", False)


@pytest.mark.parametrize(
    "exc",
    [
        llm_exc.AuthenticationError(message="bad key", **KW),
        llm_exc.NotFoundError(message="no such model", **KW),
        KeyError("harness bug"),
    ],
)
def test_unrecognized_errors_are_not_swallowed(exc):
    assert classify_llm_error(exc) is None


@pytest.mark.parametrize(
    "exc",
    [
        # Wrapper classes with no underlying network cause: LiteLLM's label alone is not
        # evidence of an infrastructure failure.
        llm_exc.APIConnectionError(message="connection refused", **KW),
        llm_exc.InternalServerError(message="500", **KW),
        llm_exc.ServiceUnavailableError(message="503", **KW),
        llm_exc.BadGatewayError(message="502", **KW),
        llm_exc.BadRequestError(message="Invalid tool schema", **KW),
    ],
)
def test_wrapper_class_without_cause_is_a_final_agent_error(exc):
    out = classify_llm_error(exc)
    assert isinstance(out, AgentTermination)
    assert (out.label, out.retryable) == ("agent_error", False)


def test_empty_reply_label():
    e = EmptyAgentResponse("empty")
    assert isinstance(e, AgentTermination)
    assert (e.label, e.reason, e.retryable) == ("agent_empty", "AGENT_ERROR", False)


# --------------------------------------------------------------------------- #
# Classification by the underlying cause, not LiteLLM's wrapper class (fp4-1ey.8 #1).
# LiteLLM wraps an exception it does not recognise as InternalServerError(500), and wraps
# "connection refused" the same way, so only the cause chain tells them apart.
# --------------------------------------------------------------------------- #

MSG = [{"role": "user", "content": "hi"}]


def _raised(**kw):
    try:
        litellm.completion(messages=MSG, num_retries=0, **kw)
    except Exception as e:  # noqa: BLE001
        return e
    raise AssertionError("litellm.completion did not raise")


@pytest.mark.parametrize(
    "inner",
    [Exception("boom"), ValueError("bad"), KeyError("k"), RuntimeError("Connection refused")],
)
def test_unknown_exception_wrapped_as_500_is_a_final_agent_error(inner):
    exc = _raised(model="hosted_vllm/m", mock_response=inner)
    assert isinstance(exc, llm_exc.InternalServerError) and exc.status_code == 500
    out = classify_llm_error(exc)
    assert isinstance(out, AgentTermination) and not isinstance(out, InfraError)
    assert (out.label, out.reason, out.retryable) == ("agent_error", "AGENT_ERROR", False)


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def test_connection_refused_is_retryable_although_litellm_calls_it_500():
    exc = _raised(model="hosted_vllm/m", api_base=f"http://127.0.0.1:{_free_port()}/v1", timeout=5)
    assert isinstance(exc, llm_exc.InternalServerError)  # LiteLLM's label
    assert isinstance(classify_llm_error(exc), InfraError)


def test_ollama_connection_refused_is_retryable():
    exc = _raised(model="ollama_chat/m", api_base=f"http://127.0.0.1:{_free_port()}", timeout=5)
    assert isinstance(classify_llm_error(exc), InfraError)


@pytest.fixture
def http_server():
    """A local OpenAI-compatible endpoint that answers every POST with `state['code']`
    after `state['sleep']` seconds."""
    state = {"code": 500, "sleep": 0.0}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers.get("content-length", 0)))
            threading.Event().wait(state["sleep"])
            body = json.dumps({"error": {"message": f"status {state['code']}"}}).encode()
            self.send_response(state["code"])
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    state["base"] = f"http://127.0.0.1:{srv.server_port}/v1"
    yield state
    srv.shutdown()
    srv.server_close()


@pytest.mark.parametrize("code", [500, 502, 503, 504, 429])
def test_real_server_5xx_and_429_are_retryable(http_server, code):
    http_server["code"] = code
    exc = _raised(model="hosted_vllm/m", api_base=http_server["base"], timeout=5)
    assert isinstance(classify_llm_error(exc), InfraError)


@pytest.mark.parametrize("code", [400, 422])
def test_real_server_4xx_is_a_final_agent_error(http_server, code):
    http_server["code"] = code
    exc = _raised(model="hosted_vllm/m", api_base=http_server["base"], timeout=5)
    out = classify_llm_error(exc)
    assert isinstance(out, AgentTermination) and not out.retryable
    assert out.label == "agent_error"


@pytest.mark.parametrize("code", [401, 403, 404])
def test_real_server_config_errors_surface(http_server, code):
    http_server["code"] = code
    exc = _raised(model="hosted_vllm/m", api_base=http_server["base"], timeout=5)
    assert classify_llm_error(exc) is None


def test_read_timeout_is_retryable(http_server):
    http_server["code"], http_server["sleep"] = 200, 2.0
    exc = _raised(model="hosted_vllm/m", api_base=http_server["base"], timeout=0.5)
    assert isinstance(classify_llm_error(exc), InfraError)
