"""LiteLLM error -> episode ending (spec §6.6; defect 8). No network."""
import json

import pytest
from litellm import exceptions as llm_exc

from harness.errors import (
    AgentTermination, ContextOverflow, EmptyAgentResponse, InfraError, ModelError,
    classify_llm_error,
)

KW = {"model": "m", "llm_provider": "hosted_vllm"}


@pytest.mark.parametrize("exc", [
    llm_exc.ContextWindowExceededError(message="too long", **KW),
    llm_exc.BadRequestError(message="This model's maximum context length is 40960 tokens.", **KW),
    llm_exc.BadRequestError(
        message="The decoder prompt (length 41000) is longer than the maximum model length of 40960.",
        **KW),
])
def test_context_overflow(exc):
    out = classify_llm_error(exc)
    assert isinstance(out, ContextOverflow)
    assert (out.label, out.reason, out.retryable) == (
        "context_window_exceeded", "CONTEXT_WINDOW_EXCEEDED", False)


@pytest.mark.parametrize("exc", [
    llm_exc.APIConnectionError(message="connection refused", **KW),
    llm_exc.Timeout(message="timed out after 300 s", **KW),
    llm_exc.InternalServerError(message="500", **KW),
    llm_exc.ServiceUnavailableError(message="503", **KW),
    llm_exc.BadGatewayError(message="502", **KW),
    ConnectionResetError("reset by peer"),
])
def test_infrastructure_errors_are_retryable(exc):
    out = classify_llm_error(exc)
    assert isinstance(out, InfraError)
    assert (out.label, out.reason, out.retryable) == (
        "infrastructure_error", "INFRASTRUCTURE_ERROR", True)


def test_malformed_tool_arguments_are_a_final_model_error():
    try:
        json.loads("{not json")
    except json.JSONDecodeError as e:
        out = classify_llm_error(e)
    assert isinstance(out, ModelError)
    assert (out.label, out.reason, out.retryable) == ("agent_error", "AGENT_ERROR", False)


@pytest.mark.parametrize("exc", [
    llm_exc.BadRequestError(message="Invalid tool schema", **KW),
    llm_exc.AuthenticationError(message="bad key", **KW),
    KeyError("harness bug"),
])
def test_unrecognized_errors_are_not_swallowed(exc):
    assert classify_llm_error(exc) is None


def test_empty_reply_label():
    e = EmptyAgentResponse("empty")
    assert isinstance(e, AgentTermination)
    assert (e.label, e.reason, e.retryable) == ("agent_empty", "AGENT_ERROR", False)
