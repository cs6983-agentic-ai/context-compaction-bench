"""fp4-35k.32: Ollama's qwen3.5 thinks by default, so its reply lands in `thinking` and the
message content is '' (the simulator's first turn crashed τ², L3/L4 summaries came back empty).
`harness.run` turns thinking off for Ollama only. These tests read the request bodies LiteLLM
actually sends, to a local stand-in server, with and without the switch."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import litellm
import pytest
from litellm.llms.ollama.chat.transformation import OllamaChatConfig

from harness import run as run_cli

OLLAMA_REPLY = {
    "model": "m",
    "created_at": "2026-11-27T00:00:00Z",
    "done": True,
    "message": {"role": "assistant", "content": "hi"},
    "prompt_eval_count": 1,
    "eval_count": 1,
}
OPENAI_REPLY = {
    "id": "x",
    "object": "chat.completion",
    "created": 0,
    "model": "m",
    "choices": [
        {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "hi"}}
    ],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
}


@pytest.fixture
def server():
    """127.0.0.1 server answering Ollama's /api/chat and OpenAI's /v1/chat/completions;
    `bodies` collects each request's JSON body."""
    bodies = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            bodies.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            out = json.dumps(
                OLLAMA_REPLY if self.path.endswith("/api/chat") else OPENAI_REPLY
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, *args):
            pass

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}", bodies
    httpd.shutdown()


@pytest.fixture
def switch(monkeypatch):
    """Installs the switch; monkeypatch puts LiteLLM's own method back afterwards."""
    monkeypatch.setattr(OllamaChatConfig, "transform_request", OllamaChatConfig.transform_request)
    return run_cli.ollama_think_off


def send(model, api_base, **kw):
    litellm.completion(
        model=model,
        api_base=api_base,
        num_retries=0,
        timeout=10,
        messages=[{"role": "user", "content": "hello"}],
        temperature=0.0,
        **kw,
    )


def test_ollama_requests_ask_for_no_thinking(server, switch):
    base, bodies = server
    send("ollama_chat/qwen3.5:9b", base)
    assert "think" not in bodies[-1]  # LiteLLM alone: Ollama's default (think on)
    switch()
    send("ollama_chat/qwen3.5:9b", base)
    assert bodies[-1]["think"] is False


def test_an_explicit_think_is_kept(server, switch):
    base, bodies = server
    switch()
    send("ollama_chat/qwen3.5:9b", base, think=True)
    assert bodies[-1]["think"] is True


def test_installing_twice_wraps_once(switch):
    switch()
    once = OllamaChatConfig.transform_request
    switch()
    assert OllamaChatConfig.transform_request is once


def test_vllm_request_bodies_are_unchanged(server, switch):
    # The study path (hosted_vllm/, thinking off on the server) must send the same bytes.
    base, bodies = server
    kw = {"max_tokens": 64, "seed": 1}
    send("hosted_vllm/qwen3.5-9b", base + "/v1", **kw)
    switch()
    send("hosted_vllm/qwen3.5-9b", base + "/v1", **kw)
    assert bodies[0] == bodies[1] and "think" not in bodies[1]


def test_single_episode_cli_switches_thinking_off_before_running(monkeypatch):
    calls = []
    monkeypatch.setattr(run_cli, "quiet_logs", lambda: calls.append("quiet"))
    monkeypatch.setattr(run_cli, "ollama_think_off", lambda: calls.append("think_off"))
    monkeypatch.setattr(run_cli, "run_one", lambda cfg: calls.append("run") or {})
    run_cli.main(["--task", "0"])
    assert calls == ["quiet", "think_off", "run"]


def test_vllm_only_run_skips_the_ollama_patch(monkeypatch):
    calls = []
    monkeypatch.setattr(run_cli, "quiet_logs", lambda: None)
    monkeypatch.setattr(run_cli, "ollama_think_off", lambda: calls.append("think_off"))
    monkeypatch.setattr(run_cli, "run_one", lambda cfg: {})
    run_cli.main(
        [
            "--task",
            "0",
            "--model",
            "hosted_vllm/qwen3.5-9b",
            "--user-model",
            "hosted_vllm/qwen3.5-9b",
        ]
    )
    assert calls == []
