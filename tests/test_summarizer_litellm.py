"""LiteLLMSummarizer: the agent's endpoint, T=0, episode seed, max_tokens = cap (spec §6.4).
`litellm.completion` is faked, or pointed at 127.0.0.1:9 where nothing listens."""

from types import SimpleNamespace

import litellm

from harness.config import RunConfig, summarizer_args
from harness.summarizer import LiteLLMSummarizer, summarize


def fake_response(text, finish="stop"):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text), finish_reason=finish)],
        usage=SimpleNamespace(prompt_tokens=321, completion_tokens=12),
    )


def test_request_uses_the_agent_endpoint_t0_seed_and_cap(monkeypatch):
    seen = {}

    def fake_completion(**kwargs):
        seen.update(kwargs)
        return fake_response("CUSTOMER_REQUEST: return", "stop")

    monkeypatch.setattr(litellm, "completion", fake_completion)
    s = LiteLLMSummarizer(
        "hosted_vllm/qwen", api_base="http://127.0.0.1:9/v1", seed=7, num_retries=2, timeout=60
    )
    reply = s.complete("SYS", "USER", 128)
    assert reply.text == "CUSTOMER_REQUEST: return" and reply.finish_reason == "stop"
    assert reply.usage == {"prompt_tokens": 321, "completion_tokens": 12}
    assert reply.latency_s >= 0
    assert seen == {
        "model": "hosted_vllm/qwen",
        "messages": [{"role": "system", "content": "SYS"}, {"role": "user", "content": "USER"}],
        "temperature": 0.0,
        "max_tokens": 128,
        "seed": 7,
        "api_base": "http://127.0.0.1:9/v1",
        "num_retries": 2,
        "timeout": 60,
    }
    assert s.describe()["model"] == "hosted_vllm/qwen"


def test_none_content_and_length_pass_through(monkeypatch):
    monkeypatch.setattr(litellm, "completion", lambda **kw: fake_response(None, "length"))
    reply = LiteLLMSummarizer("m").complete("s", "u", 8)
    assert (reply.text, reply.finish_reason) == (None, "length")


def test_summarizer_args_follow_the_agent():
    cfg = RunConfig(
        model="hosted_vllm/a",
        user_model="hosted_vllm/sim",
        api_base="http://127.0.0.1:9/v1",
        user_api_base="http://127.0.0.1:8/v1",
        seed=4,
        num_retries=1,
        timeout=30,
    )
    assert summarizer_args(cfg) == {
        "model": "hosted_vllm/a",
        "api_base": "http://127.0.0.1:9/v1",
        "seed": 4,
        "temperature": 0.0,
        "num_retries": 1,
        "timeout": 30,
    }
    assert summarizer_args(RunConfig())["api_base"] is None


def test_unreachable_endpoint_is_an_infrastructure_error():
    s = LiteLLMSummarizer(
        "hosted_vllm/fake", api_base="http://127.0.0.1:9/v1", seed=1, num_retries=0, timeout=5
    )
    out = summarize(s, "L3", None, [{"role": "user", "content": "hi"}], [], 64)
    assert out.text is None and out.infra is True  # D39: a failed summary, not raised
