"""run_one gives L3/L4 a LiteLLMSummarizer on the agent's own endpoint, and records the cap
and the summarizer's usage (spec §6.4, §6.1). τ²'s run is faked: no LLM."""
import pytest

pytest.importorskip("tau2")

from harness import episode  # noqa: E402
from harness.config import RunConfig  # noqa: E402
from harness.run import build_parser  # noqa: E402
from harness.summarizer import LiteLLMSummarizer, prompt_sha256, summary_cap  # noqa: E402
from harness.trace import read_trace  # noqa: E402


def _run(monkeypatch, tmp_path, policy):
    seen = {}

    def fake_run_episode(domain, task, model, user_model, seed, manager, trace=None,
                         agent_args=None, user_args=None, max_steps=30):
        seen.update(manager=manager, trace=trace)
        return {"messages": [], "agent_writes": [], "reward": 0.0, "termination": "agent_stop"}

    monkeypatch.setattr(episode.t, "run_episode", fake_run_episode)
    cfg = RunConfig(task_id="0", policy=policy, r=0.3, model="hosted_vllm/agent",
                    user_model="hosted_vllm/sim", api_base="http://127.0.0.1:9/v1",
                    user_api_base="http://127.0.0.1:8/v1", seed=3, out_dir=str(tmp_path))
    return episode.run_one(cfg), seen


@pytest.mark.parametrize("policy", ["L3", "L4"])
def test_l3_l4_get_the_agent_endpoint_summarizer(monkeypatch, tmp_path, policy):
    summary, seen = _run(monkeypatch, tmp_path, policy)
    mgr = seen["manager"]
    assert mgr.policy == policy
    s = mgr.summarizer
    assert isinstance(s, LiteLLMSummarizer)
    assert (s.model, s.api_base, s.seed, s.temperature) == (
        "hosted_vllm/agent", "http://127.0.0.1:9/v1", 3, 0.0)
    assert mgr.cap == summary_cap(summary["B"], 0.3)
    assert mgr.trace is seen["trace"]
    assert summary["manager"]["summary_cap"] == mgr.cap
    assert summary["summarizer_usage"] == {"calls": 0, "failures": 0, "infra_failures": 0,
                                           "prompt_tokens": 0, "completion_tokens": 0}
    records = read_trace(summary["trace"])                 # the reserved meta keys (part T)
    meta, end = records[0], records[-1]
    assert meta["manager"] == summary["manager"]
    assert meta["models"]["summarizer"] == "hosted_vllm/agent"
    assert meta["prompt_sha256"]["summarizer"] == prompt_sha256(policy)
    assert end["summarizer_usage"] == summary["summarizer_usage"]


def test_l0_has_no_summarizer(monkeypatch, tmp_path):
    summary, seen = _run(monkeypatch, tmp_path, "L0")
    assert not hasattr(seen["manager"], "summarizer")
    assert summary["summarizer_usage"] is None
    assert "summary_cap" not in summary["manager"]
    meta = read_trace(summary["trace"])[0]
    assert "summarizer" not in meta["models"] and "summarizer" not in meta["prompt_sha256"]


def test_cli_accepts_l3_and_l4():
    for p in ("L3", "L4"):
        assert build_parser().parse_args(["--task", "0", "--policy", p]).policy == p
