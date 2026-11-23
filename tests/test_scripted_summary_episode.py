"""Scripted L3/L4 episodes through the real orchestrator, preload, CompactingAgent and
evaluator, with FakeSummarizer (spec §6.4, §14). Compaction fires on the first agent call;
the summary reaches the agent only inside its system message, never the trajectory and
never the user simulator. No LLM calls."""
import pytest

pytest.importorskip("tau2")

import tau2.user.user_simulator as user_simulator  # noqa: E402
from tau2.data_model.tasks import InitialState  # noqa: E402

import harness.agent  # noqa: E402
from harness import tau2_adapter as t  # noqa: E402
from harness.context_manager import SUMMARY_HEADER, make_manager  # noqa: E402
from harness.episode import build_preload  # noqa: E402
from harness.summarizer import FakeSummarizer  # noqa: E402
from harness.tokens import count_tokens  # noqa: E402
from tests.test_scripted_gold_episode import NOWHERE, _scripted  # noqa: E402


def _recording(fn, log):
    def wrapped(**kwargs):
        log.append(kwargs["messages"])
        return fn(**kwargs)
    return wrapped


@pytest.mark.parametrize("policy", ["L3", "L4"])
def test_summary_reaches_only_the_agent_system_message(monkeypatch, policy):
    domain, tid = "retail", "20"
    task = t.load_task(domain, tid)
    preload = build_preload(domain, task, t.fresh_environment(domain))
    task.initial_state = InitialState(message_history=preload)
    calls = [(a.name, dict(a.arguments), f"gold_{i}")
             for i, a in enumerate(task.evaluation_criteria.actions)]
    agent_sent, user_sent = [], []
    monkeypatch.setattr(harness.agent, "generate",
                        _recording(_scripted(calls + ["All done."]), agent_sent))
    monkeypatch.setattr(user_simulator, "generate",
                        _recording(_scripted(["Hi, I need help.", "###STOP###"]), user_sent))
    B = int(count_tokens(t.to_dicts(preload)) * 0.8)       # fires on the first agent call
    fake = FakeSummarizer()
    mgr = make_manager(policy, trigger_budget_B=B, r=0.5, summarizer=fake)
    res = t.run_episode(domain, task, "hosted_vllm/scripted", "hosted_vllm/scripted", seed=0,
                        manager=mgr,
                        agent_args={"temperature": 0.0, "api_base": NOWHERE, "num_retries": 0},
                        user_args={"temperature": 0.7, "api_base": NOWHERE, "num_retries": 0},
                        max_steps=200)
    assert res["termination"] == "user_stop" and res["reward"] == 1.0
    assert mgr.rounds >= 1 and fake.calls and mgr.summary
    for msgs in agent_sent:
        assert sum(m.role == "system" for m in msgs) == 1 and msgs[0].role == "system"
        assert sum(SUMMARY_HEADER in (m.content or "") for m in msgs) == 1
        assert SUMMARY_HEADER in msgs[0].content
    assert not any(SUMMARY_HEADER in (m.content or "") for m in res["messages"])
    assert not any(SUMMARY_HEADER in (m.content or "") for msgs in user_sent for m in msgs)
