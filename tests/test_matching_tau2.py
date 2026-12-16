"""Matching against τ² data (spec §6.10, §14): every study task's gold matches itself, and
a scripted gold replay is all correct. No LLM calls."""

import pytest

pytest.importorskip("tau2")

import tau2.user.user_simulator as user_simulator  # noqa: E402
from tau2.data_model.tasks import InitialState  # noqa: E402

import harness.agent  # noqa: E402
from harness import tau2_adapter as t  # noqa: E402
from harness.context_manager import make_manager  # noqa: E402
from harness.episode import build_preload, effective_gold_writes, task_ids  # noqa: E402
from harness.evaluation.matching import evaluate_task_episode, match_writes  # noqa: E402
from tests.run_eval_fakes import NOWHERE, scripted  # noqa: E402


@pytest.mark.parametrize("domain", ["airline", "retail"])
def test_every_study_task_gold_matches_itself(domain):
    for tid in task_ids(domain):
        gold = effective_gold_writes(domain, t.load_task(domain, tid))
        calls = [{**w, "error": False, "created_id": None} for w in gold]
        g, c = match_writes(gold, calls)
        assert [r.label for r in g] == ["correct"] * len(gold), tid
        assert [r.label for r in c] == ["matched"] * len(gold), tid
        assert [r.call_index for r in g] == list(range(len(gold))), tid


# ---------------------------------------------------------------- scripted gold replay
def _run(monkeypatch, domain, tid):
    """Preload + scripted agent replaying the gold calls + scripted user."""
    task = t.load_task(domain, tid)
    task.initial_state = InitialState(
        message_history=build_preload(domain, task, t.fresh_environment(domain))
    )
    calls = [
        (a.name, dict(a.arguments), f"gold_{i}")
        for i, a in enumerate(task.evaluation_criteria.actions)
    ]
    monkeypatch.setattr(harness.agent, "generate", scripted(calls + ["All done."]))
    monkeypatch.setattr(user_simulator, "generate", scripted(["Hi, I need help.", "###STOP###"]))
    res = t.run_episode(
        domain,
        task,
        "hosted_vllm/scripted",
        "hosted_vllm/scripted",
        seed=0,
        manager=make_manager("L0", trigger_budget_B=10**9, r=0.5),
        agent_args={"temperature": 0.0, "api_base": NOWHERE, "num_retries": 0},
        user_args={"temperature": 0.7, "api_base": NOWHERE, "num_retries": 0},
        max_steps=200,
    )
    assert res["termination"] == "user_stop"
    return res["reward"], evaluate_task_episode(f"{domain}_{tid}", domain, task, res["messages"])


@pytest.mark.parametrize("domain,tid,n_error", [("airline", "7", 0), ("retail", "64", 1)])
def test_gold_replay_is_all_correct(monkeypatch, domain, tid, n_error):
    reward, out = _run(monkeypatch, domain, tid)
    s = out["summary"]
    assert reward == 1.0
    assert s["n_correct"] == s["n_gold_writes"] > 0
    assert s["n_extra_writes"] == 0 and s["n_wrong_leaves_primary"] == 0
    # Retail 64's excluded gold exchange errors under replay: logged, not matched.
    assert s["n_error_writes"] == n_error
    assert [r["label"] for r in out["agent_writes"]].count("error") == n_error
