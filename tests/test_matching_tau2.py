"""Matching against τ² data (spec §6.10, §14): every study task's gold matches itself, the
leaves are the provenance labeler's leaves, and scripted mutated replays (dropped write,
swapped payment, wrong order) get the expected labels. No LLM calls."""
import json
from pathlib import Path

import pytest

pytest.importorskip("tau2")

import tau2.user.user_simulator as user_simulator  # noqa: E402
from tau2.data_model.tasks import InitialState  # noqa: E402

import harness.agent  # noqa: E402
from harness import tau2_adapter as t  # noqa: E402
from harness.context_manager import make_manager  # noqa: E402
from harness.episode import build_preload, effective_gold_writes, task_ids  # noqa: E402
from harness.evaluation.matching import (  # noqa: E402
    compare_args, evaluate_task_episode, match_writes,
)
from tests.test_scripted_gold_episode import NOWHERE, _scripted  # noqa: E402

PROVENANCE = Path(__file__).resolve().parents[1] / "analysis/feasibility/out/provenance.json"


@pytest.mark.parametrize("domain", ["airline", "retail"])
def test_every_study_task_gold_matches_itself(domain):
    for tid in task_ids(domain):
        gold = effective_gold_writes(domain, t.load_task(domain, tid))
        calls = [{**w, "error": False, "created_id": None} for w in gold]
        g, c = match_writes(gold, calls)
        assert [r.label for r in g] == ["correct"] * len(gold), tid
        assert [r.label for r in c] == ["matched"] * len(gold), tid
        assert [r.call_index for r in g] == list(range(len(gold))), tid


@pytest.mark.parametrize("domain", ["airline", "retail"])
def test_leaves_are_the_provenance_labelers_leaves(domain):
    rows = json.loads(PROVENANCE.read_text())[domain]["rows"]
    ours = [(str(task.id), w["name"], leaf.arg, leaf.gold)
            for task in t.all_tasks(domain) for w in t.gold_writes(task, domain)
            for leaf in compare_args(w["arguments"], None)[0]]
    assert ours == [(r["task"], r["tool"], r["arg"], r["value"]) for r in rows]


# ---------------------------------------------------------------- scripted mutated replays
def _run(monkeypatch, domain, tid, mutate=lambda calls: calls):
    """Preload + scripted agent replaying the (mutated) gold calls + scripted user."""
    task = t.load_task(domain, tid)
    task.initial_state = InitialState(
        message_history=build_preload(domain, task, t.fresh_environment(domain)))
    calls = mutate([(a.name, dict(a.arguments), f"gold_{i}")
                    for i, a in enumerate(task.evaluation_criteria.actions)])
    monkeypatch.setattr(harness.agent, "generate", _scripted(calls + ["All done."]))
    monkeypatch.setattr(user_simulator, "generate", _scripted(["Hi, I need help.", "###STOP###"]))
    res = t.run_episode(domain, task, "hosted_vllm/scripted", "hosted_vllm/scripted", seed=0,
                        manager=make_manager("L0", trigger_budget_B=10**9, r=0.5),
                        agent_args={"temperature": 0.0, "api_base": NOWHERE, "num_retries": 0},
                        user_args={"temperature": 0.7, "api_base": NOWHERE, "num_retries": 0},
                        max_steps=200)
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


def test_dropped_write_is_missing_and_all_its_leaves_are_wrong(monkeypatch):
    # airline 7: update_reservation_flights, then two cancel_reservation writes.
    def drop_first_write(calls):
        i = next(i for i, c in enumerate(calls) if c[0] in t.WRITE_TOOLS["airline"])
        return calls[:i] + calls[i + 1:]
    reward, out = _run(monkeypatch, "airline", "7", drop_first_write)
    assert reward == 0.0
    assert [r["label"] for r in out["gold_writes"]] == ["missing", "correct", "correct"]
    first = [l for l in out["leaves"] if l["gold_index"] == 0]
    assert first and not any(l["right_primary"] for l in first)
    assert all(l["right_matched"] is None for l in first)
    s = out["summary"]
    assert s["n_wrong_leaves_primary"] == len(first) and s["n_wrong_leaves_matched"] == 0
    assert s["n_extra_writes"] == 0


def test_swapped_payment_is_wrong_argument_on_one_leaf(monkeypatch):
    # retail 20: modify_pending_order_items paid by gift_card_4332117; the customer
    # also has paypal_3798357 (a same-customer confusion).
    def swap_payment(calls):
        return [(n, {**a, "payment_method_id": "paypal_3798357"} if n == "modify_pending_order_items"
                 else a, i) for n, a, i in calls]
    reward, out = _run(monkeypatch, "retail", "20", swap_payment)
    assert reward == 0.0
    assert [r["label"] for r in out["gold_writes"]] == ["wrong-argument"]
    wrong = [(l["leaf"], l["gold_value"], l["agent_value"])
             for l in out["leaves"] if not l["right_primary"]]
    assert wrong == [("payment_method_id", '"gift_card_4332117"', '"paypal_3798357"')]


def test_wrong_order_is_missing_plus_an_extra_write(monkeypatch):
    # retail 88: cancel_pending_order on #W8835847; the customer's other pending order
    # #W7999678 is cancelled instead. The call succeeds, but on another primary record,
    # so the gold write is missing and the call is extra (FP3's greedy matcher said
    # wrong-argument).
    def wrong_order(calls):
        return [(n, {**a, "order_id": "#W7999678"} if n == "cancel_pending_order" else a, i)
                for n, a, i in calls]
    reward, out = _run(monkeypatch, "retail", "88", wrong_order)
    assert reward == 0.0
    assert [r["label"] for r in out["gold_writes"]] == ["missing"]
    assert [(r["label"], r["error"], r["primary_value"]) for r in out["agent_writes"]] \
        == [("extra", False, "#W7999678")]
    assert out["summary"]["n_extra_writes"] == 1
