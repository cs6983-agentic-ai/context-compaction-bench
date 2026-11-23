"""Scripted-LLM episodes (spec §14): a fake `generate` replays the gold calls through the
real orchestrator, preload, CompactingAgent (L0) and evaluator. A gold replay must score
1.0 with every effective gold write labelled correct. No LLM calls."""
import pytest

pytest.importorskip("tau2")

import tau2.user.user_simulator as user_simulator  # noqa: E402
from tau2.data_model.message import AssistantMessage, ToolCall  # noqa: E402
from tau2.data_model.tasks import InitialState  # noqa: E402

import harness.agent  # noqa: E402
from harness import tau2_adapter as t  # noqa: E402
from harness.context_manager import make_manager  # noqa: E402
from harness.episode import build_preload, effective_gold_writes  # noqa: E402
from harness.evaluation import matching  # noqa: E402

# Unroutable local endpoint: if a fake were ever bypassed, the call fails fast, offline.
NOWHERE = "http://127.0.0.1:9/v1"


def _scripted(replies):
    """A fake generate that returns the next reply, built at call time: τ² orders the
    trajectory by message timestamps, so messages must not be created in advance."""
    replies = iter(replies)

    def generate(**kwargs):
        reply = next(replies)
        if isinstance(reply, str):
            return AssistantMessage(role="assistant", content=reply)
        name, args, call_id = reply
        return AssistantMessage(role="assistant", content=None, tool_calls=[
            ToolCall(id=call_id, name=name, arguments=args, requestor="assistant")])
    return generate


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
    rows = matching.episode_rows("e", effective_gold_writes(domain, task), res["messages"],
                                 t.WRITE_TOOLS[domain])
    return res["reward"], [g["label"] for g in rows["gold_writes"]]


@pytest.mark.parametrize("domain,tid", [("airline", "7"), ("retail", "64")])
def test_gold_replay_scores_1_with_all_writes_correct(monkeypatch, domain, tid):
    reward, labels = _run(monkeypatch, domain, tid)
    assert reward == 1.0
    assert labels and labels == ["correct"] * len(labels)


def test_dropped_write_scores_0_and_is_missing(monkeypatch):
    # airline 7: update_reservation_flights, then two cancel_reservation writes.
    def drop_first_write(calls):
        i = next(i for i, c in enumerate(calls) if c[0] in t.WRITE_TOOLS["airline"])
        return calls[:i] + calls[i + 1:]
    reward, labels = _run(monkeypatch, "airline", "7", drop_first_write)
    assert reward == 0.0
    assert labels == ["missing", "correct", "correct"]


def test_swapped_payment_scores_0_and_is_wrong_argument(monkeypatch):
    # retail 20: modify_pending_order_items paid by gift_card_4332117; the customer
    # also has paypal_3798357 (a same-customer confusion).
    def swap_payment(calls):
        return [(n, {**a, "payment_method_id": "paypal_3798357"} if n == "modify_pending_order_items"
                 else a, i) for n, a, i in calls]
    reward, labels = _run(monkeypatch, "retail", "20", swap_payment)
    assert reward == 0.0
    assert labels == ["wrong-argument"]
