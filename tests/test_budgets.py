"""Frozen budgets (spec §6.2, defect 5) and the step cap (spec §6.6). τ² clone, no LLM."""
import json

import pytest

pytest.importorskip("tau2")

from tau2.data_model.message import AssistantMessage, ToolCall, ToolMessage, UserMessage  # noqa: E402

from harness import budgets, tokens  # noqa: E402
from harness import tau2_adapter as t  # noqa: E402


@pytest.fixture(autouse=True)
def _default_tokenizer():
    tokens.reset()
    yield
    tokens.reset()


def A(text=None, calls=()):
    tcs = [ToolCall(id=i, name=n, arguments=a, requestor="assistant") for i, n, a in calls] or None
    return AssistantMessage(role="assistant", content=text, tool_calls=tcs)


def R(cid, text):
    return ToolMessage(id=cid, role="tool", content=text, requestor="assistant")


def U(text):
    return UserMessage(role="user", content=text)


PRE = [A(calls=[("p1", "get_user_details", {"user_id": "u1"})]), R("p1", "{profile}"),
       A(calls=[("p2", "get_order_details", {"order_id": "#W1"})]), R("p2", "{order W1}"),
       A("Hi, how can I help?")]
TRIAL = [
    A("Hi! How can I help you today?"),                                  # τ²'s greeting: not dialogue
    U("I want to return order #W1. My user id is u1."),
    A(calls=[("c1", "get_user_details", {"user_id": "u1"})]),             # re-fetch: dropped
    R("c1", "{profile}"),
    A("Checking both.", calls=[("c2", "get_order_details", {"order_id": "#W1"}),   # re-fetch
                               ("c3", "get_order_details", {"order_id": "#W9"})]),  # new record
    R("c2", "{order W1}"), R("c3", "{order W9}"),
    U("###STOP###"),
]


def test_live_dialogue_drops_greeting_and_refetches():
    calls = budgets.preload_calls(budgets.strip_idx(t.to_dicts(PRE)))
    live = budgets.live_dialogue(TRIAL, calls)
    assert [m["role"] for m in live] == ["user", "assistant", "tool", "user"]
    assert live[1]["content"] == "Checking both."
    assert [tc["id"] for tc in live[1]["tool_calls"]] == ["c3"]
    assert live[2]["tool_call_id"] == "c3"
    raw = budgets.live_dialogue(TRIAL, calls, drop_refetch=False)
    assert len(raw) == len(TRIAL) - 1


def test_step_count_matches_tau2_orchestrator():
    # user, call, result, call, 2 results (one step), stop = 6 steps after the greeting
    assert budgets.step_count(TRIAL) == 6


def test_p99_cap_rounds_up_and_adds_one():
    steps = list(range(1, 101))            # p99 (inclusive) = 99.01
    cap = budgets.p99_cap(steps)
    assert cap["p99"] == 99.01 and cap["max_steps"] == 101


def test_task_record_for_retail_task_0():
    row = budgets.task_record("retail", "0")
    assert row["B"] == row["P"] + int(0.25 * row["D_ref"])
    assert row["targets"] == {"0.3": int(0.3 * row["B"]), "0.5": int(0.5 * row["B"]), "0.7": int(0.7 * row["B"])}
    assert len(row["D_trials"]) == 4 and row["D_ref"] == int(sorted(row["D_trials"])[1] / 2 + sorted(row["D_trials"])[2] / 2)
    assert row["P"] > 1000 and 0 < row["D_ref"] < 10_000
    assert len(row["steps_trials"]) == 4 and len(row["preload_sha256"]) == 64


def test_d_ref_is_the_records_value():
    assert budgets.d_ref("retail", "0") == budgets.task_record("retail", "0")["D_ref"]


def test_build_load_and_lookup(tmp_path):
    b = budgets.build_budgets({"retail": ["0", "1"]}, "cl100k")
    h = b["header"]
    assert h["tokenizer_sha256"] == tokens.tokenizer_sha256()
    assert (h["factor"], h["rs"], h["preload_mode"]) == (0.25, [0.3, 0.5, 0.7], "per_order")
    assert h["tau2_sha"] == "96a3ef92329baf908ffe9dfe188cea34e8701d2a"
    assert h["steps"]["n"] == 8 and h["max_steps"] == h["steps"]["max_steps"]
    p = tmp_path / "b.json"
    p.write_text(json.dumps(b))
    tb = budgets.task_budget(budgets.load_budgets(p), "retail", "1")
    assert set(tb) == {"P", "D_ref", "B", "targets"}
    assert tb["B"] == b["tasks"]["retail"]["1"]["B"]


def test_budgets_depend_on_the_tokenizer(tmp_path):
    from tests.test_tokens import _tiny_tokenizer

    cl = budgets.task_record("retail", "0")["P"]
    tokens.configure(str(_tiny_tokenizer(tmp_path / "qwen3-tiny" / "tokenizer.json")))
    assert budgets.task_record("retail", "0")["P"] != cl
