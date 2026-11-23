"""The manager's view is a pure function of (history, visible indices, masked texts), so a
compaction snapshot rebuilds it (spec §6.7: "snapshot of the view after compaction")."""
import pytest

from harness import context_manager as cm
from harness.context_manager import STUB_USER_TEXT, make_manager, render_view
from tests.test_context_manager_state import (
    agent_call_points, char_count, conversation,
)


@pytest.fixture(autouse=True)
def fake_tokens(monkeypatch):
    monkeypatch.setattr(cm, "count_tokens", char_count)


def test_snapshot_holds_visible_indices_and_only_visible_masks():
    msgs = conversation(12)
    mgr = make_manager("L2", trigger_budget_B=900, r=0.5)
    for n in agent_call_points(msgs):                    # several rounds: mask, later truncate
        _, event = mgr.compact(msgs[:n])
        if event:
            last = (n, event)
    n, event = last
    snap = mgr.snapshot(msgs[:n])
    assert set(snap) == {"history_len", "view_idx", "masked", "summary"}
    assert snap["history_len"] == n
    assert snap["view_idx"] == mgr.visible_indices(msgs[:n]) == event["view_idx"]
    assert snap["summary"] is None
    # keys are strings (JSON object keys); a masked result that was later dropped is left out
    assert snap["masked"] == {str(i): t for i, t in mgr.masked.items() if i in snap["view_idx"]}
    assert snap["masked"] and set(mgr.masked) - {int(k) for k in snap["masked"]}


@pytest.mark.parametrize("policy,r", [("L0", 0.5), ("L1", 0.5), ("L2", 0.5), ("L2", 0.2)])
def test_render_view_from_snapshot_equals_the_managers_view(policy, r):
    msgs = conversation(12)
    mgr = make_manager(policy, trigger_budget_B=900, r=r)
    snap = {"history_len": 0, "view_idx": [], "masked": {}, "summary": None}
    for n in agent_call_points(msgs):
        history = msgs[:n]
        view, event = mgr.compact(history)
        if event:
            snap = mgr.snapshot(history)
        appended = [i for i in range(snap["history_len"], n) if history[i]["role"] != "system"]
        rebuilt = render_view(history, snap["view_idx"] + appended,
                              {int(k): v for k, v in snap["masked"].items()})
        assert rebuilt == view


def test_render_view_applies_the_user_query_guard():
    msgs = conversation(2)
    tool_only = [i for i, m in enumerate(msgs) if m["role"] == "tool"]
    view = render_view(msgs, tool_only, {tool_only[0]: "[output hidden: x({})]"})
    assert view[0] == {"role": "user", "content": STUB_USER_TEXT, "_stub": True}
    assert view[1]["content"] == "[output hidden: x({})]" and view[1] is not msgs[tool_only[0]]
    assert view[2] is msgs[tool_only[1]]                 # unmasked messages are not copied


def test_snapshot_carries_the_summary_block():
    class Summarizing(cm.L1):
        def summary_block(self):
            return "Summary of earlier turns."

    msgs = conversation(3)
    assert Summarizing(10_000, 0.5).snapshot(msgs)["summary"] == "Summary of earlier turns."
