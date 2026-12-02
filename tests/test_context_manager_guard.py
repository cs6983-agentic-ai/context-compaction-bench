"""Qwen3.5 chat-template constraints on the view (spec §6.3; defect 7).

The template raises on a system message that is not first and on a message list with no
user query. The pinned prompt is the only system message the agent sends, so a view must
hold none; and a view with no user turn gets one neutral stub user message.
"""

import pytest

from harness import context_manager as cm
from harness.context_manager import STUB_USER_TEXT, make_manager
from tests.test_context_manager_state import call_unit, char_count, conversation, say, user


@pytest.fixture(autouse=True)
def fake_tokens(monkeypatch):
    monkeypatch.setattr(cm, "count_tokens", char_count)


def _with_system_note():
    msgs = conversation(3)
    msgs.insert(4, {"role": "system", "content": "note injected mid-history"})
    return msgs


@pytest.mark.parametrize("policy", ["L0", "L1", "L2"])
@pytest.mark.parametrize("B", [100_000, 400])
def test_view_never_holds_a_system_message(policy, B):
    view, _ = make_manager(policy, trigger_budget_B=B, r=0.5).compact(_with_system_note())
    assert all(m["role"] != "system" for m in view)


def test_system_message_is_not_a_unit():
    msgs = [user("hi"), {"role": "system", "content": "x"}] + call_unit("a")
    assert cm.units(msgs) == [[0], [2, 3]]


def test_stub_inserted_first_when_no_user_turn_survives():
    msgs = conversation(3) + call_unit("new", size=600)  # newest unit alone > r·B
    mgr = make_manager("L1", trigger_budget_B=char_count(msgs) - 1, r=0.5)
    view, event = mgr.compact(msgs)
    users = [m for m in view if m["role"] == "user"]
    assert users == [view[0]]
    assert view[0] == {"role": "user", "content": STUB_USER_TEXT, "_stub": True}
    assert event["stub"] is True
    assert mgr.stub_inserts == 1
    assert event["tokens_after"] == char_count(view)  # the stub counts toward the view


def test_stub_counted_per_call_and_absent_when_a_user_turn_is_visible():
    msgs = conversation(3) + call_unit("new", size=600)
    mgr = make_manager("L1", trigger_budget_B=char_count(msgs) - 1, r=0.5)
    mgr.compact(msgs)
    view, event = mgr.compact(msgs + [say("done")])  # still no user turn: stub again
    assert event is None and view[0].get("_stub") and mgr.stub_inserts == 2
    view, _ = mgr.compact(msgs + [say("done"), user("thanks")])
    assert not any(m.get("_stub") for m in view) and mgr.stub_inserts == 2


def test_l0_never_needs_the_stub_on_a_real_dialogue():
    mgr = make_manager("L0", trigger_budget_B=10, r=0.5)
    view, _ = mgr.compact(conversation(3))
    assert mgr.stub_inserts == 0 and not any(m.get("_stub") for m in view)


def test_stub_is_identical_under_every_policy():
    msgs = [say("a" * 300)] + call_unit("c0", size=300) + call_unit("c1", size=300)
    views = [
        make_manager(p, trigger_budget_B=char_count(msgs) - 1, r=0.3).compact(msgs)[0]
        for p in ("L1", "L2")
    ]
    assert views[0][0] == views[1][0] == {"role": "user", "content": STUB_USER_TEXT, "_stub": True}
