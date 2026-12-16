"""Stateful context manager (spec §6.3; defects 1, 2, 6).

Token counts here come from a deterministic character counter patched over
`harness.context_manager.count_tokens`, so the tests do not depend on the tokenizer
`harness.tokens` is configured with.
"""

import pytest

from harness import context_manager as cm
from harness.context_manager import make_manager


def char_count(messages):
    """1 token per character of content and tool-call arguments, +4 per message."""
    n = 0
    for m in messages:
        n += 4 + len(m.get("content") or "")
        for tc in m.get("tool_calls") or []:
            n += len(tc["function"]["arguments"])
    return n


@pytest.fixture(autouse=True)
def fake_tokens(monkeypatch):
    monkeypatch.setattr(cm, "count_tokens", char_count)


def user(text):
    return {"role": "user", "content": text}


def say(text):
    return {"role": "assistant", "content": text}


def call_unit(cid, n_calls=1, size=200):
    """One assistant message with n_calls tool calls, then one result per call."""
    ids = [f"{cid}_{k}" for k in range(n_calls)]
    msgs = [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": i,
                    "type": "function",
                    "function": {"name": "get_order_details", "arguments": f'{{"order_id":"{i}"}}'},
                }
                for i in ids
            ],
        }
    ]
    for i in ids:
        msgs.append(
            {"role": "tool", "tool_call_id": i, "name": "get_order_details", "content": "y" * size}
        )
    return msgs


def conversation(n_turns=12):
    """A growing dialogue: each turn is a user message, a tool unit and an agent reply."""
    msgs = []
    for t in range(n_turns):
        msgs.append(user(f"customer turn {t} " + "u" * 30))
        msgs += call_unit(f"c{t}")
        msgs.append(say(f"agent reply {t} " + "a" * 30))
    return msgs


def agent_call_points(msgs):
    """History lengths at which τ² calls the agent: after a user message or a full tool unit."""
    points = []
    for i, m in enumerate(msgs):
        nxt = msgs[i + 1] if i + 1 < len(msgs) else None
        if m["role"] == "user" or (m["role"] == "tool" and (nxt is None or nxt["role"] != "tool")):
            points.append(i + 1)
    return points


def real(view):
    """The view without the user-query stub (spec §6.3 guard)."""
    return [m for m in view if not m.get("_stub")]


def pairing_ok(view):
    """No orphan tool result and no tool call without all of its results."""
    called, answered = set(), set()
    for m in view:
        for tc in m.get("tool_calls") or []:
            called.add(tc["id"])
        if m.get("role") == "tool":
            if m["tool_call_id"] not in called:
                return False
            answered.add(m["tool_call_id"])
    return called == answered


# --------------------------------------------------------------------------- #
# Defect 1: stateful sawtooth
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("policy", ["L1", "L2"])
def test_sawtooth_visible_history_grows_from_target_to_B(policy):
    msgs = conversation()
    B, r = 1000, 0.5
    mgr = make_manager(policy, trigger_budget_B=B, r=r)
    sizes, events = [], []
    for n in agent_call_points(msgs):
        view, event = mgr.compact(msgs[:n])
        sizes.append(char_count(view))
        events.append(event)
    fired = [i for i, e in enumerate(events) if e is not None]
    assert len(fired) >= 3  # several rounds, not one per call
    assert len(fired) < len(events) / 2
    assert mgr.rounds == len(fired)
    assert [events[i]["round"] for i in fired] == list(range(1, len(fired) + 1))
    assert all(s <= B for s in sizes)
    for i in fired:
        assert sizes[i] <= mgr.target  # compacted to <= r·B
        assert events[i]["tokens_before"] > B  # fired only above B
    for a, b in zip(fired, fired[1:]):
        assert sizes[a:b] == sorted(sizes[a:b])  # grows between firings


@pytest.mark.parametrize("policy", ["L1", "L2"])
def test_no_refire_while_visible_history_is_under_B(policy):
    # FP3 compared the FULL history to B and fired on every call once it passed B.
    msgs = conversation()
    B = 1000
    mgr = make_manager(policy, trigger_budget_B=B, r=0.5)
    points = agent_call_points(msgs)
    first = next(i for i, n in enumerate(points) if mgr.compact(msgs[:n])[1] is not None)
    view, event = mgr.compact(msgs[: points[first + 1]])
    assert char_count(msgs[: points[first + 1]]) > B  # full history is over B ...
    assert event is None  # ... but the visible view is not


def test_l2_mask_persists_across_calls():
    msgs = conversation()
    mgr = make_manager("L2", trigger_budget_B=1000, r=0.7)
    points = agent_call_points(msgs)
    for i, n in enumerate(points):  # noqa: B007 (i is read after the loop)
        if mgr.compact(msgs[:n])[1] is not None:
            break
    still_visible = set(mgr.masked) - mgr.dropped
    assert still_visible
    view, event = mgr.compact(msgs[: points[i + 1]])
    assert event is None
    hidden = [
        m for m in view if m.get("role") == "tool" and m["content"].startswith("[output hidden:")
    ]
    assert len(hidden) == len(still_visible)


def test_l0_is_identity_even_over_B():
    msgs = conversation(3)
    out, event = make_manager("L0", trigger_budget_B=10, r=0.5).compact(msgs)
    assert out == msgs and event is None


def test_history_must_only_grow():
    msgs = conversation()
    mgr = make_manager("L1", trigger_budget_B=1000, r=0.5)
    mgr.compact(msgs[:10])
    with pytest.raises(ValueError):
        mgr.compact(msgs[:5])


def test_make_manager_returns_fresh_state():
    msgs = conversation()
    a = make_manager("L1", trigger_budget_B=1000, r=0.5)
    a.compact(msgs)
    b = make_manager("L1", trigger_budget_B=1000, r=0.5)
    assert a.rounds == 1 and b.rounds == 0 and not b.dropped


def test_event_records_round_budget_and_indices():
    msgs = conversation()
    mgr = make_manager("L1", trigger_budget_B=1000, r=0.5)
    view, event = mgr.compact(msgs)
    assert set(event) == {
        "round",
        "policy",
        "rule",
        "B",
        "target",
        "tokens_before",
        "tokens_after",
        "overshoot",
        "dropped",
        "masked",
        "summarized",
        "view_idx",
        "stub",
        "history_len",
        "compacted",
    }
    assert event["compacted"] is True
    assert (event["round"], event["policy"], event["rule"]) == (1, "L1", "truncate")
    assert (event["B"], event["target"]) == (1000, 500)
    assert event["tokens_before"] == char_count(msgs)
    assert event["tokens_after"] == char_count(view)
    assert event["dropped"] == sorted(mgr.dropped) and event["dropped"][0] == 0
    assert event["masked"] == [] and event["summarized"] == []
    assert event["view_idx"] == [i for i in range(len(msgs)) if i not in mgr.dropped]
    assert event["history_len"] == len(msgs)


# --------------------------------------------------------------------------- #
# Defect 2: L2 fallback truncates to r·B unconditionally
# --------------------------------------------------------------------------- #
def _text_heavy():
    """Long dialogue turns, short tool outputs: masking alone cannot reach r·B."""
    msgs = [user("u" * 300), say("a" * 300)]
    msgs += call_unit("c0", size=120) + call_unit("c1", size=120)
    msgs.append(user("u" * 50))
    msgs += call_unit("c2", size=120)
    return msgs


def test_l2_fallback_truncates_when_masking_lands_between_target_and_B():
    msgs = _text_heavy()
    B = char_count(msgs) - 1
    mgr = make_manager("L2", trigger_budget_B=B, r=0.5)
    view, event = mgr.compact(msgs)
    assert event["masked"]  # masking happened ...
    assert event["dropped"]  # ... and truncation too
    assert event["rule"] == "mask+truncate"
    assert event["tokens_after"] <= mgr.target
    assert not event["overshoot"]


def test_l2_rule_is_mask_when_masking_suffices():
    msgs = conversation(4)
    B = char_count(msgs) - 1
    mgr = make_manager("L2", trigger_budget_B=B, r=0.7)
    view, event = mgr.compact(msgs)
    assert event["rule"] == "mask"
    assert event["dropped"] == []
    assert event["tokens_after"] <= mgr.target


def test_l2_rule_is_truncate_when_nothing_is_left_to_mask():
    msgs = [user("u" * 300), say("a" * 300), user("u" * 300), say("a" * 300), user("why?")]
    mgr = make_manager("L2", trigger_budget_B=char_count(msgs) - 1, r=0.5)
    view, event = mgr.compact(msgs)
    assert event["rule"] == "truncate"
    assert event["masked"] == []


# --------------------------------------------------------------------------- #
# Defect 6: whole-unit protection and unit-aligned truncation
# --------------------------------------------------------------------------- #
def test_units_group_a_call_with_all_its_results():
    msgs = [user("hi")] + call_unit("a", n_calls=3) + [say("ok")] + call_unit("b")
    assert cm.units(msgs) == [[0], [1, 2, 3, 4], [5], [6, 7]]


@pytest.mark.parametrize("policy", ["L1", "L2"])
def test_newest_multi_call_unit_is_never_compacted(policy):
    msgs = conversation(3) + [user("now")] + call_unit("new", n_calls=3, size=150)
    newest = msgs[-4:]
    mgr = make_manager(policy, trigger_budget_B=char_count(msgs) // 2, r=0.3)
    view, event = mgr.compact(msgs)
    assert real(view)[-4:] == newest  # all three results verbatim
    assert char_count(newest) > mgr.target
    assert event["overshoot"] is True  # logged, not hidden


@pytest.mark.parametrize("policy", ["L1", "L2"])
def test_newest_tool_unit_survives_a_later_customer_turn(policy):
    # Agent called after a customer turn: the newest unit is that turn, but the lookup the
    # agent just reported on (newest tool unit) is protected too (FP2 §2.3).
    lookup = call_unit("look", size=150)
    msgs = conversation(4) + lookup + [say("a" * 200), user("yes, go ahead")]
    mgr = make_manager(policy, trigger_budget_B=char_count(msgs) - 1, r=0.3)
    view, event = mgr.compact(msgs)
    assert all(m in real(view) for m in lookup)  # verbatim: not masked, not dropped
    assert real(view)[-1] == msgs[-1]
    assert event["tokens_after"] <= mgr.target


@pytest.mark.parametrize("policy", ["L1", "L2"])
def test_truncation_never_splits_a_unit(policy):
    msgs = [user("start")]
    for k in range(6):
        msgs += call_unit(f"m{k}", n_calls=1 + k % 3, size=90)
        msgs.append(say("a" * 40))
    msgs.append(user("next"))
    msgs += call_unit("last", n_calls=2, size=90)
    total = char_count(msgs)
    for B in range(200, total, 37):
        view, _ = make_manager(policy, trigger_budget_B=B, r=0.5).compact(msgs)
        assert pairing_ok(view), B


# --------------------------------------------------------------------------- #
# Round counts (fp4-1ey.8 #7): `rounds` counts only rounds that changed the view state
# --------------------------------------------------------------------------- #
def test_a_round_with_nothing_compactable_is_not_counted():
    # One tool unit only: it is the newest unit, so it is protected and nothing can go.
    msgs = [user("hi"), *call_unit("c0", size=400)]
    mgr = make_manager("L1", trigger_budget_B=100, r=0.5)
    _, event = mgr.compact(msgs[1:])  # no user turn yet: the stub goes first
    assert event["rule"] == "none" and event["compacted"] is False and event["round"] == 1
    assert (mgr.rounds, mgr.noop_rounds, mgr.cut_rounds) == (0, 1, 0)
    assert mgr.round_counts() == {"rounds": 0, "noop_rounds": 1, "cut_rounds": 0}
    _, event = mgr.compact(msgs[1:] + [say("ok " * 10)])  # fires again, can drop nothing
    assert event["round"] == 2 and (mgr.rounds, mgr.noop_rounds) == (0, 2)


def test_rounds_count_compacting_rounds():
    msgs = conversation()
    mgr = make_manager("L1", trigger_budget_B=1000, r=0.5)
    mgr.compact(msgs)
    assert mgr.round_counts() == {"rounds": 1, "noop_rounds": 0, "cut_rounds": 0}
