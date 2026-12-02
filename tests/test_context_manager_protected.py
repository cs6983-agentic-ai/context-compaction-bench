"""Protected units larger than the budget: the airline regime (spec §6.3, D11; fp4-35k.43).

`protected()` keeps the newest unit and the newest tool unit (D11). Nothing else is
protected: the pinned system prompt is not in the history and is not counted toward B,
and an older customer turn is compactable like any other unit. In airline the newest tool
result alone can exceed r·B or even B, so a round cannot reach r·B: it compacts every
unprotected unit it is allowed to, logs `overshoot`, and the next call fires again if the
view is still above B. These tests pin that behaviour for L1-L4, with hand-computed
expectations from the documented rules.

Tokens: 1 per character of content and tool-call arguments, +4 per message
(`char_count`), and 1 per character of bare text (the summary block). L3/L4 use a scripted
FakeSummarizer ("S1", "S2", ...), so the summary block is always 80 tokens:
len("\\n\\n" + SUMMARY_HEADER + "\\n" + "S1" + "\\n" + SUMMARY_FOOTER).

Scenario A (protected > B; B = 1000, r = 0.5, target 500):

  idx  message                          tokens
  0    user                                 50
  1    assistant: call lookup({"id":"A"})   14   } tool unit A
  2    tool result A                       100   }
  3    assistant text                       50
  4    user                                 50
  5    assistant: call lookup({"id":"B"})   14   } tool unit B: 1504 tokens, > B
  6    tool result B                      1490   }
  -- call at len 7 --
  7    assistant text                       50
  8    user                                 50
  -- call at len 9 --
  9    assistant: call lookup({"id":"C"})   14   } tool unit C
  10   tool result C                       100   }
  -- call at len 11 --
"""

import pytest

from harness import context_manager as cm
from harness import summarizer as sm
from harness.context_manager import (
    STUB_USER_TEXT,
    SUMMARY_FOOTER,
    SUMMARY_HEADER,
    SUMMARY_SEP,
    make_manager,
)
from harness.summarizer import FakeSummarizer
from tests.test_context_manager_state import char_count, pairing_ok, say, user

B, R = 1000, 0.5
TARGET = 500
STUB = 4 + len(STUB_USER_TEXT)  # 58
BLOCK = len(SUMMARY_SEP + SUMMARY_HEADER + "\n" + "S1" + "\n" + SUMMARY_FOOTER)  # 80
POLICIES = ["L1", "L2", "L3", "L4"]


@pytest.fixture(autouse=True)
def char_tokens(monkeypatch):
    monkeypatch.setattr(cm, "count_tokens", char_count)
    monkeypatch.setattr(cm, "count_text", lambda s: len(s or ""))
    monkeypatch.setattr(sm, "count_text", lambda s: len(s or ""))


def call(cid):
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": cid,
                "type": "function",
                "function": {"name": "lookup", "arguments": f'{{"id":"{cid}"}}'},
            }
        ],
    }


def result(cid, tokens):
    return {"role": "tool", "tool_call_id": cid, "name": "lookup", "content": "r" * (tokens - 4)}


def hidden(cid):
    """L2's placeholder for lookup({"id": cid}) (D12 format)."""
    return f'[output hidden: lookup({{"id":"{cid}"}})]'


def scenario(big=1490, c_result=100):
    """Scenario A from the module docstring; `big` is result B's token count."""
    return [
        user("u" * 46),
        call("A"),
        result("A", 100),
        say("a" * 46),
        user("u" * 46),
        call("B"),
        result("B", big),
        say("a" * 46),
        user("u" * 46),
        call("C"),
        result("C", c_result),
    ]


def manager(policy):
    fake = FakeSummarizer("S1", "S2", "S3")
    return make_manager(policy, B, R, summarizer=fake), fake


def budget(mgr, view):
    """What the trigger counts: the view (stub included) plus the summary block."""
    block = mgr.summary_block()
    return char_count(view) + (len(SUMMARY_SEP + block) if block else 0)


def check_round(mgr, history, view, event):
    """Invariants of every round, whatever the policy."""
    keep = cm.protected(history, cm.units(history))
    vis = mgr.visible_indices(history)
    assert keep <= set(vis)  # protected units survive
    for i in keep:  # ... verbatim, never masked
        assert i not in mgr.masked
    assert pairing_ok([m for m in view if not m.get("_stub")])
    assert event["tokens_after"] == budget(mgr, view)
    assert event["overshoot"] == (event["tokens_after"] > TARGET)
    assert event["view_idx"] == vis
    assert mgr.fired == event["round"]
    assert mgr.rounds + mgr.noop_rounds == mgr.fired and mgr.cut_rounds == 0


# --------------------------------------------------------------------------- #
# Round 1: protected (1504) > B. Every unprotected unit is compacted; target missed.
# --------------------------------------------------------------------------- #
FIRST = {  # policy: (rule, dropped, masked, summarized)
    # L1 drops oldest first, skipping {5, 6}; nothing it may drop is left, still > r·B.
    "L1": ("truncate", [0, 1, 2, 3, 4], [], []),
    # L2 masks result 2 first (6 is protected), then truncation drops every
    # unprotected unit, including the unit it has just masked.
    "L2": ("mask+truncate", [0, 1, 2, 3, 4], [2], []),
    # L3 folds every unit (any role) before `rest + reserve <= r·B` can hold; with
    # nothing left to drop, the truncation fallback does nothing and is not in the rule.
    "L3": ("summarize", [], [], [0, 1, 2, 3, 4]),
    # L4 folds only tool unit A, then truncates the customer and agent text.
    "L4": ("summarize+truncate", [0, 3, 4], [], [1, 2]),
}


@pytest.mark.parametrize("policy", POLICIES)
def test_round_one_compacts_everything_unprotected_and_overshoots(policy):
    h = scenario()[:7]
    mgr, fake = manager(policy)
    view, ev = mgr.compact(h)
    rule, dropped, masked, summarized = FIRST[policy]
    assert ev["tokens_before"] == 1768 > B
    assert (ev["rule"], ev["dropped"], ev["masked"], ev["summarized"]) == (
        rule,
        dropped,
        masked,
        summarized,
    )
    assert ev["compacted"] is True and ev["overshoot"] is True
    # The view is the stub plus the protected tool unit, above B even after the round.
    assert mgr.visible_indices(h) == [5, 6] and ev["stub"] is True
    assert view[0]["content"] == STUB_USER_TEXT and view[1:] == h[5:7]
    summary = BLOCK if policy in ("L3", "L4") else 0
    assert ev["tokens_after"] == STUB + 1504 + summary > B
    assert (mgr.rounds, mgr.noop_rounds, mgr.stub_inserts) == (1, 0, 1)
    assert len(fake.calls) == (1 if summary else 0)  # one summarizer call per round
    check_round(mgr, h, view, ev)


def test_l2_reports_a_mask_whose_unit_the_same_round_drops():
    """The L2 event lists index 2 in both `masked` and `dropped`; the snapshot, which is
    what rebuilds the view, keeps only masks inside the view."""
    h = scenario()[:7]
    mgr, _ = manager("L2")
    mgr.compact(h)
    assert 2 in mgr.masked and 2 in mgr.dropped
    assert mgr.snapshot(h)["masked"] == {}


# --------------------------------------------------------------------------- #
# Round 2, the very next call: still above B, so it fires again and compacts the one
# new unprotected unit (7). Unit B is still the newest tool unit, so still protected.
# --------------------------------------------------------------------------- #
SECOND = {  # policy: (rule, dropped, summarized, summary text, summarizer calls so far)
    "L1": ("truncate", [7], [], None, 0),
    "L2": ("truncate", [7], [], None, 0),  # nothing left to mask: 6 is protected
    "L3": ("summarize", [], [7], "S2", 2),  # folds the agent text with the old summary
    "L4": ("truncate", [7], [], "S1", 1),  # agent text is not eligible: no call
}


@pytest.mark.parametrize("policy", POLICIES)
def test_next_call_refires_while_protected_exceeds_B(policy):
    h = scenario()
    mgr, fake = manager(policy)
    mgr.compact(h[:7])
    view, ev = mgr.compact(h[:9])
    rule, dropped, summarized, text, n_calls = SECOND[policy]
    summary = BLOCK if text else 0
    assert ev is not None and ev["round"] == 2
    assert ev["tokens_before"] == 1604 + summary > B  # view [5, 6, 7, 8]
    assert (ev["rule"], ev["dropped"], ev["masked"], ev["summarized"]) == (
        rule,
        dropped,
        [],
        summarized,
    )
    assert mgr.visible_indices(h[:9]) == [5, 6, 8] and ev["stub"] is False
    assert ev["tokens_after"] == 1554 + summary > B and ev["overshoot"] is True
    assert (mgr.rounds, mgr.noop_rounds, len(fake.calls)) == (2, 0, n_calls)
    assert getattr(mgr, "summary", None) == text
    if policy == "L3":  # prior summary is sent
        assert "S1" in fake.calls[1]["user"]
    check_round(mgr, h[:9], view, ev)


# --------------------------------------------------------------------------- #
# Round 3: a newer tool unit (C) arrives, so unit B is no longer protected and the
# round reaches r·B again: the sawtooth resumes.
# --------------------------------------------------------------------------- #
THIRD = {  # policy: (rule, dropped, masked, summarized, view, tokens_after)
    "L1": ("truncate", [5, 6], [], [], [8, 9, 10], 164),
    # Masking result 6 is enough: view 14 + 39 + 50 + 14 + 100 = 217.
    "L2": ("mask", [], [6], [], [5, 6, 8, 9, 10], 4 + len(hidden("B")) + 14 + 50 + 114),
    # Fold B; then rest (164) + reserve (205) <= 500 stops the fold.
    "L3": ("summarize", [], [], [5, 6], [8, 9, 10], 164 + BLOCK),
    "L4": ("summarize", [], [], [5, 6], [8, 9, 10], 164 + BLOCK),
}


@pytest.mark.parametrize("policy", POLICIES)
def test_protection_lapses_when_a_newer_tool_unit_arrives(policy):
    h = scenario()
    mgr, _ = manager(policy)
    mgr.compact(h[:7])
    mgr.compact(h[:9])
    view, ev = mgr.compact(h)
    rule, dropped, masked, summarized, vis, after = THIRD[policy]
    assert ev["round"] == 3 and ev["tokens_before"] > B
    assert (ev["rule"], ev["dropped"], ev["masked"], ev["summarized"]) == (
        rule,
        dropped,
        masked,
        summarized,
    )
    assert mgr.visible_indices(h) == vis
    assert ev["tokens_after"] == after <= TARGET and ev["overshoot"] is False
    if policy == "L2":
        assert view[1]["content"] == hidden("B")
    check_round(mgr, h, view, ev)


LAST_USER = {  # policy: (rule, dropped, masked, summarized)
    "L1": ("truncate", [5, 6, 8], [], []),
    "L2": ("mask+truncate", [5, 6, 8], [6], []),
    "L3": ("summarize", [], [], [5, 6, 8]),
    "L4": ("summarize+truncate", [8], [], [5, 6]),
}


@pytest.mark.parametrize("policy", POLICIES)
def test_the_latest_customer_turn_is_not_protected(policy):
    """D11 protects the newest unit and the newest tool unit only. When the newest tool
    unit (C) is itself > B and the agent is called after its result, the only customer
    turn in the view (8) is compacted and the user-query stub takes its place."""
    h = scenario(c_result=1490)
    mgr, _ = manager(policy)
    mgr.compact(h[:7])
    mgr.compact(h[:9])
    view, ev = mgr.compact(h)
    rule, dropped, masked, summarized = LAST_USER[policy]
    assert (ev["rule"], ev["dropped"], ev["masked"], ev["summarized"]) == (
        rule,
        dropped,
        masked,
        summarized,
    )
    assert mgr.visible_indices(h) == [9, 10] and ev["stub"] is True
    assert not any(m["role"] == "user" and not m.get("_stub") for m in view)
    assert ev["overshoot"] is True and ev["tokens_after"] > B
    check_round(mgr, h, view, ev)


# --------------------------------------------------------------------------- #
# Nothing compactable: a no-op round, every call, never a loop or a crash.
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("policy", POLICIES)
def test_all_protected_view_above_B_is_a_noop_round_each_call(policy):
    h = [call("B"), result("B", 1490)]  # one tool unit: newest unit, all protected
    mgr, fake = manager(policy)
    for k in (1, 2, 3):  # same history again: fires again
        view, ev = mgr.compact(h)
        assert ev["round"] == k and ev["rule"] == "none" and ev["compacted"] is False
        assert (ev["dropped"], ev["masked"], ev["summarized"]) == ([], [], [])
        assert ev["tokens_before"] == ev["tokens_after"] == STUB + 1504
        assert ev["overshoot"] is True and view[1:] == h
        assert (mgr.rounds, mgr.noop_rounds, mgr.fired) == (0, k, k)
        check_round(mgr, h, view, ev)
    assert fake.calls == [] and mgr.summary_block() is None
    assert mgr.round_counts() == {"rounds": 0, "noop_rounds": 3, "cut_rounds": 0}


# --------------------------------------------------------------------------- #
# r·B < protected < B: the round overshoots r·B but lands under B, so the next call
# does not fire; the next round comes only when the view grows past B again.
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("policy", POLICIES)
def test_protected_between_target_and_B_overshoots_without_refiring(policy):
    # As scenario A, with result B at 696 tokens (unit 710: 500 < 710 < 1000) and a
    # 300-token first customer turn so that the call at len 7 is above B.
    h = scenario(big=696)
    h[0] = user("u" * 296)
    mgr, _ = manager(policy)
    summary = BLOCK if policy in ("L3", "L4") else 0

    view, ev = mgr.compact(h[:7])
    assert ev["tokens_before"] == 1224 > B
    rule, dropped, masked, summarized = FIRST[policy]  # same choices as scenario A
    assert (ev["rule"], ev["dropped"], ev["masked"], ev["summarized"]) == (
        rule,
        dropped,
        masked,
        summarized,
    )
    assert ev["tokens_after"] == STUB + 710 + summary
    assert TARGET < ev["tokens_after"] <= B and ev["overshoot"] is True
    check_round(mgr, h[:7], view, ev)

    # len 9: +100 tokens, stub no longer needed -> 810 (+ summary) <= B: no round.
    view, ev = mgr.compact(h[:9])
    assert ev is None and budget(mgr, view) == 810 + summary <= B
    assert mgr.fired == 1

    # len 11: +114 tokens. L1/L2: 924 <= B, still no round. L3/L4: the 80-token summary
    # block counts toward B (FP2 §2.3), so 1004 > B and they fire one call earlier.
    view, ev = mgr.compact(h)
    if summary:
        assert ev is not None and ev["tokens_before"] == 924 + summary > B
        assert ev["summarized"] == [5, 6] and ev["overshoot"] is False  # B now foldable
        check_round(mgr, h, view, ev)
    else:
        assert ev is None and budget(mgr, view) == 924 <= B and mgr.fired == 1
