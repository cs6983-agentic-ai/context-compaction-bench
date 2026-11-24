"""L3 summarization and L4 mask-and-summarize (spec §6.4; FP2 §2.3), driven by
FakeSummarizer. Tokens: 1 per character (messages via char_count, bare text via len)."""
import pytest
from tests.llm_errors import connection_refused  # noqa: E402

from harness import context_manager as cm
from harness import summarizer as sm
from harness.context_manager import (
    SUMMARY_FOOTER, SUMMARY_HEADER, SUMMARY_SEP, make_manager,
)
from harness.summarizer import FakeSummarizer, Reply, summary_cap
from tests.test_context_manager_state import (
    agent_call_points, call_unit, char_count, conversation, pairing_ok, real, say, user,
)


@pytest.fixture(autouse=True)
def char_tokens(monkeypatch):
    monkeypatch.setattr(cm, "count_tokens", char_count)
    monkeypatch.setattr(cm, "count_text", lambda s: len(s or ""))
    monkeypatch.setattr(sm, "count_text", lambda s: len(s or ""))


class Trace:
    def __init__(self):
        self.calls = []

    def summarizer_call(self, **fields):
        self.calls.append(fields)


def total(mgr, view):
    """What the budget counts: the view plus the summary block."""
    block = mgr.summary_block()
    return char_count(view) + (len(SUMMARY_SEP + block) if block else 0)


def drive(mgr, msgs):
    """Call the manager at every agent call point; return (views, events)."""
    views, events = [], []
    for n in agent_call_points(msgs):
        view, event = mgr.compact(msgs[:n])
        views.append(view)
        events.append(event)
    return views, events


# --------------------------------------------------------------------------- #
# Construction
# --------------------------------------------------------------------------- #
def test_l0_to_l2_keep_the_three_argument_signature():
    for p in ("L0", "L1", "L2"):
        mgr = make_manager(p, 1000, 0.5)
        assert mgr.policy == p and mgr.summary_block() is None and mgr.summary_tokens() == 0


@pytest.mark.parametrize("policy", ["L3", "L4"])
def test_l3_l4_need_a_summarizer(policy):
    with pytest.raises(ValueError, match="needs a summarizer"):
        make_manager(policy, 1000, 0.5)
    mgr = make_manager(policy, 1000, 0.5, summarizer=FakeSummarizer())
    assert mgr.policy == policy and mgr.compacts
    assert mgr.cap == summary_cap(1000, 0.5) == 125
    wrapper = len(SUMMARY_SEP + SUMMARY_HEADER + "\n" + "\n" + SUMMARY_FOOTER)
    assert mgr.reserve == mgr.cap + wrapper + cm.SEAM_SLACK
    assert mgr.summary_block() is None
    d = mgr.describe()
    assert (d["policy"], d["B"], d["target"], d["summary_cap"]) == (policy, 1000, 500, 125)
    assert d["summary_prompt_sha256"] == sm.prompt_sha256(policy)
    assert d["summarizer"] == {"kind": "fake"}


# --------------------------------------------------------------------------- #
# L3
# --------------------------------------------------------------------------- #
def test_l3_sawtooth_counts_the_summary_and_fits_r_B():
    msgs = conversation()
    mgr = make_manager("L3", trigger_budget_B=1500, r=0.5, summarizer=FakeSummarizer())
    views, events = drive(mgr, msgs)
    fired = [i for i, e in enumerate(events) if e]
    assert len(fired) >= 3 and mgr.rounds == len(fired)
    for i in fired:
        e = events[i]
        assert e["rule"] == "summarize" and e["summarized"] and not e["dropped"]
        assert e["tokens_before"] > mgr.B
        assert e["tokens_after"] == total(mgr, views[i]) <= mgr.target
        assert e["summary_ok"] is True and e["summary_attempts"] == 1
        assert e["cap"] == mgr.cap and e["summary_tokens"] == len(SUMMARY_SEP + mgr.summary_block())
    for v, e in zip(views, events):
        assert pairing_ok(real(v))
        if e is None:
            assert total(mgr, v) <= mgr.B     # the trigger counts the summary block too


def test_l3_reserves_the_cap_before_the_call():
    # The summary comes back as long as allowed (hard-cut to C): C + rest still fits r·B.
    msgs = conversation()
    long = Reply("s" * 5000, "stop")
    mgr = make_manager("L3", 1500, 0.5, summarizer=FakeSummarizer(*[long] * 10))
    views, events = drive(mgr, msgs)
    fired = [e for e in events if e]
    assert len(fired) >= 2 and mgr.summary == "s" * mgr.cap
    block = len(SUMMARY_SEP + SUMMARY_HEADER + "\n" + "s" * mgr.cap + "\n" + SUMMARY_FOOTER)
    for e in fired:
        assert e["rule"] == "summarize" and e["summary_cut"] is True
        assert e["summary_tokens"] == block <= mgr.reserve
        assert e["tokens_after"] <= mgr.target


def test_l3_folds_the_oldest_units_of_any_role_and_never_the_protected_ones():
    msgs = conversation(6)
    mgr = make_manager("L3", trigger_budget_B=char_count(msgs) - 1, r=0.5,
                       summarizer=FakeSummarizer())
    view, event = mgr.compact(msgs)
    first_visible = min(mgr.visible_indices(msgs))
    assert set(event["summarized"]) == set(range(first_visible))   # a contiguous prefix
    assert any(msgs[i]["role"] == "user" for i in event["summarized"])
    assert view[-1] is msgs[-1] and pairing_ok(real(view))


def test_l3_re_summarizes_the_old_summary_with_the_new_units():
    msgs = conversation(20)
    fake = FakeSummarizer("SUMMARY-ONE", "SUMMARY-TWO")
    mgr = make_manager("L3", 1500, 0.5, summarizer=fake)
    drive(mgr, msgs)
    assert len(fake.calls) >= 3
    assert "<EVENT role=PRIOR_SUMMARY>" not in fake.calls[0]["user"]
    assert fake.calls[1]["user"].startswith("<EVENT role=PRIOR_SUMMARY>SUMMARY-ONE</EVENT>")
    assert fake.calls[2]["user"].startswith("<EVENT role=PRIOR_SUMMARY>SUMMARY-TWO</EVENT>")


def test_summarizer_sees_the_rest_of_the_view_as_read_only_context():
    msgs = conversation(6)
    fake = FakeSummarizer()
    mgr = make_manager("L3", char_count(msgs) - 1, 0.5, summarizer=fake)
    view, event = mgr.compact(msgs)
    folded, context = fake.calls[0]["user"].split("<CONTEXT>")
    assert folded.count("<EVENT ") == len(sm.render_events([msgs[i] for i in event["summarized"]]))
    assert context.count("<EVENT ") == len(sm.render_events(view))


def test_summary_block_wraps_the_text():
    mgr = make_manager("L3", 1500, 0.5, summarizer=FakeSummarizer(*["the summary"] * 20))
    drive(mgr, conversation())
    assert mgr.summary_block() == f"{SUMMARY_HEADER}\nthe summary\n{SUMMARY_FOOTER}"
    assert SUMMARY_HEADER == "[System-generated context summary — not said by the customer]"


# --------------------------------------------------------------------------- #
# L4
# --------------------------------------------------------------------------- #
def tool_heavy(n_turns=12):
    """Like a retail episode: tool output dominates the history."""
    msgs = []
    for t in range(n_turns):
        msgs += [user(f"customer turn {t}")] + call_unit(f"c{t}", size=600) + [say(f"reply {t}")]
    return msgs


def test_l4_keeps_dialogue_verbatim_and_folds_only_tool_units():
    msgs = tool_heavy(10)
    fake = FakeSummarizer()
    mgr = make_manager("L4", 3000, 0.5, summarizer=fake)
    views, events = drive(mgr, msgs)
    fired = [e for e in events if e]
    assert len(fired) >= 2 and all(e["rule"] == "summarize" for e in fired)
    folded = {i for e in fired for i in e["summarized"]}
    assert folded and all(msgs[i]["role"] == "tool" or msgs[i].get("tool_calls") for i in folded)
    seen = msgs[:agent_call_points(msgs)[-1]]
    texts = [m for m in seen if not m.get("tool_calls") and m["role"] != "tool"]
    assert all(m in views[-1] for m in texts)             # every user/agent text still there
    for c in fake.calls:
        assert "role=CUSTOMER" not in c["user"].split("<CONTEXT>")[0]
        assert "at most" in c["system"] and "record" in c["system"]


def test_l4_falls_back_to_truncation_when_folding_all_tool_units_is_not_enough():
    msgs = []
    for t in range(6):
        msgs += [user(f"turn {t} " + "u" * 150)] + call_unit(f"c{t}", size=40) + [say("a" * 150)]
    mgr = make_manager("L4", trigger_budget_B=char_count(msgs) - 1, r=0.3,
                       summarizer=FakeSummarizer())
    view, event = mgr.compact(msgs)
    assert event["rule"] == "summarize+truncate"
    assert any(msgs[i]["role"] == "user" for i in event["dropped"])
    assert event["tokens_after"] == total(mgr, view) <= mgr.target
    assert pairing_ok(real(view))


def test_l4_with_nothing_left_to_fold_just_truncates():
    msgs = [user("u" * 400), say("a" * 400), user("u" * 400), say("a" * 400)]
    fake = FakeSummarizer()
    mgr = make_manager("L4", char_count(msgs) - 1, 0.5, summarizer=fake)
    _, event = mgr.compact(msgs)
    assert event["rule"] == "truncate" and fake.calls == [] and mgr.summary is None


# --------------------------------------------------------------------------- #
# Failures (spec §6.4)
# --------------------------------------------------------------------------- #
def round_two(policy, second, trace=None):
    """(manager, view, event) right after round 2 of `conversation()`: round 1 summarizes
    to "FIRST", and the round-2 summarizer request answers `second`."""
    msgs = conversation()
    mgr = make_manager(policy, 1500, 0.5, summarizer=FakeSummarizer("FIRST", second),
                       trace=trace)
    for n in agent_call_points(msgs):
        view, event = mgr.compact(msgs[:n])
        if event and event["round"] == 2:
            return mgr, view, event
    raise AssertionError("round 2 never fired")


FAILURES = {"empty": "", "model": RuntimeError("model said nonsense"),
            "infra": connection_refused()}


@pytest.mark.parametrize("policy", ["L3", "L4"])
@pytest.mark.parametrize("kind", FAILURES)
def test_failed_call_keeps_the_old_summary_and_drops_what_it_would_fold(policy, kind):
    """D39: a failed summary (empty reply, model error, endpoint failure) keeps the old
    summary and drops exactly the units a successful round folds: the same cut point.
    (The successful run's round-2 summary has the same length as the kept one, so any
    truncation after the fold is the same too.)"""
    _, ok_view, ok = round_two(policy, "FIRS2")
    mgr, view, e = round_two(policy, FAILURES[kind])
    assert ok["rule"].startswith("summarize") and ok["summarized"]
    assert e["rule"] == ok["rule"].replace("summarize", "summarize_failed")
    assert e["compacted"] is True and e["summarized"] == []
    assert e["dropped"] == sorted(ok["summarized"] + ok["dropped"])
    assert e["view_idx"] == ok["view_idx"] and real(view) == real(ok_view)
    assert e["summary_ok"] is False and mgr.summary == "FIRST"
    assert e["tokens_after"] <= mgr.target and pairing_ok(real(view))
    assert mgr.summary_usage["failures"] == 1
    assert e["summary_infra"] is (kind == "infra")
    assert mgr.summary_usage["infra_failures"] == (kind == "infra")
    assert mgr.round_counts() == {"rounds": 2, "noop_rounds": 0, "cut_rounds": 0}


def test_failed_first_round_has_no_summary_and_still_drops():
    msgs = conversation(6)
    mgr = make_manager("L3", char_count(msgs) - 1, 0.5,
                       summarizer=FakeSummarizer(connection_refused()))
    view, event = mgr.compact(msgs)
    assert event["rule"] == "summarize_failed" and event["dropped"]
    assert mgr.summary is None and mgr.summary_block() is None
    assert event["tokens_after"] <= mgr.target and pairing_ok(real(view))


def test_failed_call_leaves_the_summary_text_unchanged():
    mgr, _, event = round_two("L3", "")
    assert event["rule"] == "summarize_failed" and mgr.summary == "FIRST"


def test_a_length_cut_summary_is_hard_cut_used_and_flagged():
    """D49: one request; the cut reply is the summary and the round records it."""
    msgs = conversation(6)
    fake = FakeSummarizer(Reply("x" * 900, "length"), Reply("y" * 900, "length"))
    mgr = make_manager("L3", char_count(msgs) - 1, 0.5, summarizer=fake)
    _, event = mgr.compact(msgs)
    assert event["rule"] == "summarize" and event["summary_attempts"] == 1
    assert event["summary_cut"] is True and event["summary_length"] is True
    assert mgr.summary == "x" * mgr.cap
    assert [c["max_tokens"] for c in fake.calls] == [mgr.cap]


def test_infrastructure_error_does_not_escape_the_round():
    """D39: a summarizer endpoint failure never ends the episode; it is logged and counted."""
    trace = Trace()
    mgr, _, event = round_two("L3", connection_refused(), trace=trace)
    assert event["rule"] == "summarize_failed" and event["summary_infra"] is True
    failed = [c for c in trace.calls if not c["ok"]]
    assert [(c["round"], c["infra"], c["error_class"]) for c in failed] == [
        (2, True, "APIConnectionError")]
    assert mgr.round_counts()["cut_rounds"] == 0


def test_an_exception_outside_the_summarizer_call_still_escapes(monkeypatch):
    """Harness bugs (here: a broken prompt template) still crash the round, as before."""
    def broken(policy, limit):
        raise KeyError("template")
    monkeypatch.setattr(sm, "system_prompt", broken)
    msgs = conversation(6)
    mgr = make_manager("L3", char_count(msgs) - 1, 0.5, summarizer=FakeSummarizer())
    with pytest.raises(KeyError):
        mgr.compact(msgs)
    assert mgr.round_counts() == {"rounds": 0, "noop_rounds": 0, "cut_rounds": 1}


def test_each_call_is_logged_with_its_round():
    msgs = conversation()
    trace = Trace()
    mgr = make_manager("L3", 1500, 0.5, summarizer=FakeSummarizer(), trace=trace)
    _, events = drive(mgr, msgs)
    rounds = [e["round"] for e in events if e]
    assert [c["round"] for c in trace.calls] == rounds
    assert all(c["ok"] and c["policy"] == "L3" and c["input"].endswith("</CONTEXT>")
               for c in trace.calls)
    assert mgr.summary_usage["calls"] == len(trace.calls)
