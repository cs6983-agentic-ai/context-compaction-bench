"""Per-episode measures from a trace and its history (spec §6.10): decision call,
value-in-context, under-pressure, tokens-since-visible, usage, rounds. Pure: synthetic
trace records and bridge-dict histories; cl100k token counts."""
import json

import pytest

from harness import tokens
from harness.context_manager import placeholder
from harness.evaluation.measures import EpisodeMeasures
from harness.tokens import count_tokens


@pytest.fixture(autouse=True)
def _cl100k():
    tokens.reset()
    yield
    tokens.reset()


def call(cid, name, **args):
    return {"role": "assistant", "content": None, "tool_calls": [
        {"id": cid, "type": "function",
         "function": {"name": name, "arguments": json.dumps(args)}}]}


HISTORY = [
    {"role": "system", "content": "policy"},
    call("pre_1", "get_order_details", order_id="#W1"),
    {"role": "tool", "tool_call_id": "pre_1", "name": "get_order_details",
     "content": json.dumps({"order_id": "#W1", "payment": "credit_card_9", "total": 120})},
    {"role": "assistant", "content": "Hi, how can I help?"},
    {"role": "user", "content": "Please change the payment of #W1."},
    call("c1", "modify_pending_order_payment", order_id="#W1", payment_method_id="credit_card_9"),
    {"role": "tool", "tool_call_id": "c1", "name": "modify_pending_order_payment",
     "content": json.dumps({"order_id": "#W1"})},
    {"role": "assistant", "content": "Done."},
]
VALUES = ["#W1", "credit_card_9", 120, 999]


def mc(k, n, **kw):
    return {"kind": "model_call", "call": k, "history_len": n, **kw}


def compaction(k, n, view_idx, masked=(), dropped=(), summarized=(), summary=None):
    return {"kind": "compaction", "call": k,
            "event": {"dropped": list(dropped), "masked": list(masked),
                      "summarized": list(summarized)},
            "snapshot": {"history_len": n, "view_idx": list(view_idx),
                         "masked": {str(i): placeholder(HISTORY, i) for i in masked},
                         "summary": summary}}


L0 = [{"kind": "meta"}, mc(1, 5), mc(2, 7), {"kind": "end"}]
MASKED = [{"kind": "meta"}, compaction(1, 5, [1, 2, 3, 4], masked=[2]), mc(1, 5), mc(2, 7),
          {"kind": "end"}]
SUMMARIZED = [{"kind": "meta"},
              compaction(1, 5, [4], summarized=[1, 2, 3],
                         summary="[summary] Order #W1 is paid with credit_card_9."),
              mc(1, 5), mc(2, 7), {"kind": "end"}]
LATE = [{"kind": "meta"}, mc(1, 5), compaction(2, 7, [3, 4, 5, 6], dropped=[1, 2]), mc(2, 7),
        {"kind": "end"}]


def test_decision_call_is_the_call_that_produced_the_message_or_the_last_call():
    ep = EpisodeMeasures(L0, HISTORY)
    assert ep.decision_call(5) == 1 and ep.decision_call(7) == 2
    assert ep.decision_call(None) == 2
    assert ep.history_len(1) == 5


def test_value_in_context_full_view():
    assert EpisodeMeasures(L0, HISTORY).in_context(1, VALUES) == [True, True, True, False]


def test_masking_placeholder_keeps_arguments_only():
    ep = EpisodeMeasures(MASKED, HISTORY)
    assert ep.in_context(1, VALUES) == [True, False, False, False]
    assert ep.lost_before(1, VALUES) == [True, True, True, False]


def test_summary_block_counts_as_context():
    ep = EpisodeMeasures(SUMMARIZED, HISTORY)
    assert ep.in_context(1, VALUES) == [True, True, False, False]
    assert ep.lost_before(1, VALUES) == [True, True, True, False]


def test_a_round_after_the_decision_does_not_count():
    ep = EpisodeMeasures(LATE, HISTORY)
    assert ep.lost_before(1, VALUES) == [False, False, False, False]
    assert ep.lost_before(2, VALUES) == [True, True, True, False]
    assert EpisodeMeasures(L0, HISTORY).lost_before(2, VALUES) == [False] * 4


def test_tokens_since_visible_on_the_full_history():
    ep = EpisodeMeasures(L0, HISTORY)
    h = HISTORY[1:]                                  # system messages are never in a view
    since_tool = count_tokens(h[:4]) - count_tokens(h[:2])
    assert since_tool > 0
    assert ep.tokens_since_visible(1, VALUES) == [0, since_tool, since_tool, None]
    # at call 2 the agent's own write call (index 5) is the newest occurrence of both IDs
    since_call = count_tokens(h[:6]) - count_tokens(h[:5])
    assert ep.tokens_since_visible(2, ["credit_card_9", 120]) == [
        since_call, count_tokens(h[:6]) - count_tokens(h[:2])]


def test_usage_sums_agent_and_summarizer_tokens_and_counts_rounds():
    recs = [{"kind": "meta"},
            {"kind": "summarizer_call", "call": 1, "ok": True,
             "usage": {"prompt_tokens": 50, "completion_tokens": 7}},
            {"kind": "summarizer_call", "call": 1, "ok": False, "usage": None},
            compaction(1, 5, [4], summarized=[1, 2, 3], summary="s"),
            mc(1, 5, prompt_tokens=100, completion_tokens=10, stub=False),
            compaction(2, 7, [4, 5, 6], dropped=[3]),
            mc(2, 7, prompt_tokens=None, completion_tokens=None, stub=True),
            {"kind": "end"}]
    ep = EpisodeMeasures(recs, HISTORY)
    assert ep.usage() == {
        "n_model_calls": 2, "agent_prompt_tokens": 100, "agent_completion_tokens": 10,
        "summarizer_calls": 2, "summarizer_failures": 1, "summarizer_prompt_tokens": 50,
        "summarizer_completion_tokens": 7, "agent_tokens": 167, "rounds": 2,
        "first_round_call": 1, "stub_calls": 1}
    assert EpisodeMeasures(L0, HISTORY).usage()["rounds"] == 0
    assert EpisodeMeasures(L0, HISTORY).usage()["first_round_call"] is None
