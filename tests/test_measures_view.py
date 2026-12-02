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
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": cid,
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)},
            }
        ],
    }


HISTORY = [
    {"role": "system", "content": "policy"},
    call("pre_1", "get_order_details", order_id="#W1"),
    {
        "role": "tool",
        "tool_call_id": "pre_1",
        "name": "get_order_details",
        "content": json.dumps({"order_id": "#W1", "payment": "credit_card_9", "total": 120}),
    },
    {"role": "assistant", "content": "Hi, how can I help?"},
    {"role": "user", "content": "Please change the payment of #W1."},
    call("c1", "modify_pending_order_payment", order_id="#W1", payment_method_id="credit_card_9"),
    {
        "role": "tool",
        "tool_call_id": "c1",
        "name": "modify_pending_order_payment",
        "content": json.dumps({"order_id": "#W1"}),
    },
    {"role": "assistant", "content": "Done."},
]
VALUES = ["#W1", "credit_card_9", 120, 999]


def mc(k, n, **kw):
    return {"kind": "model_call", "call": k, "history_len": n, **kw}


def compaction(k, n, view_idx, masked=(), dropped=(), summarized=(), summary=None):
    return {
        "kind": "compaction",
        "call": k,
        "event": {"dropped": list(dropped), "masked": list(masked), "summarized": list(summarized)},
        "snapshot": {
            "history_len": n,
            "view_idx": list(view_idx),
            "masked": {str(i): placeholder(HISTORY, i) for i in masked},
            "summary": summary,
        },
    }


L0 = [{"kind": "meta"}, mc(1, 5), mc(2, 7), {"kind": "end"}]
MASKED = [
    {"kind": "meta"},
    compaction(1, 5, [1, 2, 3, 4], masked=[2]),
    mc(1, 5),
    mc(2, 7),
    {"kind": "end"},
]
SUMMARIZED = [
    {"kind": "meta"},
    compaction(
        1, 5, [4], summarized=[1, 2, 3], summary="[summary] Order #W1 is paid with credit_card_9."
    ),
    mc(1, 5),
    mc(2, 7),
    {"kind": "end"},
]
LATE = [
    {"kind": "meta"},
    mc(1, 5),
    compaction(2, 7, [3, 4, 5, 6], dropped=[1, 2]),
    mc(2, 7),
    {"kind": "end"},
]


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
    h = HISTORY[1:]  # system messages are never in a view
    since_tool = count_tokens(h[:4]) - count_tokens(h[:2])
    assert since_tool > 0
    assert ep.tokens_since_visible(1, VALUES) == [0, since_tool, since_tool, None]
    # at call 2 the agent's own write call (index 5) is the newest occurrence of both IDs
    since_call = count_tokens(h[:6]) - count_tokens(h[:5])
    assert ep.tokens_since_visible(2, ["credit_card_9", 120]) == [
        since_call,
        count_tokens(h[:6]) - count_tokens(h[:2]),
    ]


def test_usage_sums_agent_and_summarizer_tokens_and_counts_rounds():
    recs = [
        {"kind": "meta"},
        {
            "kind": "summarizer_call",
            "call": 1,
            "ok": True,
            "usage": {"prompt_tokens": 50, "completion_tokens": 7},
        },
        {"kind": "summarizer_call", "call": 1, "ok": False, "usage": None},
        compaction(1, 5, [4], summarized=[1, 2, 3], summary="s"),
        mc(1, 5, prompt_tokens=100, completion_tokens=10, stub=False),
        compaction(2, 7, [4, 5, 6], dropped=[3]),
        mc(2, 7, prompt_tokens=None, completion_tokens=None, stub=True),
        {"kind": "end"},
    ]
    ep = EpisodeMeasures(recs, HISTORY)
    assert ep.usage() == {
        "n_model_calls": 2,
        "agent_prompt_tokens": 100,
        "agent_completion_tokens": 10,
        "summarizer_calls": 2,
        "summarizer_failures": 1,
        "summarizer_infra_failures": 0,
        "summarizer_prompt_tokens": 50,
        "summarizer_completion_tokens": 7,
        "agent_tokens": 167,
        "rounds": 2,
        "noop_rounds": 0,
        "cut_rounds": 0,
        "first_round_call": 1,
        "stub_calls": 1,
        "agent_length_cuts": 0,
        "summary_length_cuts": 0,
    }
    # D39: an endpoint failure is a summarizer_call with infra true (no field: older trace)
    recs[2] = {**recs[2], "infra": True, "error_class": "APIConnectionError"}
    u = EpisodeMeasures(recs, HISTORY).usage()
    assert (u["summarizer_failures"], u["summarizer_infra_failures"]) == (1, 1)
    assert EpisodeMeasures(L0, HISTORY).usage()["rounds"] == 0
    assert EpisodeMeasures(L0, HISTORY).usage()["first_round_call"] is None


def test_usage_counts_agent_replies_cut_at_the_completion_cap():
    """D48: a model_call with finish_reason "length" is a cut reply; no field (older trace) is not."""
    recs = [
        {"kind": "meta"},
        mc(1, 5, finish_reason="length"),
        mc(2, 7, finish_reason="tool_calls"),
        mc(3, 9, finish_reason="length"),
        mc(4, 11),
        {"kind": "end"},
    ]
    assert EpisodeMeasures(recs, HISTORY).usage()["agent_length_cuts"] == 2
    assert EpisodeMeasures(L0, HISTORY).usage()["agent_length_cuts"] == 0


def test_usage_counts_summaries_cut_at_the_summary_cap():
    """D49: an accepted summarizer reply with finish_reason "length"; a failed one is not."""
    recs = [
        {"kind": "meta"},
        {"kind": "summarizer_call", "ok": True, "finish_reason": "length"},
        {"kind": "summarizer_call", "ok": True, "finish_reason": "stop"},
        {"kind": "summarizer_call", "ok": False, "finish_reason": "length"},
        {"kind": "end"},
    ]
    assert EpisodeMeasures(recs, HISTORY).usage()["summary_length_cuts"] == 1


def noop(k, n, view_idx):
    rec = compaction(k, n, view_idx)
    rec["event"]["compacted"] = False
    return rec


def test_a_noop_round_is_not_a_compaction_round():
    recs = [
        {"kind": "meta"},
        noop(1, 5, [1, 2, 3, 4]),
        mc(1, 5),
        {
            **compaction(2, 7, [3, 4, 5, 6], dropped=[1, 2]),
            "event": {"dropped": [1, 2], "masked": [], "summarized": [], "compacted": True},
        },
        mc(2, 7),
        {"kind": "end", "rounds": 1, "noop_rounds": 1, "cut_rounds": 1},
    ]
    u = EpisodeMeasures(recs, HISTORY).usage()
    assert (u["rounds"], u["noop_rounds"], u["cut_rounds"], u["first_round_call"]) == (1, 1, 1, 2)


def test_an_older_trace_without_compacted_counts_every_record_as_a_round():
    u = EpisodeMeasures(LATE, HISTORY).usage()
    assert (u["rounds"], u["noop_rounds"], u["cut_rounds"], u["first_round_call"]) == (1, 0, 0, 2)


def test_agent_tokens_include_empty_reply_retries():
    retry = [
        {"prompt_tokens": 90, "completion_tokens": 0},
        {"prompt_tokens": 95, "completion_tokens": 1},
    ]
    summ = {
        "kind": "summarizer_call",
        "call": 2,
        "ok": True,
        "usage": {"prompt_tokens": 50, "completion_tokens": 7},
    }
    calls = [
        mc(1, 5, prompt_tokens=100, completion_tokens=10, retry_usage=retry),
        summ,
        mc(2, 7, prompt_tokens=120, completion_tokens=5, retry_usage=[]),
    ]
    # no agent_usage in `end` (older trace): model calls + their retries + summarizer
    u = EpisodeMeasures([{"kind": "meta"}, *calls, {"kind": "end"}], HISTORY).usage()
    assert (u["agent_prompt_tokens"], u["agent_completion_tokens"]) == (405, 16)
    assert u["agent_tokens"] == 405 + 16 + 57
    # end.agent_usage is preferred when present
    end = {
        "kind": "end",
        "agent_usage": {
            "prompt_tokens": 1000,
            "completion_tokens": 20,
            "retry_prompt_tokens": 185,
            "retry_completion_tokens": 1,
        },
    }
    u = EpisodeMeasures([{"kind": "meta"}, *calls, end], HISTORY).usage()
    assert (u["agent_prompt_tokens"], u["agent_completion_tokens"]) == (1000, 20)
    assert u["agent_tokens"] == 1000 + 20 + 57


# --------------------------------------------------------------------------- #
# SHOULD: re-lookups, re-asks, auth compliance (fp4-5e8.6)
# --------------------------------------------------------------------------- #
from harness.evaluation.measures import auth_compliant, reasks, relookups  # noqa: E402

WRITES = {"modify_pending_order_payment"}


def result(cid, name, obj, error=False):
    return {
        "role": "tool",
        "tool_call_id": cid,
        "name": name,
        "content": json.dumps(obj),
        "_error": error,
    }


RECOVERY = [
    {"role": "system", "content": "policy"},  # 0
    call("pre_1", "get_order_details", order_id="#W1"),  # 1 preload
    result("pre_1", "get_order_details", {"order_id": "#W1"}),  # 2
    {"role": "assistant", "content": "Hi"},  # 3
    {"role": "user", "content": "Change #W1 to credit_card_9 please."},  # 4
    call("c1", "get_order_details", order_id="#W1"),  # 5 re-lookup
    result("c1", "get_order_details", {"order_id": "#W1"}),  # 6
    call(
        "c2", "modify_pending_order_payment", order_id="#W1", payment_method_id="credit_card_9"
    ),  # 7 write
    result("c2", "modify_pending_order_payment", {"order_id": "#W1"}),  # 8
    call("c3", "get_order_details", order_id="#W1"),  # 9 after write
    result("c3", "get_order_details", {"order_id": "#W1"}),  # 10
    {"role": "user", "content": "And it was #W1, with credit_card_9."},  # 11 re-ask
    call("c4", "get_user_details", user_id="u1"),  # 12 first fetch
    result("c4", "get_user_details", {"user_id": "u1"}),  # 13
]
RECOVERY_TRACE = [
    {"kind": "meta", "preload_msgs": 3},
    compaction(1, 5, [3, 4], dropped=[1, 2]),
    mc(1, 5),
    mc(2, 7),
    mc(3, 9),
    mc(4, 12),
    {"kind": "end"},
]


def test_relookups_flag_after_write_and_hidden_previous_fetch():
    ep = EpisodeMeasures(RECOVERY_TRACE, RECOVERY)
    assert relookups(ep, WRITES) == {
        "n_relookups": 2,
        "n_relookups_after_write": 1,
        "n_relookups_prev_hidden": 1,
    }
    full = [{"kind": "meta", "preload_msgs": 3}, mc(1, 5), mc(2, 7), mc(3, 9), mc(4, 12)]
    assert relookups(EpisodeMeasures(full, RECOVERY), WRITES)["n_relookups_prev_hidden"] == 0


def test_reasks_count_user_turns_restating_a_value_already_given():
    assert reasks(RECOVERY, ["#W1", "credit_card_9", "u1"]) == 1
    assert reasks(RECOVERY[:11], ["#W1"]) == 0


def test_auth_compliance():
    said = [
        {"role": "user", "content": "My user id is mia_li_3668."},
        call("c1", "cancel_reservation", reservation_id="X"),
    ]
    assert auth_compliant("airline", said, "mia_li_3668", {"cancel_reservation"}) is True
    assert (
        auth_compliant("airline", said[1:] + said[:1], "mia_li_3668", {"cancel_reservation"})
        is False
    )
    looked_up = [
        call("c1", "find_user_id_by_email", email="a@b.c"),
        {
            "role": "tool",
            "tool_call_id": "c1",
            "name": "find_user_id_by_email",
            "content": "u1",
            "_error": False,
        },
        call("c2", "modify_pending_order_payment", order_id="#W1"),
    ]
    assert auth_compliant("retail", looked_up, "u1", WRITES) is True
    assert auth_compliant("retail", looked_up, "u2", WRITES) is False
    assert auth_compliant("retail", looked_up[:2], "u1", WRITES) is None  # no write
