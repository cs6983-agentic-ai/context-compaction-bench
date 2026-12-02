"""Per-episode provenance labels, where a value occurs in a message, and same-customer
confusion (spec §6.10; FP2 §2.5). Pure: dict histories and a dict DB, no τ²."""

import json

from harness.evaluation.provenance import (
    CustomerIndex,
    MessageValues,
    episode_labels,
    leaf_confusion,
    record_confusions,
)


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


def result(cid, name, obj, error=False):
    content = obj if isinstance(obj, str) else json.dumps(obj)
    return {"role": "tool", "tool_call_id": cid, "name": name, "content": content, "_error": error}


def user(text):
    return {"role": "user", "content": text}


def agent(text):
    return {"role": "assistant", "content": text}


# --------------------------------------------------------------------------- #
# MessageValues
# --------------------------------------------------------------------------- #
def test_json_tool_output_is_compared_leaf_wise_numbers_as_numbers():
    mv = MessageValues(
        result(
            "c1",
            "get_order_details",
            {"order_id": "#W1", "total": 500.0, "items": [{"price": 12.5}]},
        )
    )
    assert mv.holds("#W1") and mv.holds("W1")
    assert mv.holds(500) and mv.holds("500.00") and mv.holds(12.5)
    assert not mv.holds(50) and not mv.holds("#W2")


def test_user_text_matches_paraphrases_and_reports_exactness():
    mv = MessageValues(user("I fly on May 26 and my order is #W1."))
    assert mv.holds("2024-05-26") and mv.holds("#W1")
    assert mv.match("#W1") == "exact"
    assert mv.match("2024-05-26") == "fuzzy"
    assert mv.match("#W9") is None


def test_tool_call_arguments_and_masking_placeholder_hold_their_values():
    assert MessageValues(call("c1", "get_order_details", order_id="#W7")).holds("#W7")
    placeholder = {
        "role": "tool",
        "tool_call_id": "c1",
        "name": "get_order_details",
        "content": '[output hidden: get_order_details({"order_id": "#W7"})]',
    }
    mv = MessageValues(placeholder)
    assert mv.holds("#W7") and not mv.holds("credit_card_1")


def test_non_json_tool_output_is_text():
    mv = MessageValues(result("c1", "calculate", "Error: order #W3 not found", error=True))
    assert mv.holds("#W3")


# --------------------------------------------------------------------------- #
# episode_labels
# --------------------------------------------------------------------------- #
GOLD = [
    {
        "name": "modify_pending_order_payment",
        "arguments": {"order_id": "#W1", "payment_method_id": "credit_card_9", "amount": 77},
    }
]

HISTORY = [
    {"role": "system", "content": "policy"},
    call("pre_1", "get_user_details", user_id="u1"),
    result(
        "pre_1",
        "get_user_details",
        {"user_id": "u1", "orders": ["#W1", "#W2"], "payment_methods": {"credit_card_9": {}}},
    ),
    agent("Hi, how can I help?"),
    user("Please change the payment of order #W1."),
    call(
        "c2",
        "modify_pending_order_payment",
        order_id="#W1",
        payment_method_id="credit_card_9",
        amount=77,
    ),
    result("c2", "modify_pending_order_payment", {"order_id": "#W1", "amount": 77}),
    user("Thanks. It was 77 dollars."),
]


def labels(rows):
    return {r["leaf"]: r["episode_label"] for r in rows}


def test_dialogue_record_only_derived_before_the_matched_call():
    rows = episode_labels(HISTORY, GOLD, cutoffs=[5])
    assert labels(rows) == {
        "order_id": "dialogue",
        "payment_method_id": "record-only",
        "amount": "derived",
    }
    assert [(r["gold_index"], r["leaf_index"], r["arg"]) for r in rows] == [
        (0, 0, "order_id"),
        (0, 1, "payment_method_id"),
        (0, 2, "amount"),
    ]
    assert rows[1]["value"] == "credit_card_9" and not any(r["user_fuzzy"] for r in rows)


def test_missing_write_takes_the_label_at_episode_end():
    # The 77 said after the write counts once the cutoff is the episode end; the write
    # tool's own output (amount 77) never counts as a record.
    assert labels(episode_labels(HISTORY, GOLD, cutoffs=[None]))["amount"] == "dialogue"
    no_user = [m for m in HISTORY if m.get("content") != "Thanks. It was 77 dollars."]
    assert labels(episode_labels(no_user, GOLD, cutoffs=[None]))["amount"] == "derived"


def test_error_outputs_are_not_records_and_paraphrase_is_flagged():
    gold = [
        {
            "name": "cancel_reservation",
            "arguments": {"reservation_id": "ABC123", "date": "2024-05-26"},
        }
    ]
    hist = [
        user("I travel May 26."),
        call("c1", "get_reservation_details", reservation_id="ABC123"),
        result("c1", "get_reservation_details", "Error: reservation ABC123 not found", error=True),
    ]
    rows = episode_labels(hist, gold, cutoffs=[None])
    assert labels(rows) == {"reservation_id": "derived", "date": "dialogue"}
    assert [r["user_fuzzy"] for r in rows] == [False, True]


# --------------------------------------------------------------------------- #
# Same-customer confusion
# --------------------------------------------------------------------------- #
RETAIL_DB = {
    "users": {
        "u1": {
            "orders": ["#W1", "#W2"],
            "payment_methods": {
                "credit_card_9": {"id": "credit_card_9", "source": "card"},
                "paypal_5": {"id": "paypal_5", "source": "paypal"},
            },
        },
        "u2": {"orders": ["#W3"], "payment_methods": {"paypal_8": {"id": "paypal_8"}}},
    },
    "orders": {
        "#W1": {"order_id": "#W1", "items": [{"item_id": "111", "product_id": "p1"}]},
        "#W2": {"order_id": "#W2", "items": [{"item_id": "222", "product_id": "p2"}]},
        "#W3": {"order_id": "#W3", "items": [{"item_id": "333", "product_id": "p3"}]},
    },
    "products": {
        "p1": {"variants": {"111": {"item_id": "111", "price": 10}}},
        "p2": {"variants": {"222": {"item_id": "222", "price": 20}}},
        "p3": {"variants": {"333": {"item_id": "333", "price": 30}}},
    },
}
INDEX = CustomerIndex.build("retail", RETAIL_DB, "u1")


def test_leaf_confusion_names_the_other_records():
    assert leaf_confusion(INDEX, "payment_method_id", "credit_card_9", "paypal_5") == [
        "payment_method:paypal_5"
    ]
    assert leaf_confusion(INDEX, "item_ids[]", "111", "222") == ["item:222", "order:#W2"]


def test_no_leaf_confusion_for_right_typo_stranger_missing_or_low_info():
    assert leaf_confusion(INDEX, "payment_method_id", "credit_card_9", "credit_card_9") == []
    assert leaf_confusion(INDEX, "payment_method_id", "credit_card_9", "credit_card_8") == []
    assert leaf_confusion(INDEX, "payment_method_id", "credit_card_9", "paypal_8") == []
    assert leaf_confusion(INDEX, "payment_method_id", "credit_card_9", None) == []
    assert leaf_confusion(INDEX, "flights[].cabin", "economy", "paypal_5") == []


def _gold(i, tool, pv, label):
    return {
        "gold_index": i,
        "tool": tool,
        "primary_key": "order_id",
        "primary_value": pv,
        "label": label,
    }


def _call(j, tool, pv, label):
    return {
        "call_index": j,
        "tool": tool,
        "primary_key": "order_id",
        "primary_value": pv,
        "label": label,
    }


def test_record_confusion_pairs_a_missing_write_with_an_extra_write_to_another_record():
    gold = [
        _gold(0, "cancel_pending_order", "#W1", "missing"),
        _gold(1, "modify_pending_order_address", "#W2", "correct"),
    ]
    calls = [
        _call(0, "cancel_pending_order", "#W3", "extra"),  # a stranger's order
        _call(1, "cancel_pending_order", "#W2", "error"),  # changed nothing
        _call(2, "modify_pending_order_address", "#W2", "matched"),
        _call(3, "cancel_pending_order", "#W2", "extra"),
    ]
    assert record_confusions(INDEX, gold, calls) == {0: 3}


def test_no_record_confusion_without_a_qualifying_extra():
    gold = [_gold(0, "cancel_pending_order", "#W1", "missing")]
    assert (
        record_confusions(
            INDEX,
            gold,
            [
                _call(0, "modify_pending_order_address", "#W2", "extra"),  # other tool
                _call(1, "cancel_pending_order", "#W1", "extra"),
            ],
        )
        == {}
    )  # same record
    user_keyed = [{**_gold(0, "modify_user_address", "u1", "missing"), "primary_key": "user_id"}]
    assert (
        record_confusions(
            INDEX,
            user_keyed,
            [{**_call(0, "modify_user_address", "u2", "extra"), "primary_key": "user_id"}],
        )
        == {}
    )
