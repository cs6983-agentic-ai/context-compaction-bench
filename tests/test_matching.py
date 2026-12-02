"""Write matching, labels and leaf scoring (spec §6.10, FP2 §2.5). Pure: no τ², no LLM."""

import pytest

from harness.evaluation.matching import assign


def _cost(table):
    return lambda i, j: table[i][j]


# ---------------------------------------------------------------- assignment solver
def test_assign_finds_minimum_cost():
    table = [[4, 1, 3], [2, 0, 5], [3, 2, 2]]
    assert assign(3, 3, _cost(table)) == [1, 0, 2]  # 1 + 2 + 2 = 5


def test_assign_rectangular_more_agent_than_gold():
    table = [[5, 0, 9, 0]]
    assert assign(1, 4, _cost(table)) == [1]  # tie → earliest agent call


def test_assign_rectangular_more_gold_than_agent():
    table = [[3], [1], [2]]
    assert assign(3, 1, _cost(table)) == [None, 0, None]


def test_forbidden_pairs_are_never_matched():
    table = [[None, None], [None, 7]]
    assert assign(2, 2, _cost(table)) == [None, 1]


def test_cardinality_comes_before_cost():
    # Matching g0-a0 alone costs 0 but leaves g1 unmatched; two matches cost 10.
    table = [[0, 5], [5, None]]
    assert assign(2, 2, _cost(table)) == [1, 0]


def test_ties_go_to_earlier_gold_with_earlier_agent():
    table = [[0, 0], [0, 0]]
    assert assign(2, 2, _cost(table)) == [0, 1]


def test_empty_sides():
    assert assign(0, 3, _cost([])) == []
    assert assign(2, 0, _cost([[], []])) == [None, None]


def test_too_many_gold_items_is_refused():
    with pytest.raises(ValueError):
        assign(17, 1, lambda i, j: 0)


# ---------------------------------------------------------------- normalization and leaves
from harness.evaluation.matching import MISSING, compare_args, norm_scalar  # noqa: E402


def _wrong(args_g, args_a):
    leaves, extra = compare_args(args_g, args_a)
    return [l.path for l in leaves if not l.right], extra


@pytest.mark.parametrize(
    "a,b,equal",
    [
        (500, 500.0, True),
        (500, "500", True),
        ("12.50", 12.5, True),
        (" Austin ", "Austin", True),
        ("Austin", "austin", False),  # τ² stores strings verbatim
        ("02134", 2134, False),  # leading zero: not a number
        (True, 1, False),
        (None, MISSING, True),  # an absent argument equals an explicit null
        ("", MISSING, False),
    ],
)
def test_norm_scalar(a, b, equal):
    assert (norm_scalar(a) == norm_scalar(b)) is equal


def test_all_equal_args_have_no_wrong_leaves():
    g = {"order_id": "#W1", "item_ids": ["1", "2"], "payment_method_id": "paypal_1"}
    leaves, extra = compare_args(g, dict(g))
    assert [l.path for l in leaves] == [
        "order_id",
        "item_ids[0]",
        "item_ids[1]",
        "payment_method_id",
    ]
    assert [l.arg for l in leaves] == ["order_id", "item_ids[]", "item_ids[]", "payment_method_id"]
    assert all(l.right for l in leaves) and extra == 0


def test_scalar_lists_are_multisets():
    g = {"item_ids": ["1", "2", "2"]}
    assert _wrong(g, {"item_ids": ["2", "1", "2"]}) == ([], 0)
    assert _wrong(g, {"item_ids": ["2", "1", "1"]}) == (["item_ids[2]"], 0)
    assert _wrong(g, {"item_ids": ["1", "2"]}) == (["item_ids[2]"], 0)
    assert _wrong(g, {"item_ids": ["1", "2", "2", "3"]}) == ([], 1)  # extra element


def test_item_ids_pair_with_new_item_ids_by_position():
    g = {"order_id": "#W1", "item_ids": ["a", "b"], "new_item_ids": ["x", "y"]}
    # Same pairs in another order: right.
    assert _wrong(g, {"order_id": "#W1", "item_ids": ["b", "a"], "new_item_ids": ["y", "x"]}) == (
        [],
        0,
    )
    # New items swapped between the two items: both new_item_ids leaves wrong.
    leaves, extra = compare_args(
        g, {"order_id": "#W1", "item_ids": ["a", "b"], "new_item_ids": ["y", "x"]}
    )
    assert [l.path for l in leaves] == [
        "order_id",
        "item_ids[0]",
        "item_ids[1]",
        "new_item_ids[0]",
        "new_item_ids[1]",
    ]
    assert [l.path for l in leaves if not l.right] == ["new_item_ids[0]", "new_item_ids[1]"]
    assert [l.agent for l in leaves if not l.right] == ["y", "x"]


def test_lists_of_dicts_use_inner_matching():
    p1 = {"first_name": "Ann", "last_name": "Lee", "dob": "1990-01-01"}
    p2 = {"first_name": "Bo", "last_name": "Kim", "dob": "1985-05-05"}
    g = {"reservation_id": "R1", "passengers": [p1, p2]}
    assert _wrong(g, {"reservation_id": "R1", "passengers": [p2, p1]}) == ([], 0)
    bad = {**p2, "dob": "1985-05-06"}
    assert _wrong(g, {"reservation_id": "R1", "passengers": [bad, p1]}) == (
        ["passengers[1].dob"],
        0,
    )
    # A missing passenger: all three of its leaves are wrong; an extra one adds 3 extra leaves.
    assert _wrong(g, {"reservation_id": "R1", "passengers": [p1]})[0] == [
        "passengers[1].first_name",
        "passengers[1].last_name",
        "passengers[1].dob",
    ]
    p3 = {"first_name": "Cy", "last_name": "Ng", "dob": "2000-01-01"}
    assert _wrong(g, {"reservation_id": "R1", "passengers": [p1, p2, p3]}) == ([], 3)


def test_missing_and_extra_keys():
    g = {"order_id": "#W1", "reason": "no longer needed"}
    leaves, extra = compare_args(g, {"order_id": "#W1"})
    assert [(l.path, l.agent, l.right) for l in leaves] == [
        ("order_id", "#W1", True),
        ("reason", MISSING, False),
    ]
    assert _wrong(g, {**g, "note": "x"}) == ([], 1)


def test_missing_write_leaves_are_all_wrong():
    g = {
        "order_id": "#W1",
        "item_ids": ["a"],
        "new_item_ids": ["x"],
        "payment_method_id": "paypal_1",
    }
    leaves, extra = compare_args(g, None)
    assert len(leaves) == 4 and not any(l.right for l in leaves) and extra == 0
    assert all(l.agent is MISSING for l in leaves)


def test_book_reservation_leaf_order_matches_provenance_flatten():
    g = {
        "user_id": "u1",
        "origin": "ORD",
        "destination": "PHL",
        "flight_type": "one_way",
        "cabin": "economy",
        "flights": [{"flight_number": "HAT271", "date": "2024-05-26"}],
        "passengers": [{"first_name": "A", "last_name": "B", "dob": "1957-10-05"}],
        "payment_methods": [{"payment_id": "certificate_1", "amount": 250}],
        "total_baggages": 0,
        "nonfree_baggages": 0,
        "insurance": "no",
    }
    leaves, _ = compare_args(g, g)
    assert [l.arg for l in leaves] == [
        "user_id",
        "origin",
        "destination",
        "flight_type",
        "cabin",
        "flights[].flight_number",
        "flights[].date",
        "passengers[].first_name",
        "passengers[].last_name",
        "passengers[].dob",
        "payment_methods[].payment_id",
        "payment_methods[].amount",
        "total_baggages",
        "nonfree_baggages",
        "insurance",
    ]
    assert leaves[5].path == "flights[0].flight_number"


# ---------------------------------------------------------------- write matching and labels
from harness.evaluation.matching import match_writes  # noqa: E402


def _w(name, **args):
    return {"name": name, "arguments": args}


def _c(name, error=False, created_id=None, **args):
    return {"name": name, "arguments": args, "error": error, "created_id": created_id}


def _labels(gold, calls):
    g, c = match_writes(gold, calls)
    return [r.label for r in g], [r.label for r in c]


def test_exact_write_is_correct():
    g, c = match_writes(
        [_w("cancel_pending_order", order_id="#W1", reason="ordered by mistake")],
        [_c("cancel_pending_order", order_id="#W1", reason="ordered by mistake")],
    )
    assert [(r.label, r.call_index, r.cost) for r in g] == [("correct", 0, 0)]
    assert [(r.label, r.gold_index) for r in c] == [("matched", 0)]
    assert g[0].primary_key == "order_id" and g[0].primary_value == "#W1"


def test_wrong_leaf_on_the_same_record_is_wrong_argument():
    g, _ = match_writes(
        [_w("modify_pending_order_payment", order_id="#W1", payment_method_id="gc_1")],
        [_c("modify_pending_order_payment", order_id="#W1", payment_method_id="pp_2")],
    )
    assert g[0].label == "wrong-argument" and g[0].cost == 1
    assert [l.path for l in g[0].leaves if not l.right] == ["payment_method_id"]


def test_another_record_is_missing_plus_extra():
    assert _labels(
        [_w("cancel_pending_order", order_id="#W1", reason="no longer needed")],
        [_c("cancel_pending_order", order_id="#W2", reason="no longer needed")],
    ) == (["missing"], ["extra"])


@pytest.mark.parametrize(
    "tool,key",
    [
        ("modify_user_address", "user_id"),
        ("book_reservation", "user_id"),
        ("send_certificate", "user_id"),
        ("update_reservation_baggages", "reservation_id"),
    ],
)
def test_primary_record_per_tool(tool, key):
    g, c = match_writes([_w(tool, **{key: "A", "x": 1})], [_c(tool, **{key: "B", "x": 1})])
    assert g[0].primary_key == key and g[0].label == "missing" and c[0].label == "extra"


def test_two_gold_writes_cross_matched_by_record():
    gold = [
        _w("cancel_pending_order", order_id="#W1", reason="r"),
        _w("cancel_pending_order", order_id="#W2", reason="r"),
    ]
    g, c = match_writes(
        gold,
        [
            _c("cancel_pending_order", order_id="#W2", reason="r"),
            _c("cancel_pending_order", order_id="#W1", reason="r"),
        ],
    )
    assert [(r.label, r.call_index) for r in g] == [("correct", 1), ("correct", 0)]


def test_writes_of_a_tool_without_gold_are_extra():
    assert _labels(
        [_w("cancel_pending_order", order_id="#W1", reason="r")],
        [
            _c("cancel_pending_order", order_id="#W1", reason="r"),
            _c("modify_user_address", user_id="u", zip="1"),
        ],
    ) == (["correct"], ["matched", "extra"])


def test_error_calls_are_excluded_but_listed():
    gold = [_w("cancel_pending_order", order_id="#W1", reason="r")]
    assert _labels(gold, [_c("cancel_pending_order", error=True, order_id="#W1", reason="r")]) == (
        ["missing"],
        ["error"],
    )
    assert _labels(
        gold,
        [
            _c("cancel_pending_order", error=True, order_id="#W1", reason="r"),
            _c("cancel_pending_order", order_id="#W1", reason="r"),
        ],
    ) == (["correct"], ["error", "matched"])
    assert _labels(gold, [_c("cancel_pending_order", error=None, order_id="#W1", reason="r")]) == (
        ["missing"],
        ["unanswered"],
    )
    _, c = match_writes(gold, [_c("cancel_pending_order", error=True, order_id="#W1", reason="r")])
    assert (c[0].primary_key, c[0].primary_value, c[0].gold_index) == ("order_id", "#W1", None)


def test_a_repeated_write_is_extra():
    assert _labels(
        [_w("cancel_pending_order", order_id="#W1", reason="r")],
        [
            _c("cancel_pending_order", order_id="#W1", reason="r"),
            _c("cancel_pending_order", order_id="#W1", reason="r"),
        ],
    ) == (["correct"], ["matched", "extra"])


def test_new_ids_are_canonicalized_by_creating_write():
    # Gold books A then B (τ² names them HATHAT, HATHAU) and adds a bag to B.
    # The agent books B first, so its B is HATHAT; its bag update is still correct.
    a = dict(user_id="u", flights=[{"flight_number": "HAT1", "date": "2024-05-20"}])
    b = dict(user_id="u", flights=[{"flight_number": "HAT2", "date": "2024-05-21"}])
    bags = dict(total_baggages=1, nonfree_baggages=0, payment_id="cc_1")
    gold = [
        _w("book_reservation", **a),
        _w("book_reservation", **b),
        _w("update_reservation_baggages", reservation_id="HATHAU", **bags),
    ]
    calls = [
        _c("book_reservation", created_id="HATHAT", **b),
        _c("book_reservation", created_id="HATHAU", **a),
        _c("update_reservation_baggages", reservation_id="HATHAT", **bags),
    ]
    g, c = match_writes(gold, calls)
    assert [(r.label, r.call_index) for r in g] == [("correct", 1), ("correct", 0), ("correct", 2)]
    assert c[2].canonical_arguments["reservation_id"] == "new:book_reservation:1"
    assert g[2].primary_value == "new:book_reservation:1"


def test_ids_created_by_unmatched_calls_never_equal_gold():
    gold = [_w("update_reservation_baggages", reservation_id="HATHAT", total_baggages=1)]
    calls = [
        _c("book_reservation", created_id="HATHAT", user_id="u"),
        _c("update_reservation_baggages", reservation_id="HATHAT", total_baggages=1),
    ]
    g, c = match_writes(gold, calls)
    # Gold never booked, so its HATHAT is a pre-existing ID and the agent's is new.
    assert g[0].label == "missing"
    assert c[1].canonical_arguments["reservation_id"] == "new:book_reservation:agent0"


# ---------------------------------------------------------------- messages → rows
import json  # noqa: E402

from harness.evaluation.matching import (  # noqa: E402
    AGENT_WRITE_COLUMNS,
    GOLD_WRITE_COLUMNS,
    LEAF_COLUMNS,
    SUMMARY_COLUMNS,
    agent_write_calls,
    episode_rows,
)

TOOLS = {
    "cancel_pending_order",
    "modify_pending_order_items",
    "book_reservation",
    "send_certificate",
}


def _call(cid, name, **args):
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [{"id": cid, "name": name, "arguments": args, "requestor": "assistant"}],
    }


def _result(cid, content="ok", error=False):
    return {"role": "tool", "id": cid, "content": content, "error": error, "requestor": "assistant"}


def test_agent_write_calls_pair_calls_with_results():
    msgs = [
        {"role": "user", "content": "hi"},
        _call("r1", "get_order_details", order_id="#W1"),
        _result("r1"),
        _call("w1", "cancel_pending_order", order_id="#W1", reason="r"),
        _result("w1", "Error: order is not pending", error=True),
        _call("w2", "book_reservation", user_id="u"),
        _result("w2", json.dumps({"reservation_id": "HATHAT", "user_id": "u"})),
        _call("w3", "send_certificate", user_id="u", amount=50),
        _result("w3", "Certificate certificate_3221322 added to user u with amount 50."),
        _call("w4", "cancel_pending_order", order_id="#W2", reason="r"),
    ]  # no result
    calls = agent_write_calls(msgs, TOOLS)
    assert [
        (c["call_index"], c["message_index"], c["tool_call_id"], c["error"], c["created_id"])
        for c in calls
    ] == [
        (0, 3, "w1", True, None),
        (1, 5, "w2", False, "HATHAT"),
        (2, 7, "w3", False, "certificate_3221322"),
        (3, 9, "w4", None, None),
    ]


def test_episode_rows_columns_and_leaf_scoring():
    gold = [
        {"name": "cancel_pending_order", "arguments": {"order_id": "#W1", "reason": "r"}},
        {
            "name": "modify_pending_order_items",
            "arguments": {
                "order_id": "#W2",
                "item_ids": ["a"],
                "new_item_ids": ["x"],
                "payment_method_id": "pp_1",
            },
        },
    ]
    msgs = [
        _call(
            "w1",
            "modify_pending_order_items",
            order_id="#W2",
            item_ids=["a"],
            new_item_ids=["y"],
            payment_method_id="pp_1",
        ),
        _result("w1"),
        _call("w2", "cancel_pending_order", order_id="#W9", reason="r"),
        _result("w2"),
    ]
    out = episode_rows("ep1", gold, msgs, TOOLS)
    gw, leaves, aw, s = out["gold_writes"], out["leaves"], out["agent_writes"], out["summary"]
    assert [list(r) for r in gw] == [GOLD_WRITE_COLUMNS] * 2
    assert [list(r) for r in leaves] == [LEAF_COLUMNS] * 6
    assert [list(r) for r in aw] == [AGENT_WRITE_COLUMNS] * 2
    assert list(s) == SUMMARY_COLUMNS
    assert [
        (r["label"], r["agent_call_index"], r["n_leaves"], r["n_wrong_leaves"]) for r in gw
    ] == [("missing", None, 2, 2), ("wrong-argument", 0, 4, 1)]
    assert [(r["leaf"], r["right_primary"], r["right_matched"]) for r in leaves] == [
        ("order_id", False, None),
        ("reason", False, None),
        ("order_id", True, True),
        ("item_ids[0]", True, True),
        ("new_item_ids[0]", False, False),
        ("payment_method_id", True, True),
    ]
    assert leaves[4]["gold_value"] == '"x"' and leaves[4]["agent_value"] == '"y"'
    assert leaves[0]["agent_value"] == ""
    assert [(r["label"], r["gold_index"]) for r in aw] == [("matched", 1), ("extra", None)]
    assert s == {
        "n_gold_writes": 2,
        "n_correct": 0,
        "n_wrong_argument": 1,
        "n_missing": 1,
        "n_extra_writes": 1,
        "n_error_writes": 0,
        "n_leaves": 6,
        "n_wrong_leaves_primary": 3,
        "n_matched_leaves": 4,
        "n_wrong_leaves_matched": 1,
    }
