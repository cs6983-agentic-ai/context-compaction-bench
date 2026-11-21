"""Write matching, labels and leaf scoring (spec §6.10, FP2 §2.5). Pure: no τ², no LLM."""
import pytest

from harness.evaluation.matching import assign


def _cost(table):
    return lambda i, j: table[i][j]


# ---------------------------------------------------------------- assignment solver
def test_assign_finds_minimum_cost():
    table = [[4, 1, 3],
             [2, 0, 5],
             [3, 2, 2]]
    assert assign(3, 3, _cost(table)) == [1, 0, 2]          # 1 + 2 + 2 = 5


def test_assign_rectangular_more_agent_than_gold():
    table = [[5, 0, 9, 0]]
    assert assign(1, 4, _cost(table)) == [1]                  # tie → earliest agent call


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


@pytest.mark.parametrize("a,b,equal", [
    (500, 500.0, True),
    (500, "500", True),
    ("12.50", 12.5, True),
    (" Austin ", "Austin", True),
    ("Austin", "austin", False),          # τ² stores strings verbatim
    ("02134", 2134, False),               # leading zero: not a number
    (True, 1, False),
    (None, MISSING, True),                # an absent argument equals an explicit null
    ("", MISSING, False),
])
def test_norm_scalar(a, b, equal):
    assert (norm_scalar(a) == norm_scalar(b)) is equal


def test_all_equal_args_have_no_wrong_leaves():
    g = {"order_id": "#W1", "item_ids": ["1", "2"], "payment_method_id": "paypal_1"}
    leaves, extra = compare_args(g, dict(g))
    assert [l.path for l in leaves] == ["order_id", "item_ids[0]", "item_ids[1]",
                                        "payment_method_id"]
    assert [l.arg for l in leaves] == ["order_id", "item_ids[]", "item_ids[]",
                                       "payment_method_id"]
    assert all(l.right for l in leaves) and extra == 0


def test_scalar_lists_are_multisets():
    g = {"item_ids": ["1", "2", "2"]}
    assert _wrong(g, {"item_ids": ["2", "1", "2"]}) == ([], 0)
    assert _wrong(g, {"item_ids": ["2", "1", "1"]}) == (["item_ids[2]"], 0)
    assert _wrong(g, {"item_ids": ["1", "2"]}) == (["item_ids[2]"], 0)
    assert _wrong(g, {"item_ids": ["1", "2", "2", "3"]}) == ([], 1)    # extra element


def test_item_ids_pair_with_new_item_ids_by_position():
    g = {"order_id": "#W1", "item_ids": ["a", "b"], "new_item_ids": ["x", "y"]}
    # Same pairs in another order: right.
    assert _wrong(g, {"order_id": "#W1", "item_ids": ["b", "a"], "new_item_ids": ["y", "x"]}) \
        == ([], 0)
    # New items swapped between the two items: both new_item_ids leaves wrong.
    leaves, extra = compare_args(g, {"order_id": "#W1", "item_ids": ["a", "b"],
                                     "new_item_ids": ["y", "x"]})
    assert [l.path for l in leaves] == ["order_id", "item_ids[0]", "item_ids[1]",
                                        "new_item_ids[0]", "new_item_ids[1]"]
    assert [l.path for l in leaves if not l.right] == ["new_item_ids[0]", "new_item_ids[1]"]
    assert [l.agent for l in leaves if not l.right] == ["y", "x"]


def test_lists_of_dicts_use_inner_matching():
    p1 = {"first_name": "Ann", "last_name": "Lee", "dob": "1990-01-01"}
    p2 = {"first_name": "Bo", "last_name": "Kim", "dob": "1985-05-05"}
    g = {"reservation_id": "R1", "passengers": [p1, p2]}
    assert _wrong(g, {"reservation_id": "R1", "passengers": [p2, p1]}) == ([], 0)
    bad = {**p2, "dob": "1985-05-06"}
    assert _wrong(g, {"reservation_id": "R1", "passengers": [bad, p1]}) \
        == (["passengers[1].dob"], 0)
    # A missing passenger: all three of its leaves are wrong; an extra one adds 3 extra leaves.
    assert _wrong(g, {"reservation_id": "R1", "passengers": [p1]})[0] == [
        "passengers[1].first_name", "passengers[1].last_name", "passengers[1].dob"]
    p3 = {"first_name": "Cy", "last_name": "Ng", "dob": "2000-01-01"}
    assert _wrong(g, {"reservation_id": "R1", "passengers": [p1, p2, p3]}) == ([], 3)


def test_missing_and_extra_keys():
    g = {"order_id": "#W1", "reason": "no longer needed"}
    leaves, extra = compare_args(g, {"order_id": "#W1"})
    assert [(l.path, l.agent, l.right) for l in leaves] == [
        ("order_id", "#W1", True), ("reason", MISSING, False)]
    assert _wrong(g, {**g, "note": "x"}) == ([], 1)


def test_missing_write_leaves_are_all_wrong():
    g = {"order_id": "#W1", "item_ids": ["a"], "new_item_ids": ["x"],
         "payment_method_id": "paypal_1"}
    leaves, extra = compare_args(g, None)
    assert len(leaves) == 4 and not any(l.right for l in leaves) and extra == 0
    assert all(l.agent is MISSING for l in leaves)


def test_book_reservation_leaf_order_matches_provenance_flatten():
    g = {"user_id": "u1", "origin": "ORD", "destination": "PHL", "flight_type": "one_way",
         "cabin": "economy",
         "flights": [{"flight_number": "HAT271", "date": "2024-05-26"}],
         "passengers": [{"first_name": "A", "last_name": "B", "dob": "1957-10-05"}],
         "payment_methods": [{"payment_id": "certificate_1", "amount": 250}],
         "total_baggages": 0, "nonfree_baggages": 0, "insurance": "no"}
    leaves, _ = compare_args(g, g)
    assert [l.arg for l in leaves] == [
        "user_id", "origin", "destination", "flight_type", "cabin",
        "flights[].flight_number", "flights[].date",
        "passengers[].first_name", "passengers[].last_name", "passengers[].dob",
        "payment_methods[].payment_id", "payment_methods[].amount",
        "total_baggages", "nonfree_baggages", "insurance"]
    assert leaves[5].path == "flights[0].flight_number"
