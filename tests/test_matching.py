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
