"""Tests for analysis/study/stats.py (spec §6.11, §14)."""

import numpy as np
import pytest

from analysis.study import stats

TBD = {"airline": [f"a{i}" for i in range(26)], "retail": [str(i) for i in range(103)]}


# --- Task 1: weights ---------------------------------------------------------------------------

def test_weights_shape_and_stratification():
    W = stats.weights(TBD, n_boot=500, seed=1)
    assert W.matrix.shape == (500, 129)
    assert W.n_boot == 500 and W.seed == 1
    dom = np.array([d for d, _ in W.tasks])
    assert (W.matrix[:, dom == "airline"].sum(axis=1) == 26).all()
    assert (W.matrix[:, dom == "retail"].sum(axis=1) == 103).all()
    assert W.matrix.min() >= 0
    assert abs(W.matrix.mean() - 1.0) < 0.01


def test_weights_default_matches_prereg_draft():
    W = stats.weights(TBD)
    assert W.matrix.shape == (2000, 129)
    assert W.seed == 20261207


def test_weights_task_order_sorted_by_domain_then_task():
    W = stats.weights({"retail": ["2", "1"], "airline": ["b", "a"]}, n_boot=3, seed=0)
    assert W.tasks == (("airline", "a"), ("airline", "b"), ("retail", "1"), ("retail", "2"))
    assert W.index[("retail", "2")] == 3


def test_weights_deterministic_given_seed():
    a = stats.weights(TBD, n_boot=200, seed=7)
    b = stats.weights({k: list(reversed(v)) for k, v in reversed(TBD.items())}, n_boot=200, seed=7)
    c = stats.weights(TBD, n_boot=200, seed=8)
    assert np.array_equal(a.matrix, b.matrix)
    assert not np.array_equal(a.matrix, c.matrix)


def test_weights_single_domain():
    W = stats.weights({"retail": ["1", "2", "3"]}, n_boot=100, seed=0)
    assert W.matrix.shape == (100, 3)
    assert (W.matrix.sum(axis=1) == 3).all()


@pytest.mark.parametrize("bad", [{}, {"retail": []}, {"retail": ["1", "1"]}])
def test_weights_rejects_bad_input(bad):
    with pytest.raises(ValueError):
        stats.weights(bad, n_boot=10, seed=0)
