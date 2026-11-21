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


# --- Task 2: per-task sums and weighted estimators --------------------------------------------

import pandas as pd  # noqa: E402

RS = (0.3, 0.5, 0.7)


def make_df(shift=None, tbd=TBD, seeds=(1, 2), policies=("L1", "L2", "L3", "L4"), rs=RS,
            noise=0.1, rng_seed=0):
    """Synthetic episode table: per-task difficulty + per-condition shift + episode noise."""
    shift = shift or {}
    rng = np.random.default_rng(rng_seed)
    conds = [("L0", np.nan)] + [(p, r) for p in policies for r in rs]
    rows = []
    for dom in sorted(tbd):
        for task in tbd[dom]:
            base = rng.uniform(0.2, 0.7)
            for seed in seeds:
                for pol, r in conds:
                    s = shift.get((pol, r), shift.get(pol, 0.0))
                    acc = base + s + rng.normal(0, noise)
                    succ = int(rng.uniform() < min(max(base + s, 0), 1))
                    rows.append(dict(domain=dom, task=task, seed=seed, policy=pol, r=r,
                                     accuracy=acc, success=succ,
                                     tokens=float(rng.integers(1000, 5000))))
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def df():
    return make_df()


@pytest.fixture(scope="module")
def W():
    return stats.weights(TBD, n_boot=400, seed=3)


def test_boot_mean_point_is_episode_mean(df, W):
    b = stats.boot_mean(df, "accuracy", ("L2", 0.5), W)
    sel = df[(df.policy == "L2") & (df.r == 0.5)]
    assert b.point == pytest.approx(sel.accuracy.mean())
    assert b.dist.shape == (400,)


def test_boot_mean_replicate_equals_bruteforce(df, W):
    b = stats.boot_mean(df, "accuracy", ("L3", 0.3), W)
    sel = df[(df.policy == "L3") & (df.r == 0.3)]
    for rep in (0, 17, 399):
        w = sel.apply(lambda e: W.matrix[rep, W.index[(e.domain, e.task)]], axis=1)
        assert b.dist[rep] == pytest.approx((w * sel.accuracy).sum() / w.sum())


def test_boot_mean_l0_and_r_pooled(df, W):
    l0 = stats.boot_mean(df, "accuracy", "L0", W)
    assert l0.point == pytest.approx(df[df.policy == "L0"].accuracy.mean())
    pooled = stats.boot_mean(df, "accuracy", stats.Cond("L2", RS), W)
    per_r = [stats.boot_mean(df, "accuracy", ("L2", r), W) for r in RS]
    assert pooled.point == pytest.approx(df[df.policy == "L2"].accuracy.mean())
    assert np.allclose(pooled.dist, np.mean([b.dist for b in per_r], axis=0))


def test_boot_ratio_point_and_zero_successes(df, W):
    b = stats.boot_ratio(df, "tokens", "success", ("L1", 0.7), W)
    sel = df[(df.policy == "L1") & (df.r == 0.7)]
    assert b.point == pytest.approx(sel.tokens.sum() / sel.success.sum())
    d0 = df.assign(success=0)
    z = stats.boot_ratio(d0, "tokens", "success", ("L1", 0.7), W)
    assert z.point == np.inf and np.isinf(z.dist).all()


def test_boot_is_deterministic(df):
    a = stats.boot_mean(df, "accuracy", ("L2", 0.5), stats.weights(TBD, n_boot=300, seed=9))
    b = stats.boot_mean(df, "accuracy", ("L2", 0.5), stats.weights(TBD, n_boot=300, seed=9))
    assert np.array_equal(a.dist, b.dist)


def _drop(df, **match):
    m = np.ones(len(df), bool)
    for k, v in match.items():
        m &= (df[k] == v).to_numpy()
    return df[~m]


@pytest.mark.parametrize("mutate", [
    lambda d: _drop(d, policy="L2", r=0.5, domain="retail", task="5", seed=2),   # missing pair
    lambda d: pd.concat([d, d[(d.policy == "L2") & (d.r == 0.5)].head(1)]),      # duplicate
    lambda d: _drop(d, policy="L2", domain="retail", task="5"),                   # task absent
    lambda d: pd.concat([d, d[d.policy != "L1"].assign(task="999")]),           # unknown task
    lambda d: d.assign(accuracy=d.accuracy.where(d.index != d.index[
        ((d.policy == "L2") & (d.r == 0.5)).to_numpy().argmax()]))               # NaN outcome
])
def test_missing_or_broken_pairs_raise(df, W, mutate):
    with pytest.raises(stats.PairingError):
        stats.contrast(mutate(df), "accuracy", ("L3", 0.5), ("L2", 0.5), W)


def test_pooled_condition_needs_same_units_in_every_r(df, W):
    d = _drop(df, policy="L2", r=0.7, seed=2)
    with pytest.raises(stats.PairingError):
        stats.boot_mean(d, "accuracy", stats.Cond("L2", RS), W)
    with pytest.raises(stats.PairingError):
        stats.boot_mean(df, "accuracy", ("L9", 0.5), W)


def test_complete_seeds(df, W):
    d = _drop(df, policy="L1", r=0.3, domain="airline", task="a3", seed=2)
    assert stats.complete_seeds(d, [("L2", 0.5), "L0"]) == [1, 2]
    assert stats.complete_seeds(d, [("L2", 0.5), ("L1", 0.3)]) == [1]


def test_block_excluded_task_seed_still_pairs(df, W):
    """U14: a (task, seed) block dropped from every condition keeps the rest paired."""
    d = _drop(df, domain="retail", task="7", seed=2)
    assert stats.complete_seeds(d, [("L2", 0.5), ("L1", 0.3)]) == [1, 2]
    c = stats.contrast(d, "accuracy", ("L3", 0.5), ("L2", 0.5), W)
    assert np.isfinite(c.dist).all()
