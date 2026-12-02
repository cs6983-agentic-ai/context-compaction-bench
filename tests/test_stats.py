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


def test_weights_default_matches_prereg():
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


def make_df(
    shift=None,
    tbd=TBD,
    seeds=(1, 2),
    policies=("L1", "L2", "L3", "L4"),
    rs=RS,
    noise=0.1,
    rng_seed=0,
):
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
                    rows.append(
                        dict(
                            domain=dom,
                            task=task,
                            seed=seed,
                            policy=pol,
                            r=r,
                            accuracy=acc,
                            success=succ,
                            tokens=float(rng.integers(1000, 5000)),
                        )
                    )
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


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: _drop(d, policy="L2", r=0.5, domain="retail", task="5", seed=2),  # missing pair
        lambda d: pd.concat([d, d[(d.policy == "L2") & (d.r == 0.5)].head(1)]),  # duplicate
        lambda d: _drop(d, policy="L2", domain="retail", task="5"),  # task absent
        lambda d: pd.concat([d, d[d.policy != "L1"].assign(task="999")]),  # unknown task
        lambda d: d.assign(
            accuracy=d.accuracy.where(
                d.index != d.index[((d.policy == "L2") & (d.r == 0.5)).to_numpy().argmax()]
            )
        ),  # NaN outcome
    ],
)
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
    """U14: a (task, seed) block excluded from every condition keeps the seed complete."""
    d = _drop(df, domain="retail", task="7", seed=2)
    excluded = {("retail", "7", 2)}
    assert stats.complete_seeds(d, [("L2", 0.5), ("L1", 0.3)], excluded=excluded) == [1, 2]
    c = stats.contrast(d, "accuracy", ("L3", 0.5), ("L2", 0.5), W)
    assert np.isfinite(c.dist).all()


def test_partial_seed_is_incomplete(df):
    """Review B2: a seed that never ran some tasks (in any condition) is not complete, even for
    conditions that cover every task the seed has; completeness is judged on the global task set."""
    d = df[~((df.seed == 2) & df.task.isin(["a1", "a2", "50"]))]
    assert stats.complete_seeds(d, [("L2", 0.5), "L0"]) == [1]
    assert stats.complete_seeds(d[d.seed == 2], [("L2", 0.5), "L0"]) == [2]  # alone: global = own


def test_excluded_block_only_covers_its_own_seed(df):
    d = _drop(df, domain="retail", task="7")  # task absent from both seeds
    assert stats.complete_seeds(d, [("L2", 0.5), "L0"]) == [1, 2]
    d = _drop(df, domain="retail", task="7", seed=2)
    assert 2 not in stats.complete_seeds(d, ["L0"], excluded={("retail", "7", 1)})
    assert stats.complete_seeds(d, ["L0"], excluded={("retail", "7", 2)}) == [1, 2]


def test_weights_carry_excluded_blocks():
    W = stats.weights(TBD, n_boot=10, seed=1, excluded=[("retail", 7, 2)])
    assert W.excluded == frozenset({("retail", "7", 2)})
    assert W.subset(["retail"]).excluded == W.excluded
    assert stats.weights(TBD, n_boot=10, seed=1).excluded == frozenset()
    assert W.key == stats.weights(TBD, n_boot=10, seed=1).key  # same replicates


# --- Task 3: contrasts, CI, p-values, TOST ----------------------------------------------------


def test_bootstrap_recovers_planted_15pp_effect():
    d = make_df(shift={("L3", 0.5): 0.15}, rng_seed=11)
    W = stats.weights(TBD, seed=20261207)
    c = stats.contrast(d, "accuracy", ("L3", 0.5), ("L2", 0.5), W)
    lo, hi = c.ci()
    assert c.point == pytest.approx(0.15, abs=0.03)
    assert lo < 0.15 < hi and lo > 0
    assert c.p_two_sided() == pytest.approx(1 / 2001 * 2)
    null = stats.contrast(d, "accuracy", ("L1", 0.5), ("L2", 0.5), W)
    assert null.ci()[0] < 0 < null.ci()[1]


def test_planted_effect_ci_coverage():
    W = stats.weights(TBD, n_boot=1000, seed=5)
    hits = 0
    for k in range(40):
        d = make_df(
            shift={("L3", 0.5): 0.15},
            rng_seed=100 + k,
            seeds=(1,),
            policies=("L2", "L3"),
            rs=(0.5,),
        )
        c = stats.contrast(d, "accuracy", ("L3", 0.5), ("L2", 0.5), W)
        lo, hi = c.ci()
        hits += lo <= 0.15 <= hi
    assert hits >= 34  # nominal 95% of 40 = 38; allow sampling slack


def test_percentile_ci_matches_numpy_and_handles_inf():
    rng = np.random.default_rng(0)
    x = rng.normal(size=2000)
    assert np.allclose(stats.percentile_ci(x), np.quantile(x, [0.025, 0.975]))
    assert np.allclose(stats.percentile_ci(x, alpha=0.1), np.quantile(x, [0.05, 0.95]))
    for n_inf in (3, 4):  # upper quantile lands on finite→inf, inf→inf
        y = np.r_[np.arange(100.0 - n_inf), np.full(n_inf, np.inf)]
        lo, hi = stats.percentile_ci(y)
        assert lo == pytest.approx(np.quantile(y, 0.025)) and hi == np.inf
    assert np.isnan(stats.percentile_ci(np.r_[x, np.nan])).all()


def test_p_values_follow_prereg_formulas():
    d = np.r_[np.full(10, -1.0), np.full(90, 1.0)]  # B = 100
    assert stats.p_two_sided(d) == pytest.approx(2 * 11 / 101)
    assert stats.p_two_sided(-d) == pytest.approx(2 * 11 / 101)
    assert stats.p_two_sided(np.zeros(100)) == 1.0
    assert stats.p_margin_upper(d, 1.0) == pytest.approx(91 / 101)  # H0: δ ≥ 1
    assert stats.p_margin_upper(d, 1.5) == pytest.approx(1 / 101)
    assert stats.p_margin_lower(d, -1.0) == pytest.approx(11 / 101)  # H0: δ ≤ −1
    assert stats.tost_p(d, 1.5) == pytest.approx(1 / 101)
    assert stats.tost_p(d, 1.0) == pytest.approx(91 / 101)
    assert stats.p_two_sided(d, null=-1.0) == pytest.approx(2 * 11 / 101)
    assert stats.p_two_sided(d, null=-2.0) == pytest.approx(2 / 101)
    assert stats.p_two_sided(np.r_[d, -d], null=0.0) == 1.0
    assert stats.p_two_sided(d, null=2.0) == pytest.approx(2 / 101)


def test_tost_tight_vs_straddling():
    rng = np.random.default_rng(1)
    tight = rng.normal(0.0, 0.03, 2000)
    wide = rng.normal(0.08, 0.03, 2000)
    assert stats.tost_p(tight, 0.10) < 0.01
    assert stats.tost_p(wide, 0.10) > 0.2
    with pytest.raises(ValueError):
        stats.tost_p(tight, -0.1)


def test_boot_algebra_refuses_mixed_weights(df):
    a = stats.boot_mean(df, "accuracy", ("L2", 0.5), stats.weights(TBD, n_boot=50, seed=1))
    b = stats.boot_mean(df, "accuracy", ("L3", 0.5), stats.weights(TBD, n_boot=50, seed=2))
    with pytest.raises(ValueError):
        a - b
    half = (a + a) * 0.5
    assert half.point == pytest.approx(a.point) and np.allclose(half.dist, a.dist)
    s = a.summary()
    assert set(s) == {"point", "ci_lo", "ci_hi", "p", "n_boot"}


def test_ratio_contrast_uses_ratio_of_sums(df, W):
    c = stats.contrast(df, "tokens", ("L3", 0.5), ("L2", 0.5), W, den="success")
    a = stats.boot_ratio(df, "tokens", "success", ("L3", 0.5), W)
    b = stats.boot_ratio(df, "tokens", "success", ("L2", 0.5), W)
    assert c.point == pytest.approx(a.point - b.point)
    rho = b / a
    assert rho.point == pytest.approx(b.point / a.point)


# --- Task 4: selection inside replicates -----------------------------------------------------

POOL = (0.3, 0.5, 0.7)


def test_select_max_is_reselected_per_replicate(W):
    d = make_df(shift={"L1": 0.0, "L2": 0.004, "L3": -0.05}, rng_seed=3)
    bs = stats.boot_means(d, "accuracy", [stats.Cond(p, POOL) for p in ("L1", "L2", "L3")], W)
    best, sel = stats.select(bs, "max")
    stack = np.vstack([b.dist for b in bs])
    assert np.array_equal(best.dist, stack.max(axis=0))
    assert (best.dist >= bs[0].dist).all() and (best.dist >= bs[1].dist).all()
    assert set(np.unique(sel.index)) == {0, 1}  # L1 and L2 both win some replicates
    assert sel.point_index == int(np.argmax([b.point for b in bs]))
    assert best.point == max(b.point for b in bs)
    worst, wsel = stats.select(bs, "min")
    assert np.array_equal(worst.dist, stack.min(axis=0)) and wsel.point_index == 2
    with pytest.raises(ValueError):
        stats.select(bs, "median")


def test_take_uses_the_same_selected_policy(W):
    d = make_df(shift={"L1": 0.0, "L2": 0.004}, rng_seed=4)
    conds = [stats.Cond(p, POOL) for p in ("L1", "L2", "L3")]
    acc = stats.boot_means(d, "accuracy", conds, W)
    tps = stats.boot_means(d, "tokens", conds, W, den="success")
    _, sel = stats.select(acc, "max")
    t = stats.take(tps, sel)
    for b in (0, 5, 77):
        assert t.dist[b] == tps[sel.index[b]].dist[b]
    assert t.point == tps[sel.point_index].point
    l4 = stats.boot_mean(d, "accuracy", stats.Cond("L4", POOL), W)
    a8 = l4 - stats.select(acc, "max")[0]  # Acc(L4) − Acc(best single)
    assert a8.point == pytest.approx(l4.point - max(b.point for b in acc))


def test_boot_means_checks_pairing(df, W):
    d = _drop(df, policy="L3", r=0.5, domain="airline", task="a1", seed=1)
    with pytest.raises(stats.PairingError):
        stats.boot_means(d, "accuracy", [("L2", 0.5), ("L3", 0.5)], W)


def test_gap_is_max_minus_min_per_replicate(df, W):
    bs = stats.boot_means(df, "accuracy", [(p, 0.3) for p in ("L1", "L2", "L3", "L4")], W)
    g = stats.gap(bs)
    stack = np.vstack([b.dist for b in bs])
    assert np.allclose(g.dist, stack.max(0) - stack.min(0)) and (g.dist >= 0).all()
    pts = [b.point for b in bs]
    assert g.point == pytest.approx(max(pts) - min(pts))


def test_range_test_p():
    W = stats.weights(TBD, n_boot=1000, seed=6)
    conds = [(p, 0.5) for p in ("L1", "L2", "L3", "L4")]
    sep = make_df(shift={"L2": 0.08, "L3": 0.16}, rng_seed=8, seeds=(1,), rs=(0.5,))
    assert stats.range_test_p(stats.boot_means(sep, "accuracy", conds, W)) < 0.01
    same = make_df(rng_seed=8, seeds=(1,), rs=(0.5,))
    base = same[same.policy == "L1"]
    same = pd.concat(
        [same[same.policy == "L0"]] + [base.assign(policy=p) for p in ("L1", "L2", "L3", "L4")]
    )
    assert stats.range_test_p(stats.boot_means(same, "accuracy", conds, W)) == 1.0


def test_range_test_p_is_calibrated_under_null():
    W = stats.weights(TBD, n_boot=500, seed=12)
    conds = [(p, 0.5) for p in ("L1", "L2", "L3", "L4")]
    rejections = 0
    for k in range(30):
        d = make_df(rng_seed=500 + k, seeds=(1,), rs=(0.5,))
        rejections += stats.range_test_p(stats.boot_means(d, "accuracy", conds, W)) < 0.05
    assert rejections <= 5


# --- Task 5: Holm -----------------------------------------------------------------------------

from statsmodels.stats.multitest import multipletests  # noqa: E402


@pytest.mark.parametrize(
    "p",
    [
        [0.01, 0.04, 0.03, 0.005, 0.2, 0.04, 0.5, 1.0, 0.0005],  # 9, family-A sized, with a tie
        [0.02],
        [0.3, 0.3, 0.3],
        [1.0, 1.0],
        [0.001, 0.012, 0.03, 0.04, 0.049],
    ],
)
def test_holm_matches_statsmodels(p):
    _, adj, *_ = multipletests(p, alpha=0.05, method="holm")
    assert np.allclose(stats.holm(p), adj)


def test_holm_random_vectors_and_alpha():
    rng = np.random.default_rng(0)
    for _ in range(20):  # multipletests is slow (~0.1 s per call)
        p = rng.uniform(0, 0.2, size=rng.integers(1, 12))
        for alpha in (0.05, 0.025):
            _, adj, *_ = multipletests(p, alpha=alpha, method="holm")
            assert np.allclose(stats.holm(p), adj)


@pytest.mark.parametrize("bad", [[], [0.1, np.nan], [0.1, 1.2], [-0.1]])
def test_holm_rejects_bad_input(bad):
    with pytest.raises(ValueError):
        stats.holm(bad)


# --- Task 6: Cohen's kappa --------------------------------------------------------------------


def test_kappa_known_matrices():
    assert stats.cohen_kappa([[20, 5], [10, 15]]) == pytest.approx(0.4)  # po .7, pe .5
    assert stats.cohen_kappa(np.diag([3, 4, 5])) == pytest.approx(1.0)
    m = [[25, 2, 3], [4, 30, 6], [1, 5, 24]]  # po .79, pe .337
    assert stats.cohen_kappa(m) == pytest.approx((0.79 - 0.337) / (1 - 0.337))
    from statsmodels.stats.inter_rater import cohens_kappa

    assert stats.cohen_kappa(m) == pytest.approx(cohens_kappa(np.array(m)).kappa)
    assert stats.cohen_kappa([[0, 10], [10, 0]]) == pytest.approx(-1.0)


def test_kappa_degenerate_and_bad_input():
    assert np.isnan(stats.cohen_kappa([[10, 0], [0, 0]]))  # pe = 1
    for bad in ([[1, 2, 3], [4, 5, 6]], [[1, -1], [0, 2]], [[0, 0], [0, 0]], [1, 2]):
        with pytest.raises(ValueError):
            stats.cohen_kappa(bad)


def test_confusion_matrix_from_labels():
    a = ["dia", "rec", "rec", "both", "dia"]
    b = ["dia", "rec", "dia", "both", "rec"]
    m = stats.confusion_matrix(a, b, labels=["dia", "rec", "both"])
    assert m.tolist() == [[1, 1, 0], [1, 1, 0], [0, 0, 1]]
    assert stats.confusion_matrix(a, b).shape == (3, 3)  # labels sorted
    assert stats.cohen_kappa(m) == pytest.approx((3 / 5 - 9 / 25) / (1 - 9 / 25))
    with pytest.raises(ValueError):
        stats.confusion_matrix(a, b[:-1])
    with pytest.raises(ValueError):
        stats.confusion_matrix(a, b, labels=["dia", "rec"])


def test_weights_subset_for_per_domain_reporting(df):
    W = stats.weights(TBD, n_boot=100, seed=2)
    Wa = W.subset(["airline"])
    assert Wa.matrix.shape == (100, 26) and all(d == "airline" for d, _ in Wa.tasks)
    assert np.array_equal(Wa.matrix, W.matrix[:, :26])
    da = df[df.domain == "airline"]
    b = stats.boot_mean(da, "accuracy", ("L2", 0.5), Wa)
    assert b.point == pytest.approx(da[(da.policy == "L2") & (da.r == 0.5)].accuracy.mean())
    with pytest.raises(stats.PairingError):
        stats.boot_mean(da, "accuracy", ("L2", 0.5), W)
    with pytest.raises(ValueError):
        W.subset(["nope"])


def _all_conds():
    return ["L0"] + [(p, r) for p in ("L1", "L2", "L3", "L4") for r in RS]


def test_global_task_set_comes_from_the_manifest():
    """Review B2: with the manifest's task set, a task no seed has run makes every seed
    incomplete; a block excluded in a seed (U14, A2) does not."""
    d = make_df(seeds=(1, 2))
    manifest = {(dom, str(t)) for dom, ts in TBD.items() for t in ts}
    conds = [("L2", 0.5), "L0"]
    assert stats.complete_seeds(d, conds, expected=manifest) == [1, 2]
    gone = _drop(d, domain="retail", task="7")  # not run in any seed
    assert stats.complete_seeds(gone, conds) == [1, 2]  # data-derived set misses it
    assert stats.complete_seeds(gone, conds, expected=manifest) == []
    blocks = {("retail", "7", 1), ("retail", "7", 2)}
    assert stats.complete_seeds(gone, conds, blocks, manifest) == [1, 2]
    assert stats.complete_seeds(gone, conds, {("retail", "7", 1)}, manifest) == [1]
    W = stats.weights(TBD, n_boot=10, seed=1, excluded=blocks, expected=manifest)
    assert W.expected == frozenset(manifest)
    assert W.subset(["airline"]).expected == {t for t in manifest if t[0] == "airline"}


def test_partial_seed_3_is_dropped_as_a_whole():
    """Amendment A2: a seed enters only if complete as a whole. A partly run seed 3 that has
    some conditions for every task (so the L0-vs-L2 contrast alone would accept it) is still
    dropped, while complete seeds 1 and 2 stay."""
    d = make_df(seeds=(1, 2, 3))
    d = d[~((d.seed == 3) & d.policy.isin(["L3", "L4"]))]  # seed 3 half done
    d = _drop(d, seed=3, domain="retail", task="9")
    manifest = {(dom, str(t)) for dom, ts in TBD.items() for t in ts}
    assert stats.complete_seeds(d, [("L2", 0.5), "L0"], expected=manifest) == [1, 2]
    d2 = _drop(make_df(seeds=(1, 2, 3)), seed=3, policy="L4")
    assert stats.complete_seeds(d2, [("L2", 0.5), "L0"], expected=manifest) == [1, 2, 3]
    keep, dropped = stats.whole_seeds(d2, _all_conds(), expected=manifest)
    assert keep == [1, 2] and dropped == {3: 3 * 129}  # 3 L4 conditions x 129 tasks
    keep, dropped = stats.whole_seeds(d2[d2.seed != 3], _all_conds(), expected=manifest)
    assert keep == [1, 2] and dropped == {}
