"""Tests for analysis/study/gee.py: GEE robustness models (spec §6.11 SHOULD, plan P6e)."""

import numpy as np
import pandas as pd
import pytest

from analysis.study import gee
from analysis.study.hypotheses import Columns

C = Columns()
RS = (0.3, 0.5, 0.7)
# Planted conditional log-odds vs L0 (accuracy); higher r keeps more history, so it helps.
BASE = {"L1": -1.2, "L2": -0.6, "L3": -0.2, "L4": -0.4}
R_SLOPE = 1.0
DOMAIN = -0.5   # retail vs airline


def _effect(policy, r):
    return 0.0 if policy == "L0" else BASE[policy] + R_SLOPE * (r - 0.5)


def synthetic(n_air=12, n_ret=36, sigma=0.5, seed=0, intercept=1.0, base=None):
    """Per-episode table with a planted logit effect per condition and a task random intercept.

    Columns are the hypotheses.Columns names the GEE reads (accuracy, n_gold, n_missing,
    success, confused) plus the stats.py keys (domain, task, seed, policy, r, episode_id).
    """
    base = BASE if base is None else base
    rng = np.random.default_rng(seed)
    conds = [("L0", np.nan)] + [(p, r) for p in base for r in RS]
    rows = []
    for dom, n_t, d_eff in (("airline", n_air, 0.0), ("retail", n_ret, DOMAIN)):
        for t in range(n_t):
            u = rng.normal(0, sigma)
            n_gold = int(rng.integers(1, 5))
            for s in (1, 2):
                for p, r in conds:
                    eff = 0.0 if p == "L0" else base[p] + R_SLOPE * (r - 0.5)
                    eta = intercept + eff + d_eff + u
                    pr = 1 / (1 + np.exp(-eta))
                    k = int(rng.binomial(n_gold, pr))
                    miss = int(rng.binomial(n_gold - k, 0.5))
                    rows.append({
                        "episode_id": f"{dom}-{t}-{s}-{p}-{r}", "domain": dom, "task": str(t),
                        "seed": s, "policy": p, "r": r, C.n_gold: n_gold,
                        C.accuracy: k / n_gold, C.n_missing: miss,
                        C.success: int(rng.random() < pr),
                        C.confused: int(rng.random() < 1 / (1 + np.exp(-(-1.0 - eff + u)))),
                    })
    return pd.DataFrame(rows)


def _marginal(beta, sigma):
    """Population-averaged log-odds a GEE estimates from a conditional (random-intercept) one."""
    return beta / np.sqrt(1 + 0.346 * sigma ** 2)


# --- Task 2: fit_gee ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def df():
    return synthetic()


@pytest.fixture(scope="module")
def fit_acc(df):
    return gee.fit_gee(df, "accuracy")


def test_planted_condition_effects_recovered(fit_acc):
    t = fit_acc.table.set_index("term")
    for p in BASE:
        for r in RS:
            label = gee.cond_label(p, r)
            row = t.loc[f"condition[{label}]"]
            want = _marginal(_effect(p, r), 0.5)
            assert np.log(row["odds_ratio"]) == pytest.approx(row["coef"])
            if abs(want) > 0.1:
                assert np.sign(row["coef"]) == np.sign(want), label
            assert row["coef"] == pytest.approx(want, abs=0.3), label
            assert row["ci_lo"] < row["odds_ratio"] < row["ci_hi"]
    dom = t.loc["domain[retail]"]
    assert dom["coef"] == pytest.approx(_marginal(DOMAIN, 0.5), abs=0.35)


def test_strong_effects_are_significant_and_ci_excludes_one(fit_acc):
    row = fit_acc.table.set_index("term").loc[f"condition[{gee.cond_label('L1', 0.3)}]"]
    assert row["p"] < 0.001 and row["ci_hi"] < 1


def test_table_shape_and_info(fit_acc, df):
    t = fit_acc.table
    assert list(t.columns) == gee.TABLE_COLUMNS
    conds = t[t["kind"] == "condition"]
    assert len(conds) == 12 and set(conds["policy"]) == set(BASE)
    assert "L0" not in set(conds["policy"])          # reference level
    assert t["outcome"].eq("accuracy").all()
    info = fit_acc.info
    assert info["family"] == "binomial" and info["link"] == "logit"
    assert info["cov_struct"] == "exchangeable" and info["cov_type"] == "robust"
    assert info["reference"] == "L0" and info["domain_reference"] == "airline"
    assert info["n_clusters"] == 48
    assert info["n_episodes"] == len(df)
    assert info["n_obs"] == int(df[C.n_gold].sum())     # one Bernoulli row per gold write
    assert info["converged"] is True
    assert -1 < info["dep_param"] < 1


def test_binary_outcome(df):
    f = gee.fit_gee(df, "success")
    t = f.table.set_index("term")
    assert f.info["n_obs"] == len(df)
    assert t.loc[f"condition[{gee.cond_label('L1', 0.3)}]", "coef"] < -0.5


def test_clustering_changes_standard_errors():
    """Strong task heterogeneity: the robust SE of a between-task effect (domain) is far above
    the naive GLM SE, which treats every gold write as independent."""
    f = gee.fit_gee(synthetic(sigma=1.5, seed=3), "accuracy")
    t = f.table.set_index("term")
    dom = t.loc["domain[retail]"]
    assert dom["se"] / dom["se_naive"] > 1.5
    ratio = (t["se"] / t["se_naive"]).to_numpy()
    assert not np.allclose(ratio, 1, atol=0.05)


def test_deterministic_and_row_order_free(df):
    a = gee.fit_gee(df, "accuracy").table
    b = gee.fit_gee(df.sample(frac=1, random_state=7), "accuracy").table
    pd.testing.assert_frame_equal(a, b)


def test_independence_working_correlation_matches_glm_point_estimates(df):
    f = gee.fit_gee(df, "accuracy", cov_struct="independence")
    assert f.info["cov_struct"] == "independence"
    import statsmodels.api as sm
    d = gee.design(df, gee.outcome_spec("accuracy"))
    glm = sm.GLM(d.y, d.X, family=sm.families.Binomial()).fit()
    # same estimating equations as the GLM; only the SEs differ
    np.testing.assert_allclose(f.table["coef"], glm.params, rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(f.table["se_naive"], glm.bse, rtol=1e-9)
    assert not np.allclose(f.table["se"], f.table["se_naive"], rtol=0.05)


def test_all_correct_cell_is_a_clear_error(df):
    bad = df.copy()
    m = (bad["policy"] == "L3") & np.isclose(bad["r"], 0.7)
    bad.loc[m, C.accuracy] = 1.0
    with pytest.raises(gee.GEEDegenerateError, match=r"L3@0\.7.*all"):
        gee.fit_gee(bad, "accuracy")


def test_no_event_cell_is_a_clear_error(df):
    bad = df.copy()
    bad.loc[bad["policy"] == "L1", C.success] = 0
    with pytest.raises(gee.GEEDegenerateError, match=r"L1@0\.3.*no"):
        gee.fit_gee(bad, "success")


def test_constant_outcome_and_single_cluster_errors(df):
    bad = df.copy()
    bad[C.success] = 1
    with pytest.raises(gee.GEEDegenerateError, match="constant"):
        gee.fit_gee(bad, "success")
    one = df[(df["domain"] == "retail") & (df["task"] == "0")]
    with pytest.raises(gee.GEEDegenerateError, match="cluster"):
        gee.fit_gee(one, "success")


def test_input_errors(df):
    with pytest.raises(ValueError, match="unknown outcome"):
        gee.fit_gee(df, "nope")
    with pytest.raises(KeyError, match=C.n_missing):
        gee.fit_gee(df.drop(columns=[C.n_missing]), "missing")
    bad = df.copy()
    bad[C.accuracy] = 0.3333                      # not k / n_gold
    with pytest.raises(ValueError, match="whole number"):
        gee.fit_gee(bad, "accuracy")
    with pytest.raises(ValueError, match="reference"):
        gee.fit_gee(df[df["policy"] != "L0"], "accuracy")


def test_single_domain_drops_domain_term(df):
    f = gee.fit_gee(df[df["domain"] == "retail"], "accuracy")
    assert not (f.table["kind"] == "domain").any()
    assert f.info["domain_reference"] is None


def test_extra_covariate(df):
    d = df.copy()
    d["z"] = np.arange(len(d)) % 3
    f = gee.fit_gee(d, "accuracy", covariates=["z"])
    assert "z" in set(f.table["term"])
    assert f.info["covariates"] == ["z"]
