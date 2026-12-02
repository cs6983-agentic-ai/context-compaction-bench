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
DOMAIN = -0.5  # retail vs airline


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
                    rows.append(
                        {
                            "episode_id": f"{dom}-{t}-{s}-{p}-{r}",
                            "domain": dom,
                            "task": str(t),
                            "seed": s,
                            "policy": p,
                            "r": r,
                            C.n_gold: n_gold,
                            C.accuracy: k / n_gold,
                            C.n_missing: miss,
                            C.success: int(rng.random() < pr),
                            C.confused: int(rng.random() < 1 / (1 + np.exp(-(-1.0 - eff + u)))),
                        }
                    )
    return pd.DataFrame(rows)


def _marginal(beta, sigma):
    """Population-averaged log-odds a GEE estimates from a conditional (random-intercept) one."""
    return beta / np.sqrt(1 + 0.346 * sigma**2)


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
    assert "L0" not in set(conds["policy"])  # reference level
    assert t["outcome"].eq("accuracy").all()
    info = fit_acc.info
    assert info["family"] == "binomial" and info["link"] == "logit"
    assert info["cov_struct"] == "exchangeable" and info["cov_type"] == "robust"
    assert info["reference"] == "L0" and info["domain_reference"] == "airline"
    assert info["n_clusters"] == 48
    assert info["n_episodes"] == len(df)
    assert info["n_obs"] == int(df[C.n_gold].sum())  # one Bernoulli row per gold write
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
    bad[C.accuracy] = 0.3333  # not k / n_gold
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


# --- Task 3: contrasts -------------------------------------------------------------------------


def _term(p, r):
    return f"condition[{gee.cond_label(p, r)}]"


def test_accuracy_contrasts_ids_and_values(fit_acc):
    c = gee.gee_contrasts(fit_acc).set_index("id")
    assert list(c.index) == ["A1", "A2", "A3", "A4", "A5", "A6", "A8"]
    assert list(gee.gee_contrasts(fit_acc).columns) == gee.CONTRAST_COLUMNS
    b, V = fit_acc.params, fit_acc.cov
    for cid, r in (("A1", 0.3), ("A2", 0.5), ("A3", 0.7)):
        a3, a2 = _term("L3", r), _term("L2", r)
        row = c.loc[cid]
        assert row["contrast"] == "L3 vs L2" and row["r"] == f"{r:g}"
        assert row["log_or"] == pytest.approx(b[a3] - b[a2])
        assert row["se"] == pytest.approx(
            np.sqrt(V.loc[a3, a3] + V.loc[a2, a2] - 2 * V.loc[a3, a2])
        )
        assert row["odds_ratio"] == pytest.approx(np.exp(row["log_or"]))
        assert row["ci_lo"] < row["odds_ratio"] < row["ci_hi"]
    # planted L3 − L2 = +0.4 on the conditional scale at every r
    assert c.loc["A1", "log_or"] > 0 and c.loc["A1", "p"] < 0.05


def test_range_wald_detects_planted_spread(fit_acc):
    c = gee.gee_contrasts(fit_acc).set_index("id")
    for cid in ("A4", "A5", "A6"):
        assert c.loc[cid, "test"].startswith("Wald")
        assert c.loc[cid, "df"] == 3 and c.loc[cid, "p"] < 0.001
        assert np.isnan(c.loc[cid, "odds_ratio"])


def test_range_wald_null_not_rejected():
    flat = {p: -0.5 for p in BASE}
    f = gee.fit_gee(synthetic(base=flat, seed=11), "accuracy")
    c = gee.gee_contrasts(f).set_index("id")
    # R_SLOPE moves every policy alike, so the four policies are equal at each r
    assert (c.loc[["A4", "A5", "A6"], "p"] > 0.05).all()


def test_hybrid_vs_best_single_pooled(fit_acc):
    c = gee.gee_contrasts(fit_acc).set_index("id")
    b = fit_acc.params
    pooled = {p: np.mean([b[_term(p, r)] for r in RS]) for p in BASE}
    best = max(("L1", "L2", "L3"), key=pooled.get)
    assert best == "L3"
    row = c.loc["A8"]
    assert row["contrast"] == "L4 vs best single (L3)" and row["r"] == "pooled"
    assert row["log_or"] == pytest.approx(pooled["L4"] - pooled["L3"])
    assert "in-sample" in row["note"]


def test_rq3_contrasts(df):
    m = gee.gee_contrasts(gee.fit_gee(df, "missing")).set_index("id")
    assert list(m.index) == ["B1", "B2"]
    assert m.loc["B1", "contrast"] == "L1 vs L2" and m.loc["B1", "family"] == "RQ3"
    cf = gee.gee_contrasts(gee.fit_gee(df, "confused")).set_index("id")
    assert list(cf.index) == ["B3", "B4", "B5"]
    # planted: confusion falls as accuracy rises, so L3 (best) confuses less than L1
    assert cf.loc["B3", "log_or"] < 0
    assert gee.gee_contrasts(gee.fit_gee(df, "success")).empty


def test_contrast_with_absent_cell_is_not_run(df):
    sub = df[~((df["policy"] == "L2") & np.isclose(df["r"], 0.5))]
    c = gee.gee_contrasts(gee.fit_gee(sub, "accuracy")).set_index("id")
    assert c.loc["A2", "note"] == "not run" and np.isnan(c.loc["A2", "p"])
    assert c.loc["A5", "note"] == "not run"
    assert c.loc["A8", "note"] == "not run"  # pooled needs every r of each policy
    assert c.loc["A1", "note"] == "" and np.isfinite(c.loc["A1", "p"])


# --- Task 4: tables, run, CLI ------------------------------------------------------------------


def test_gee_tables_write_expected_files(df, fit_acc, tmp_path):
    fits = {"accuracy": fit_acc, "confused": gee.fit_gee(df, "confused")}
    gee.gee_tables(fits, tmp_path)
    names = {p.name for p in tmp_path.iterdir()}
    assert names == {
        f"{t}.{e}"
        for t in ("T10_gee", "T10_gee_models", "T11_gee_contrasts")
        for e in ("csv", "tex", "md")
    }
    t10 = pd.read_csv(tmp_path / "T10_gee.csv")
    assert list(t10.columns) == gee.TABLE_COLUMNS
    assert set(t10["outcome"]) == {"accuracy", "confused"}
    got = t10[t10["outcome"] == "accuracy"].reset_index(drop=True)
    np.testing.assert_allclose(got["odds_ratio"], fit_acc.table["odds_ratio"], rtol=1e-12)
    t11 = pd.read_csv(tmp_path / "T11_gee_contrasts.csv", keep_default_na=False)
    assert list(t11["id"]) == ["A1", "A2", "A3", "A4", "A5", "A6", "A8", "B3", "B4", "B5"]
    models = pd.read_csv(tmp_path / "T10_gee_models.csv", keep_default_na=False)
    assert list(models["outcome"]) == ["accuracy", "confused"]
    assert (models["n_clusters"] == 48).all() and (models["cov_struct"] == "exchangeable").all()
    md = (tmp_path / "T10_gee.md").read_text()
    assert "exchangeable" in md and "task" in md
    assert r"\label{tab:T11_gee_contrasts}" in (tmp_path / "T11_gee_contrasts.tex").read_text()


def test_tables_are_deterministic(df, tmp_path):
    for d in ("a", "b"):
        gee.run(df, tmp_path / d)
    for p in (tmp_path / "a").iterdir():
        assert p.read_bytes() == (tmp_path / "b" / p.name).read_bytes(), p.name


def test_run_skips_degenerate_and_missing_outcomes(df, tmp_path, capsys):
    bad = df.drop(columns=[C.n_missing]).copy()
    bad.loc[bad["policy"] == "L1", C.success] = 0
    fits = gee.run(bad, tmp_path)
    assert set(fits) == {"accuracy", "confused"}
    msg = capsys.readouterr().out
    assert "skip GEE missing" in msg and "skip GEE success" in msg
    models = pd.read_csv(tmp_path / "T10_gee_models.csv", keep_default_na=False).set_index(
        "outcome"
    )
    assert models.loc["success", "note"].startswith("not fitted")
    assert models.loc["missing", "note"].startswith("not fitted")


def test_cli_writes_gee_tables(df, tmp_path, capsys):
    from analysis.study import figures as fg
    from analysis.study.__main__ import main

    k = np.round(df[C.accuracy] * df[C.n_gold]).astype(int)
    ep = pd.DataFrame(
        {
            "episode_id": df["episode_id"],
            "domain": df["domain"],
            "task": df["task"],
            "seed": df["seed"],
            "policy": df["policy"],
            "r": df["r"],
            "n_gold_writes": df[C.n_gold],
            "n_correct": k,
            "n_missing": 0,
            "n_wrong_argument": df[C.n_gold] - k,
            "success": df[C.success],
            "agent_tokens": 1000,
            "confused": df[C.confused],
        }
    )
    (tmp_path / "run" / "eval").mkdir(parents=True)
    ep.to_csv(tmp_path / "run" / "eval" / "episodes.csv", index=False)
    assert main(["--run", str(tmp_path / "run"), "--n-boot", "50"]) == 0
    tabs = tmp_path / "run" / "analysis" / "tables"
    t10 = pd.read_csv(tabs / "T10_gee.csv")
    prepared = fg.prepare(ep)
    expect = {
        o
        for o in gee.OUTCOME_NAMES
        if o != "missing" and all(c in prepared for c in gee.outcome_columns(o))
    }
    assert {"success", "confused"} <= expect
    assert set(t10["outcome"]) == expect
    assert (tabs / "T11_gee_contrasts.md").exists()


def test_model_table_shows_counts_as_integers(df, fit_acc, tmp_path):
    gee.gee_tables({"accuracy": fit_acc}, tmp_path)
    md = (tmp_path / "T10_gee_models.md").read_text()
    assert f"| {len(df)} |" in md and "e+" not in md


# --- PREREG §8.6 models (fp4-35k.29): write tool; provenance (A9 analogue) ---------------------

TOOLS = {"airline": ("book", "cancel"), "retail": ("exchange", "modify", "return")}
TOOL_EFF = {"book": -1.0, "cancel": 0.5, "exchange": 0.0, "modify": -0.5, "return": 0.4}
# planted leaf-error log-odds vs L0 per policy (record-only stratum) and the dialogue shift
LEAF_BASE = {"L1": 1.0, "L2": 1.0, "L3": 0.4, "L4": 0.7}
LEAF_DIA = {"L0": -0.3, "L1": -0.3, "L2": -1.1, "L3": 0.5, "L4": -0.3}
TOK_SLOPE = 0.2  # per 1k tokens since visible


def synthetic_leaves(n_air=12, n_ret=36, sigma=0.4, seed=0):
    """(episodes, leaves) where accuracy and n_gold_writes come from the leaves.

    Each task has 1–3 gold writes (a tool each) with 2–4 high-information leaves (a provenance
    label and tokens-since-visible each, fixed across conditions) plus one low-information and
    one derived leaf, which the provenance model must drop. A write is correct when none of its
    leaves is wrong; else wrong-argument. Leaf error follows a planted logit model with a
    condition × provenance interaction (L2 worse on record-only, L3 worse on dialogue: I > 0).
    """
    rng = np.random.default_rng(seed)
    conds = [("L0", np.nan)] + [(p, r) for p in LEAF_BASE for r in RS]
    eps, lvs = [], []
    for dom, n_t in (("airline", n_air), ("retail", n_ret)):
        for t in range(n_t):
            u = rng.normal(0, sigma)
            writes = []
            for _ in range(int(rng.integers(1, 4))):
                tool = TOOLS[dom][int(rng.integers(len(TOOLS[dom])))]
                leaves = [
                    (
                        "dialogue" if rng.random() < 0.5 else "record-only",
                        float(rng.exponential(1500)),
                        False,
                    )
                    for _ in range(rng.integers(2, 5))
                ]
                leaves += [("dialogue", 10.0, True), ("derived", np.nan, False)]
                writes.append((tool, leaves))
            for s in (1, 2):
                for p, r in conds:
                    eid = f"{dom}-{t}-{s}-{p}-{r}"
                    n_correct = 0
                    for g, (tool, leaves) in enumerate(writes):
                        rows = []
                        for j, (prov, tok, low) in enumerate(leaves):
                            eff = 0.0 if p == "L0" else LEAF_BASE[p] - 0.8 * (r - 0.5)
                            dia = LEAF_DIA[p] if prov == "dialogue" else 0.0
                            tk = 0.0 if np.isnan(tok) else tok / 1000
                            eta = -1.0 + eff + dia + TOOL_EFF[tool] + TOK_SLOPE * tk + u
                            wrong = rng.random() < 1 / (1 + np.exp(-eta))
                            rows.append(
                                {
                                    "episode_id": eid,
                                    "domain": dom,
                                    "task": str(t),
                                    "seed": s,
                                    "policy": p,
                                    "r": r,
                                    "gold_index": g,
                                    "tool": tool,
                                    "leaf_index": j,
                                    "right_primary": not wrong,
                                    "low_info": low,
                                    "provenance_l0": prov,
                                    "tokens_since_visible_l0": tok,
                                }
                            )
                        ok = all(
                            x["right_primary"]
                            for x in rows
                            if not x["low_info"] and x["provenance_l0"] != "derived"
                        )
                        n_correct += ok
                        for x in rows:
                            x["write_label"] = "correct" if ok else "wrong-argument"
                        lvs += rows
                    eps.append(
                        {
                            "episode_id": eid,
                            "domain": dom,
                            "task": str(t),
                            "seed": s,
                            "policy": p,
                            "r": r,
                            C.n_gold: len(writes),
                            C.accuracy: n_correct / len(writes),
                            C.n_missing: 0,
                            C.success: int(n_correct == len(writes)),
                            C.confused: 0,
                        }
                    )
    return pd.DataFrame(eps), pd.DataFrame(lvs)


@pytest.fixture(scope="module")
def sl():
    return synthetic_leaves()


@pytest.fixture(scope="module")
def fit_tool(sl):
    return gee.fit_write_tool(*sl)


@pytest.fixture(scope="module")
def fit_prov(sl):
    return gee.fit_provenance(*sl)


def test_write_rows_one_per_gold_write_and_checked_against_episodes(sl):
    df, lv = sl
    w = gee.write_rows(df, lv)
    assert len(w) == int(df[C.n_gold].sum())
    assert w.groupby("episode_id")["correct"].sum().reindex(
        df["episode_id"]
    ).to_numpy() == pytest.approx(df[C.accuracy] * df[C.n_gold])
    bad = lv.copy()
    first = bad["episode_id"].iloc[0]
    bad.loc[bad["episode_id"] == first, "write_label"] = "correct"
    bad.loc[bad["episode_id"] == first, "right_primary"] = True
    d2 = df.copy()
    d2.loc[d2["episode_id"] == first, C.accuracy] = 0.0
    with pytest.raises(ValueError, match="n_correct|correct"):
        gee.write_rows(d2, bad)
    with pytest.raises(ValueError, match="gold writes"):
        gee.write_rows(df, lv[~((lv["episode_id"] == first) & (lv["gold_index"] == 0))])


def test_write_rows_ignore_leaves_of_episodes_not_analysed(sl):
    df, lv = sl
    keep = df[df["seed"] == 1]
    assert len(gee.write_rows(keep, lv)) == int(keep[C.n_gold].sum())


def test_write_tool_model_has_tool_terms_and_no_domain(fit_tool, sl):
    df, _ = sl
    t = fit_tool.table.set_index("term")
    assert fit_tool.outcome == "accuracy_tool"
    tools = t[t["kind"] == "tool"]
    # tools nest domain: one reference tool, no separate domain term
    assert len(tools) == sum(len(v) for v in TOOLS.values()) - 1
    assert not (fit_tool.table["kind"] == "domain").any()
    assert fit_tool.info["tool_reference"] == "airline:book"
    assert fit_tool.info["n_obs"] == int(df[C.n_gold].sum())
    assert fit_tool.info["n_clusters"] == 48 and fit_tool.info["converged"] is True
    # leaf error raises the odds of a wrong write; book (-1.0) is the easiest tool, so every
    # other tool has lower odds of a correct write
    assert (tools["coef"] < 0).all()
    assert len(t[t["kind"] == "condition"]) == 12


def test_write_tool_model_runs_accuracy_contrasts(fit_tool):
    c = gee.gee_contrasts(fit_tool).set_index("id")
    assert list(c.index) == ["A1", "A2", "A3", "A4", "A5", "A6", "A8"]
    assert (c["outcome"] == "accuracy_tool").all()


def test_leaf_rows_keep_high_information_two_strata(sl):
    df, lv = sl
    rows = gee.leaf_rows(df, lv)
    want = lv[~lv["low_info"] & lv["provenance_l0"].isin(["dialogue", "record-only"])]
    assert len(rows) == len(want)
    assert set(rows["provenance"]) == {"dialogue", "record-only"}
    assert rows["wrong"].sum() == int((~want["right_primary"]).sum())


def test_provenance_model_terms_and_interaction_recovered(fit_prov):
    t = fit_prov.table.set_index("term")
    assert fit_prov.outcome == "leaf_error"
    assert "provenance[dialogue]" in t.index
    inter = t[t["kind"] == "condition:provenance"]
    assert len(inter) == 12
    assert "tokens_since_visible_k" in t.index
    assert t.loc["tokens_since_visible_k", "coef"] == pytest.approx(TOK_SLOPE, abs=0.12)
    assert fit_prov.info["covariates"] == ["write tool", "tokens since visible (L0, 1k)"]
    # L2 (−1.1 − −0.3 = −0.8 vs L0) and L3 (+0.8) dialogue shifts, at every r
    for r in RS:
        assert t.loc[f"condition[{gee.cond_label('L2', r)}]:provenance[dialogue]", "coef"] < 0
        assert t.loc[f"condition[{gee.cond_label('L3', r)}]:provenance[dialogue]", "coef"] > 0


def test_provenance_contrasts_a9_analogue(fit_prov):
    c = gee.gee_contrasts(fit_prov).set_index("id")
    assert list(c.index) == ["e_rec", "e_dia", "A9"]
    b, _V = fit_prov.params, fit_prov.cov

    def inter(p, r):
        return f"condition[{gee.cond_label(p, r)}]:provenance[dialogue]"

    want_i = -0.5 * np.mean([b[inter("L2", r)] - b[inter("L3", r)] for r in RS])
    assert c.loc["A9", "log_or"] == pytest.approx(want_i)
    assert c.loc["A9", "log_or"] == pytest.approx(
        (c.loc["e_rec", "log_or"] + c.loc["e_dia", "log_or"]) / 2
    )
    # planted: e_rec = 1.0 − 0.4 = +0.6, e_dia = (0.4 + 0.5) − (1.0 − 1.1) = +1.0, so I > 0
    assert c.loc["e_rec", "log_or"] > 0 and c.loc["e_dia", "log_or"] > 0
    assert c.loc["A9", "p"] < 0.05 and c.loc["A9", "r"] == "pooled"


def test_never_visible_indicator_only_when_needed(sl):
    df, lv = sl
    f = gee.fit_provenance(df, lv)
    hi = lv[~lv["low_info"] & lv["provenance_l0"].isin(["dialogue", "record-only"])]
    assert hi["tokens_since_visible_l0"].notna().all()
    assert "never_visible_l0" not in set(f.table["term"])
    lv2 = lv.copy()
    m = (lv2["provenance_l0"] == "record-only") & (lv2["task"] == "1")
    lv2.loc[m, "tokens_since_visible_l0"] = np.nan
    f2 = gee.fit_provenance(df, lv2)
    assert "never_visible_l0" in set(f2.table["term"])
    assert f2.info["n_never_visible"] == int(m.sum())


def test_section86_tables_and_run_keep_existing_tables(sl, tmp_path):
    df, lv = sl
    gee.run(df, tmp_path / "a")
    fits = gee.run(df, tmp_path / "b", leaves=lv)
    assert {"accuracy_tool", "leaf_error"} <= set(fits)
    for name in ("T10_gee", "T10_gee_models", "T11_gee_contrasts"):
        for e in ("csv", "tex", "md"):
            assert (tmp_path / "a" / f"{name}.{e}").read_bytes() == (
                tmp_path / "b" / f"{name}.{e}"
            ).read_bytes(), name
    t = pd.read_csv(tmp_path / "b" / "T10c_gee.csv")
    assert set(t["outcome"]) == {"accuracy_tool", "leaf_error"}
    m = pd.read_csv(tmp_path / "b" / "T10c_gee_models.csv", keep_default_na=False)
    assert list(m["outcome"]) == ["accuracy_tool", "leaf_error"]
    assert "write tool" in m.loc[0, "formula"] and "provenance" in m.loc[1, "formula"]
    c = pd.read_csv(tmp_path / "b" / "T11c_gee_contrasts.csv", keep_default_na=False)
    assert list(c["id"]) == ["A1", "A2", "A3", "A4", "A5", "A6", "A8", "e_rec", "e_dia", "A9"]
    assert "8.6" in (tmp_path / "b" / "T10c_gee.md").read_text()


def test_run_without_leaves_records_why_section86_models_are_not_fitted(df, tmp_path, capsys):
    gee.run(df, tmp_path)
    m = pd.read_csv(tmp_path / "T10c_gee_models.csv", keep_default_na=False).set_index("outcome")
    assert m.loc["accuracy_tool", "note"].startswith("not fitted: no leaves")
    assert m.loc["leaf_error", "note"].startswith("not fitted: no leaves")
    assert "skip GEE accuracy_tool" in capsys.readouterr().out


def test_section86_deterministic_and_row_order_free(sl):
    df, lv = sl
    a = gee.fit_provenance(df, lv).table
    b = gee.fit_provenance(
        df.sample(frac=1, random_state=3), lv.sample(frac=1, random_state=4)
    ).table
    pd.testing.assert_frame_equal(a, b)


def test_section86_falls_back_to_independence_when_exchangeable_diverges(sl, monkeypatch, tmp_path):
    """On the real leaves, statsmodels' exchangeable GEE diverges (D64); the fit then uses the
    independence working correlation and says so, rather than reporting NaN estimates."""
    real = gee._estimate

    def diverging(y, X, groups, outcome, cov_struct, alpha, maxiter):
        table, params, cov, facts = real(y, X, groups, outcome, cov_struct, alpha, maxiter)
        if cov_struct == "exchangeable":
            facts = dict(facts, converged=False, warnings=["overflow encountered in exp"])
            params = params * np.nan
        return table, params, cov, facts

    monkeypatch.setattr(gee, "_estimate", diverging)
    f = gee.fit_provenance(*sl)
    assert f.info["cov_struct"] == "independence"
    assert f.info["cov_struct_requested"] == "exchangeable"
    assert f.info["converged"] is True and np.isfinite(f.params).all()
    assert "exchangeable working correlation did not converge (overflow" in f.info["note"]
    m = gee.section86_tables({"leaf_error": f}, tmp_path)
    assert m["T10c_gee_models"].loc[0, "note"].startswith("exchangeable working correlation")


def test_section86_no_converging_fit_is_degenerate(sl, monkeypatch):
    real = gee._estimate

    def never(*a):
        table, params, cov, facts = real(*a)
        return table, params, cov, dict(facts, converged=False)

    monkeypatch.setattr(gee, "_estimate", never)
    with pytest.raises(gee.GEEDegenerateError, match="neither"):
        gee.fit_write_tool(*sl)
