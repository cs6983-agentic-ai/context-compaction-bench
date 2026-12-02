"""analysis/study/domains.py and descriptives.py (fp4-35k.6): T19 (T1, cost ratios and Π per
domain and per r), T20 (PREREG §5.4 descriptives per condition and domain), F8 (the accuracy drop
by domain) and their numbers.tex macros, on synthetic data."""

import json

import numpy as np
import pandas as pd
import pytest

from analysis.study import descriptives as ds
from analysis.study import domains as dm
from analysis.study import figures as fg
from analysis.study import hypotheses as hy
from analysis.study import numbers as nb
from analysis.study import secondary as sec
from analysis.study import stats
from tests.test_numbers import NA, parse
from tests.test_secondary import make_sec_run

C = stats.Cond
RS = (0.3, 0.5, 0.7)


def make_dom_run(seed: int = 0):
    """make_sec_run plus the §5.4 columns of episodes.csv (docs/evaluation-csv.md) and a
    non-trivial n_pressure. auth_compliant is empty when the agent never wrote, as in the CSV."""
    eps, lv = make_sec_run(seed)
    rng = np.random.default_rng(100 + seed)
    eps = eps.copy()
    n = len(eps)
    comp = (eps["policy"] != "L0").to_numpy()
    summ = eps["policy"].isin(["L3", "L4"]).to_numpy()
    eps["n_pressure"] = np.where(comp, rng.integers(0, eps["n_gold_writes"] + 1), 0)
    eps["n_extra_writes"] = rng.integers(0, 3, n)
    eps["extra_write"] = (eps["n_extra_writes"] > 0).astype(int)
    auth = rng.random(n)
    eps["auth_compliant"] = np.where(auth < 0.2, None, np.where(auth < 0.8, "True", "False"))
    eps["n_relookups"] = rng.integers(0, 2, n) + comp * rng.integers(0, 4, n)
    eps["n_relookups_prev_hidden"] = np.minimum(eps["n_relookups"], comp * rng.integers(0, 3, n))
    eps["n_reasks"] = rng.integers(0, 3, n)
    eps["rounds"] = comp * rng.integers(1, 4, n)
    eps["noop_rounds"] = comp * rng.integers(0, 2, n)
    eps["stub_calls"] = comp * rng.integers(0, 3, n)
    eps["summarizer_calls"] = summ * eps["rounds"]
    eps["summarizer_completion_tokens"] = eps["summarizer_calls"] * rng.integers(100, 400, n)
    return eps, lv


@pytest.fixture(scope="module")
def data():
    eps, lv = make_dom_run()
    df = fg.prepare(eps, lv)
    W = stats.weights(stats.tasks_by_domain(df), n_boot=400, seed=5)
    return df, W


@pytest.fixture(scope="module")
def result(data, tmp_path_factory):
    df, W = data
    root = tmp_path_factory.mktemp("dom")
    return dm.run(df, W, root / "figs", root / "tabs", label="Primary (A2 applied)")


def _t19(result):
    return result["t19"].set_index(["scope", "id", "r"])


# --- T19: T1 rows per domain and per r ---------------------------------------------------------


def test_t19_all_tasks_pooled_rows_are_t1(data, result):
    """The all-tasks rows of T1's own r labels are T1 itself (same code path, same W), with
    unadjusted p only: per-domain and per-r results are descriptive (PREREG §4.4, §5.4)."""
    df, W = data
    t1 = fg.contrast_table(df, W).set_index(["id", "r"])
    t = _t19(result)
    assert "p_holm" not in result["t19"].columns
    for (cid, r), row in t1.iterrows():
        got = t.loc[("all", cid, r)]
        for k in ("point", "ci_lo", "ci_hi", "p", "p_tost"):
            assert got[k] == pytest.approx(row[k], abs=0, nan_ok=True), (cid, r, k)
        assert got["seeds"] == row["seeds"]


@pytest.mark.parametrize("dom", ["airline", "retail"])
def test_t19_domain_rows_use_that_domains_bootstrap(data, result, dom):
    df, W = data
    Wd = W.subset([dom])
    d = df[df["domain"] == dom]
    t1 = fg.contrast_table(d, Wd).set_index(["id", "r"])
    t = _t19(result)
    for (cid, r), row in t1.iterrows():
        assert t.loc[(dom, cid, r), "point"] == pytest.approx(row["point"], abs=0, nan_ok=True)
        assert t.loc[(dom, cid, r), "ci_hi"] == pytest.approx(row["ci_hi"], abs=0, nan_ok=True)
    # cost ratios and the precondition are hypotheses.evaluate's, on the domain's data
    ev = hy.evaluate(d, Wd)
    for cid, r in (
        ("rho", "0.5"),
        ("rho4", "pooled"),
        ("kappa", "pooled"),
        ("pi1", "0.3"),
        ("pi2", "pooled"),
    ):
        e = ev.contrasts[cid]
        got = t.loc[(dom, cid, r)]
        np.testing.assert_array_equal(
            [got["point"], got["ci_lo"], got["ci_hi"]], [e.point, e.lo, e.hi], err_msg=cid
        )


def test_t19_all_tasks_ratios_equal_hypotheses_json(data, result):
    df, W = data
    ev = hy.evaluate(df, W)
    t = _t19(result)
    for cid, r in (
        ("rho", "0.5"),
        ("rho4", "pooled"),
        ("kappa", "pooled"),
        ("pi1", "0.3"),
        ("pi2", "pooled"),
    ):
        e = ev.contrasts[cid]
        np.testing.assert_array_equal(
            [t.loc[("all", cid, r), "point"], t.loc[("all", cid, r), "ci_lo"]],
            [e.point, e.lo],
            err_msg=cid,
        )


@pytest.mark.parametrize("r", RS)
def test_t19_per_r_rows_are_the_pooled_contrasts_at_one_r(data, result, r):
    df, W = data
    t = _t19(result)
    lab = f"{r:g}"
    b1 = stats.contrast(df, "n_missing", C("L1", r), C("L2", r), W, den="n_gold_writes")
    assert t.loc[("all", "B1", lab), "point"] == pytest.approx(b1.point, abs=1e-15)
    assert t.loc[("all", "B1", lab), "p"] == b1.p_two_sided()
    b5 = stats.contrast(
        df[df.domain == "retail"], "confused", C("L3", r), C("L4", r), W.subset(["retail"])
    )
    assert t.loc[("retail", "B5", lab), "ci_lo"] == pytest.approx(b5.ci()[0], abs=1e-15)
    for cid in (
        "A8",
        "A9",
        "E2",
        "B1",
        "B2",
        "B3",
        "B4",
        "B5",
        "rho",
        "rho4",
        "kappa",
        "pi2",
        "D1",
        "D2",
        "D3",
        "D4",
        "D7",
    ):
        assert (("airline", cid, lab) in t.index) and (("all", cid, lab) in t.index), cid
    # Π2 at r: Σ under pressure ÷ Σ gold writes over L1–L4 episodes at r
    sub = df[np.isclose(df["r"], r)]
    pi2 = t.loc[("all", "pi2", lab), "point"]
    assert pi2 == pytest.approx(sub["n_pressure"].sum() / sub["n_gold_writes"].sum(), rel=1e-12)
    # ρ at r = TPS(L2) / TPS(L3) at r
    tps = {
        p: sub.loc[sub.policy == p, "agent_tokens"].sum()
        / sub.loc[sub.policy == p, "success"].sum()
        for p in ("L2", "L3")
    }
    assert t.loc[("all", "rho", lab), "point"] == pytest.approx(tps["L2"] / tps["L3"], rel=1e-12)


def test_t19_keys_are_unique_and_scopes_complete(result):
    t = result["t19"]
    assert not t.duplicated(["scope", "id", "r"]).any()
    assert set(t["scope"]) == {"all", "airline", "retail"}
    assert set(t.loc[t["scope"] == "airline", "r"]) >= {"pooled", "0.3", "0.5", "0.7"}


def test_vs_l0_rows(data, result):
    """D1 = Acc(L0) − mean accuracy over L1–L4 and r; D2/D3 = pooled L1–L4 share − L0 share;
    D4–D7 = TPS(Lk) − TPS(L0) (exploratory)."""
    df, W = data
    t = _t19(result)
    for dom in ("airline", "retail"):
        d = df[df.domain == dom]
        drop = (
            d.loc[d.policy == "L0", "accuracy"].mean() - d.loc[d.policy != "L0", "accuracy"].mean()
        )
        assert t.loc[(dom, "D1", "pooled"), "point"] == pytest.approx(drop, abs=1e-12)
        comp, full = d[d.policy != "L0"], d[d.policy == "L0"]
        miss = (
            comp.n_missing.sum() / comp.n_gold_writes.sum()
            - full.n_missing.sum() / full.n_gold_writes.sum()
        )
        assert t.loc[(dom, "D2", "pooled"), "point"] == pytest.approx(miss, abs=1e-12)
    d = df[np.isclose(df["r"], 0.3) | (df.policy == "L0")]
    drop = d.loc[d.policy == "L0", "accuracy"].mean() - d.loc[d.policy != "L0", "accuracy"].mean()
    assert t.loc[("all", "D1", "0.3"), "point"] == pytest.approx(drop, abs=1e-12)
    tps4 = stats.contrast(df, "agent_tokens", C("L4", RS), C("L0"), W, den="success")
    assert t.loc[("all", "D7", "pooled"), "point"] == pytest.approx(tps4.point, rel=1e-12)
    assert t.loc[("all", "D7", "pooled"), "unit"] == "tokens"
    assert t.loc[("all", "D1", "pooled"), "unit"] == "pp"


def test_seeds_follow_each_contrasts_complete_cells(data, tmp_path):
    df, W = data
    gone = (df["seed"] == 2) & (df["policy"] == "L4")
    t = dm.contrast_rows(df[~gone], W).set_index(["scope", "id", "r"])
    assert t.loc[("retail", "A2", "0.5"), "seeds"] == "1,2"
    assert t.loc[("retail", "A8", "0.3"), "seeds"] == "1"
    assert t.loc[("all", "D1", "pooled"), "seeds"] == "1"
    assert t.loc[("all", "B1", "0.7"), "seeds"] == "1,2"


def test_without_n_pressure_pi2_is_noted(data):
    df, W = data
    t = dm.contrast_rows(df.drop(columns="n_pressure"), W).set_index(["scope", "id", "r"])
    assert pd.isna(t.loc[("all", "pi2", "pooled"), "point"])
    assert "n_pressure" in t.loc[("all", "pi2", "pooled"), "note"]
    assert np.isfinite(t.loc[("all", "rho4", "pooled"), "point"])


def test_t19_files(result):
    tabs = result["paths"]["tables"]
    for e in ("csv", "tex", "md"):
        assert (tabs / f"T19_domain_r.{e}").exists()
        assert (tabs / f"T20_descriptives.{e}").exists()
    md = (tabs / "T19_domain_r.md").read_text()
    assert "Primary (A2 applied)" in md and "no Holm" in md


# --- per-seed drops and F8 ---------------------------------------------------------------------


def test_drop_by_seed(data, result):
    df, _ = data
    s = result["drops"].set_index(["scope", "seed"])
    for dom in ("airline", "retail"):
        for seed in (1, 2):
            d = df[(df.domain == dom) & (df.seed == seed)]
            want = (
                d.loc[d.policy == "L0", "accuracy"].mean()
                - d.loc[d.policy != "L0", "accuracy"].mean()
            )
            assert s.loc[(dom, str(seed)), "point"] == pytest.approx(want, abs=1e-12)
        assert s.loc[(dom, "1,2"), "point"] == pytest.approx(
            _t19(result).loc[(dom, "D1", "pooled"), "point"], abs=0
        )


def test_f8_written_and_deterministic(data, result, tmp_path):
    df, W = data
    figs = result["paths"]["figures"]
    for e in ("png", "pdf", "csv"):
        assert (figs / f"F8_accuracy_drop_by_domain.{e}").exists()
    est = pd.read_csv(figs / "F8_accuracy_drop_by_domain.csv")
    assert set(est["scope"]) == {"all", "airline", "retail"}
    assert set(est["row"]) == {"L1", "L2", "L3", "L4", "mean"}
    row = est[(est.scope == "airline") & (est.row == "mean")].iloc[0]
    assert row["point"] == pytest.approx(-_t19(result).loc[("airline", "D1", "pooled"), "point"])
    assert row["lo"] <= row["lo50"] <= row["point"] <= row["hi50"] <= row["hi"]
    dm.fig_accuracy_drop(df, W, tmp_path / "again")
    assert (tmp_path / "again" / "F8_accuracy_drop_by_domain.png").read_bytes() == (
        figs / "F8_accuracy_drop_by_domain.png"
    ).read_bytes()


# --- T20: PREREG §5.4 descriptives --------------------------------------------------------------


def _t20(result):
    return result["t20"].set_index(["scope", "policy", "r", "metric"])


def test_t20_means_and_ratios(data, result):
    df, _ = data
    t = _t20(result)
    d = df[(df.domain == "airline") & (df.policy == "L2") & np.isclose(df.r, 0.5)]
    assert t.loc[("airline", "L2", "0.5", "relookups"), "point"] == pytest.approx(
        d.n_relookups.mean(), abs=1e-12
    )
    assert t.loc[("airline", "L2", "0.5", "stub_calls"), "point"] == pytest.approx(
        d.stub_calls.mean(), abs=1e-12
    )
    known = d.auth_compliant.notna()
    assert t.loc[("airline", "L2", "0.5", "auth_compliance"), "point"] == pytest.approx(
        (d.auth_compliant[known].astype(str) == "True").mean(), abs=1e-12
    )
    l3 = df[(df.policy == "L3")]
    assert t.loc[("all", "L3", "pooled", "summary_tokens"), "point"] == pytest.approx(
        l3.summarizer_completion_tokens.sum() / l3.summarizer_calls.sum(), rel=1e-12
    )
    assert pd.isna(t.loc[("all", "L2", "pooled", "summary_tokens"), "point"])
    l0 = df[df.policy == "L0"]
    assert t.loc[("all", "L0", "", "tps"), "point"] == pytest.approx(
        l0.agent_tokens.sum() / l0.success.sum(), rel=1e-12
    )
    comp = df[df.policy != "L0"]
    assert t.loc[("all", "L1-L4", "pooled", "relookups"), "point"] == pytest.approx(
        comp.n_relookups.mean(), abs=1e-12
    )
    assert t.loc[("retail", "L1-L4", "pooled", "success"), "point"] == pytest.approx(
        comp[comp.domain == "retail"].success.mean(), abs=1e-12
    )
    lo, hi = t.loc[("all", "L1", "0.3", "reasks"), ["ci_lo", "ci_hi"]]
    assert lo <= t.loc[("all", "L1", "0.3", "reasks"), "point"] <= hi


def test_t20_lists_prereg_items_and_what_cannot_be_computed(result):
    metrics = set(result["t20"]["metric"])
    assert {
        "extra_writes",
        "extra_write_rate",
        "auth_compliance",
        "relookups",
        "reasks",
        "rounds",
        "summary_tokens",
        "stub_calls",
        "tps",
    } <= metrics
    assert "overshoot" in ds.NOT_COMPUTABLE
    md = (result["paths"]["tables"] / "T20_descriptives.md").read_text()
    assert "overshoot" in md.lower() and "proxy" in md.lower()


def test_t20_skips_absent_columns(data, tmp_path):
    df, W = data
    t, skipped = ds.descriptive_table(df.drop(columns=["n_reasks", "auth_compliant"]), W)
    assert "reasks" not in set(t["metric"]) and "auth_compliance" not in set(t["metric"])
    assert {"reasks", "auth_compliance"} <= set(skipped)
    assert "relookups" in set(t["metric"])


# --- macros ------------------------------------------------------------------------------------

PAPER = (
    "NEpisodesAnalysed",
    "NTasksAnalysed",
    "AccLZero",
    "AccLOne",
    "AccLTwo",
    "AccLThree",
    "AccLFour",
    "AccDropAirline",
    "AccDropRetail",
    "AccDropAirlineSeedOne",
    "AccDropAirlineSeedTwo",
    "AccDropRetailSeedOne",
    "AccDropRetailSeedTwo",
    "SuccessLZero",
    "SuccessCompacted",
    "MissingDiffPoint",
    "MissingDiffCI",
    "WrongDiffPoint",
    "WrongDiffCI",
    "MissingDiffAirline",
    "MissingDiffRetail",
    "RelookupsLZero",
    "RelookupsCompacted",
)


def test_macro_names_do_not_depend_on_the_data(result):
    full, empty = dm.macros(result), dm.macros(None)
    assert list(full) == list(empty)
    assert all(m.value == NA for m in empty.values())
    assert set(PAPER) <= set(full)
    nb.merge(nb.design_numbers(), nb.evaluation_numbers(None), sec.macros(None), full)


def test_macro_values(data, result):
    df, _ = data
    m = parse(nb.render(dm.macros(result)))
    t = _t19(result)
    assert m["NEpisodesAnalysed"] == nb.count(len(df))
    assert m["NTasksAnalysed"] == "7"
    assert m["AccDropAirline"] == nb.pct(t.loc[("airline", "D1", "pooled"), "point"])
    assert m["AccDropRetailCI"] == nb.ci(
        t.loc[("retail", "D1", "pooled"), "ci_lo"],
        t.loc[("retail", "D1", "pooled"), "ci_hi"],
        nb.pct,
    )
    s = result["drops"].set_index(["scope", "seed"])
    assert m["AccDropAirlineSeedTwo"] == nb.pct(s.loc[("airline", "2"), "point"])
    assert m["AccDropAirlineSeedThree"] == NA
    assert m["MissingDiffPoint"] == nb.pct(t.loc[("all", "D2", "pooled"), "point"])
    assert m["WrongDiffCI"] == nb.ci(
        t.loc[("all", "D3", "pooled"), "ci_lo"], t.loc[("all", "D3", "pooled"), "ci_hi"], nb.pct
    )
    assert m["PiTwoRetailPoint"] == nb.pct(t.loc[("retail", "pi2", "pooled"), "point"])
    assert m["RhoFourAirlineCI"] == nb.ci(
        t.loc[("airline", "rho4", "pooled"), "ci_lo"],
        t.loc[("airline", "rho4", "pooled"), "ci_hi"],
        nb.ratio,
    )
    acc0 = df.loc[df.policy == "L0", "accuracy"].mean()
    assert m["AccLZero"] == nb.pct(acc0)
    # the cost table (T22) owns \TPS* and \TPSDiff*: none emitted here
    assert not any(k.startswith("TPS") for k in m)
    rel = df.loc[df.policy != "L0", "n_relookups"].mean()
    assert m["RelookupsCompacted"] == f"{rel:.2f}"


@pytest.mark.parametrize(
    "x, s",
    [
        (212_634.0, "212.6k"),
        (-5_412.0, r"\ensuremath{-}5.4k"),
        (float("inf"), r"\ensuremath{\infty}"),
        (None, NA),
        (float("nan"), NA),
        (-20.0, "0.0k"),
    ],
)
def test_kilo_format(x, s):
    assert dm.kilo(x) == s


# --- CLI ---------------------------------------------------------------------------------------


def test_cli_writes_t19_t20_f8_and_macros_in_both_variants(tmp_path, capsys):
    from tests.test_secondary import _cli

    eps, lv = make_dom_run()
    assert _cli(tmp_path, eps, lv) == 0
    assert _cli(tmp_path, eps, lv, "--keep-a2") == 0
    capsys.readouterr()
    prim, sens = tmp_path / "run" / "analysis", tmp_path / "run" / "analysis-keepA2"
    for out in (prim, sens):
        assert (out / "tables" / "T19_domain_r.csv").exists()
        assert (out / "tables" / "T20_descriptives.csv").exists()
        assert (out / "figures" / "F8_accuracy_drop_by_domain.png").exists()
    mp, ms = (parse((o / "numbers.tex").read_text()) for o in (prim, sens))
    for name in PAPER:
        assert mp[name] != NA and ms["KeepAtwo" + name] != NA, name
    # the A2 block (retail 40, seed 2) is out of the primary only
    assert int(mp["NEpisodesAnalysed"]) + 13 == int(ms["KeepAtwoNEpisodesAnalysed"])
    assert "Sensitivity: A2 blocks kept" in (sens / "tables" / "T20_descriptives.md").read_text()


def test_cli_on_a_minimal_run_still_writes_t19(tmp_path, capsys):
    """episodes.csv without the §5.4 and n_pressure columns: T19 notes Π2, T20 keeps what it can."""
    from analysis.study.__main__ import main
    from tests.test_figures import _write_run

    run = _write_run(tmp_path)
    assert main(["--run", str(run), "--n-boot", "60"]) == 0
    out = run / "analysis"
    t19 = pd.read_csv(out / "tables" / "T19_domain_r.csv", keep_default_na=False)
    assert (t19["id"] == "pi2").any()
    t20 = pd.read_csv(out / "tables" / "T20_descriptives.csv")
    assert set(t20["metric"]) == {
        "accuracy",
        "success",
        "tps",
        "missing_share",
        "wrong_share",
        "wrong_given_matched",
    }
    m = parse((out / "numbers.tex").read_text())
    assert m["AccDropAirline"] != NA and m["RelookupsLZero"] == NA
    assert "T20: skipped" in capsys.readouterr().out
    json.loads((out / "scope.json").read_text())


def test_one_seed_gives_one_drop_row_per_scope_and_macros(data, tmp_path):
    """A single analysed seed: its per-seed drop is the all-seeds drop (no duplicate rows)."""
    df, W = data
    one = df[df["seed"] == 1]
    res = dm.run(one, W, tmp_path / "f", tmp_path / "t")
    assert not res["drops"].duplicated(["scope", "seed"]).any()
    assert set(res["drops"]["seed"]) == {"1"}
    m = parse(nb.render(dm.macros(res)))
    assert m["AccDropAirlineSeedOne"] == m["AccDropAirline"] != NA
    assert m["AccDropAirlineSeedTwo"] == NA


def test_partial_design_skips_absent_cells(data, tmp_path, capsys):
    """A run without L3 (a cut cell, or a scripted test run): T19 marks the rows needing L3 'not
    run', T20 skips its conditions, F8 draws the policies present without the mean row, and the
    drop macros are \\NA."""
    df, W = data
    res = dm.run(df[df["policy"] != "L3"], W, tmp_path / "f", tmp_path / "t")
    t = res["t19"].set_index(["scope", "id", "r"])
    assert t.loc[("all", "D1", "pooled"), "note"] == "not run"
    assert np.isfinite(t.loc[("all", "D4", "pooled"), "point"])  # L1 - L0 runs
    assert "L3" not in set(res["t20"]["policy"]) and "L1-L4" not in set(res["t20"]["policy"])
    est = pd.read_csv(tmp_path / "f" / "F8_accuracy_drop_by_domain.csv")
    assert set(est["row"]) == {"L1", "L2", "L4"}
    assert res["drops"].empty
    m = parse(nb.render(dm.macros(res)))
    assert m["AccDropAirline"] == m["AccDropAirlineSeedOne"] == NA
    assert m["AccLTwo"] != NA and m["AccLThree"] == NA
    only_l0 = dm.run(df[df["policy"] == "L0"], W, tmp_path / "f0", tmp_path / "t0")
    assert not (tmp_path / "f0" / "F8_accuracy_drop_by_domain.png").exists()
    assert "skip F8" in capsys.readouterr().out
    assert parse(nb.render(dm.macros(only_l0)))["AccLZero"] != NA


@pytest.mark.parametrize(
    "unit, x, s",
    [
        ("pp", -0.0004, "0.0"),
        ("pp", -0.012, "-1.2"),
        ("tokens", -20.0, "0.0k"),
        ("ratio", -0.001, "0.00"),
        ("%", 0.9651, "96.5"),
    ],
)
def test_table_views_have_no_negative_zero(unit, x, s):
    assert dm._shown_value(unit, x) == s
    assert ds._fmt({"pp": "pct", "%": "pct", "tokens": "kilo"}.get(unit, "num"), x) == s


# --- wrong-argument given matched (fp4-35k.37, review R4-11) ------------------------------------


def _wgm(d):
    return d.n_wrong_argument.sum() / (d.n_gold_writes - d.n_missing).sum()


def test_t20_wrong_given_matched_is_wrong_over_non_missing_writes(data, result):
    """A missing write cannot be wrong, so the wrong-argument share of gold writes falls when more
    go missing; wrong ÷ matched (non-missing) writes does not."""
    df, _ = data
    t = _t20(result)
    assert ds.METRICS["wrong_given_matched"][3] == "pct"
    l0, comp = df[df.policy == "L0"], df[df.policy != "L0"]
    assert t.loc[("all", "L0", "", "wrong_given_matched"), "point"] == pytest.approx(
        _wgm(l0), rel=1e-12
    )
    assert t.loc[("all", "L1-L4", "pooled", "wrong_given_matched"), "point"] == pytest.approx(
        _wgm(comp), rel=1e-12
    )
    d = df[(df.domain == "retail") & (df.policy == "L2") & np.isclose(df.r, 0.5)]
    assert t.loc[("retail", "L2", "0.5", "wrong_given_matched"), "point"] == pytest.approx(
        _wgm(d), rel=1e-12
    )
    lo, hi = t.loc[("airline", "L0", "", "wrong_given_matched"), ["ci_lo", "ci_hi"]]
    assert lo <= t.loc[("airline", "L0", "", "wrong_given_matched"), "point"] <= hi


def test_t19_d8_is_wrong_given_matched_l1_l4_minus_l0(data, result):
    df, W = data
    t = _t19(result)
    for scope in ("all", "airline", "retail"):
        d = df if scope == "all" else df[df.domain == scope]
        want = _wgm(d[d.policy != "L0"]) - _wgm(d[d.policy == "L0"])
        row = t.loc[(scope, "D8", "pooled")]
        assert row["point"] == pytest.approx(want, abs=1e-12)
        assert row["unit"] == "pp" and row["metric"] == "wrong-argument given matched"
        assert row["ci_lo"] <= row["point"] <= row["ci_hi"]
    assert ("all", "D8", "0.5") in t.index


WGM = (
    "WrongGivenMatchedLZero",
    "WrongGivenMatchedLZeroCI",
    "WrongGivenMatchedCompacted",
    "WrongGivenMatchedCompactedCI",
    "WrongGivenMatchedDiffPoint",
    "WrongGivenMatchedDiffCI",
    "WrongGivenMatchedLZeroAirline",
    "WrongGivenMatchedCompactedRetailCI",
    "WrongGivenMatchedDiffAirline",
    "WrongGivenMatchedDiffAirlineCI",
    "WrongGivenMatchedDiffRetail",
    "WrongGivenMatchedDiffRetailCI",
)


def test_wrong_given_matched_macros(data, result):
    df, _ = data
    assert set(WGM) <= set(dm.macros(None))
    m = parse(nb.render(dm.macros(result)))
    t19, t20 = _t19(result), _t20(result)
    assert m["WrongGivenMatchedLZero"] == nb.pct(_wgm(df[df.policy == "L0"]))
    k = ("retail", "L1-L4", "pooled", "wrong_given_matched")
    assert m["WrongGivenMatchedCompactedRetailCI"] == nb.ci(
        t20.loc[k, "ci_lo"], t20.loc[k, "ci_hi"], nb.pct
    )
    assert m["WrongGivenMatchedDiffPoint"] == nb.pct(t19.loc[("all", "D8", "pooled"), "point"])
    r = t19.loc[("airline", "D8", "pooled")]
    assert m["WrongGivenMatchedDiffAirline"] == nb.pct(r["point"])
    assert m["WrongGivenMatchedDiffAirlineCI"] == nb.ci(r["ci_lo"], r["ci_hi"], nb.pct)


def test_t19_t20_captions_state_the_weighting(result):
    tabs = result["paths"]["tables"]
    for name in ("T19_domain_r", "T20_descriptives"):
        md = (tabs / f"{name}.md").read_text()
        for w in ("episode-weighted", "write-weighted"):
            assert w in md, (name, w)
    assert "matched" in (tabs / "T20_descriptives.md").read_text()
