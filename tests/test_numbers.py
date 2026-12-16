"""Tests for analysis/study/numbers.py (numbers.tex export, spec §1, §6.11; ticket fp4-i6k.5)."""

import math

import pytest

from analysis.study import numbers as nb

NA = r"\NA"


# --- Task 1: names and formatters --------------------------------------------------------------


@pytest.mark.parametrize(
    "parts, name",
    [
        (("A1", "Point"), "AOnePoint"),
        (("H1a", "Verdict"), "HOneAVerdict"),
        (("e_rec", "CI"), "ERecCI"),
        (("rho4", "Lo"), "RhoFourLo"),
        (("pi2",), "PiTwo"),
        (("qwen3-8b", "max_steps"), "QwenThreeEightBMaxSteps"),
        (("qwen3.5-9b", "B", "retail"), "QwenThreePointFiveNineBBRetail"),
        (("r", "0.3"), "RZeroPointThree"),
        (("B12",), "BOneTwo"),
    ],
)
def test_macro_name(parts, name):
    assert nb.macro_name(*parts) == name


@pytest.mark.parametrize("bad", ["", "_", "3"])
def test_macro_name_rejects_names_without_a_leading_letter(bad):
    with pytest.raises(ValueError):
        nb.macro_name(bad)


@pytest.mark.parametrize(
    "x, out",
    [
        (0.1234, "12.3"),
        (-0.05, r"\ensuremath{-}5.0"),
        (0.0, "0.0"),
        (1.0, "100.0"),
        (-0.00001, "0.0"),  # no negative zero
        (None, NA),
        (math.nan, NA),
        (math.inf, r"\ensuremath{\infty}"),
    ],
)
def test_pct(x, out):
    assert nb.pct(x) == out


@pytest.mark.parametrize(
    "x, out",
    [
        (0.734, "0.73"),
        (1.0, "1.00"),
        (math.inf, r"\ensuremath{\infty}"),
        (None, NA),
        (-math.inf, r"\ensuremath{-}\ensuremath{\infty}"),
    ],
)
def test_ratio(x, out):
    assert nb.ratio(x) == out


@pytest.mark.parametrize(
    "x, out",
    [
        (0.0123, "0.012"),
        (0.0004, r"\ensuremath{<}0.001"),
        (1.0, "1.000"),
        (None, NA),
        (math.nan, NA),
    ],
)
def test_pval(x, out):
    assert nb.pval(x) == out


@pytest.mark.parametrize(
    "x, out",
    [
        (33776, "33{,}776"),
        (7184, "7{,}184"),
        (999, "999"),
        (1234567, "1{,}234{,}567"),
        (2345.5, "2{,}345.5"),
        (23.0, "23"),
        (-1200, r"\ensuremath{-}1{,}200"),
        (None, NA),
    ],
)
def test_count(x, out):
    assert nb.count(x) == out


def test_ci():
    assert nb.ci(0.1, 0.25, nb.pct) == "[10.0, 25.0]"
    assert nb.ci(None, 0.25, nb.pct) == NA
    assert nb.ci(0.8, math.inf, nb.ratio) == r"[0.80, \ensuremath{\infty}]"


def test_tex_text_escapes_specials_and_unicode():
    assert (
        nb.tex_text("arms holding: disconfirm_cost, margin")
        == r"arms holding: disconfirm\_cost, margin"
    )
    assert nb.tex_text("50% & ≥ 1") == r"50\% \& $\geq$ 1"


# --- Task 2: results from an Evaluation, render, golden ------------------------------------------

import re  # noqa: E402
from pathlib import Path  # noqa: E402

from analysis.study import hypotheses as hy  # noqa: E402
from analysis.study.hypotheses import Est, Verdict  # noqa: E402

GOLDEN = Path(__file__).parent / "fixtures" / "numbers" / "golden.tex"
NEWCOMMAND = re.compile(r"^\\newcommand\{\\([^}]*)\}\{(.*)\}  % (.*)$")


def synthetic_evaluation() -> hy.Evaluation:
    """Hand-built Evaluation: A9 / H2 inputs not run, an infinite ratio bound, p < 0.001."""
    E = Est
    c = {
        "A1": E(0.031, -0.02, 0.085, 0.62, 0.21),
        "A2": E(0.012, -0.041, 0.066, 0.62, 0.66),
        "A3": E(-0.0451, -0.1, 0.004, 0.31, 0.08),
        "A4": E(0.21, 0.12, 0.30, 0.004, 0.0005),
        "A5": E(0.18, 0.09, 0.27, 0.006, 0.001),
        "A6": E(0.14, 0.05, 0.22, 0.012, 0.004),
        "A7": E(0.07, -0.01, 0.15, 0.31, 0.09),
        "A8": E(0.02, -0.03, 0.07, 0.62, 0.43),
        "A9": None,
        "E1": E(0.012, -0.041, 0.066, 0.009, 0.0045),
        "E2": E(-0.02, -0.07, 0.03, 0.002, 0.001),
        "B1": E(0.09, 0.03, 0.15, 0.02, 0.005),
        "B2": E(0.04, -0.01, 0.09, 0.2, 0.1),
        "B3": E(-0.01, -0.04, 0.02, 0.9, 0.5),
        "B4": E(0.0, -0.03, 0.03, 1.0, 1.0),
        "B5": E(0.02, -0.01, 0.05, 0.6, 0.2),
        "S": E(-0.02, -0.07, 0.03, 0.62, 0.43),
        "I": None,
        "e_rec": None,
        "e_dia": None,
        "rho": E(0.734, 0.61, 0.882),
        "rho4": E(0.95, 0.81, math.inf),
        "kappa": E(1.12, 0.97, 1.3),
        "pi1": E(0.156, 0.08, 0.23),
        "pi2": E(0.4123, 0.36, 0.47),
    }
    pre = hy.Precondition(True, "met", {"pi1": True, "pi2": True})
    R = hy.Result
    results = {
        "H1a": R("H1a", Verdict.SUPPORTED, "arms holding: margin, cost"),
        "H1b": R("H1b", Verdict.INCONCLUSIVE, "arms holding: none"),
        "H2": R("H2", Verdict.INCONCLUSIVE, "not run: e_rec, e_dia, inter"),
        "H3a": R("H3a", Verdict.PARTIAL, "arms holding: b1_above"),
        "H3b": R("H3b", Verdict.INCONCLUSIVE, "arms holding: none"),
        "H4": R("H4", Verdict.DISCONFIRMED, "arms holding: disconfirm_cost"),
    }
    seeds = {k: (1, 2) for k, v in c.items() if v is not None}
    seeds["B1"] = (1,)
    return hy.Evaluation(pre, results, c, seeds)


def parse(tex: str) -> dict[str, str]:
    out = {}
    for line in tex.splitlines():
        m = NEWCOMMAND.match(line)
        if m:
            assert m.group(1) not in out, f"duplicate {m.group(1)}"
            out[m.group(1)] = m.group(2)
    return out


def test_golden_numbers_tex():
    tex = nb.render(nb.evaluation_numbers(synthetic_evaluation(), boot=(2000, 20261207)))
    assert tex == GOLDEN.read_text()


def test_rendered_macros_are_valid_and_unique():
    tex = nb.render(nb.evaluation_numbers(synthetic_evaluation()))
    lines = [ln for ln in tex.splitlines() if ln.startswith("\\newcommand")]
    names = [NEWCOMMAND.match(ln).group(1) for ln in lines]
    assert all(re.fullmatch(r"[A-Za-z]+", n) for n in names)
    assert len(names) == len(set(names))
    assert r"\providecommand{\NA}{n/a}" in tex


def test_result_values():
    m = parse(nb.render(nb.evaluation_numbers(synthetic_evaluation(), boot=(2000, 20261207))))
    assert m["AOnePoint"] == "3.1" and m["AOneCI"] == r"[\ensuremath{-}2.0, 8.5]"
    assert m["AThreePoint"] == r"\ensuremath{-}4.5"
    assert m["AFourP"] == "0.004" and m["AFourPRaw"] == r"\ensuremath{<}0.001"
    assert m["ANinePoint"] == m["ANineCI"] == m["ANineP"] == m["ANineSeeds"] == NA
    assert m["RhoPoint"] == "0.73" and m["RhoFourCI"] == r"[0.81, \ensuremath{\infty}]"
    assert "RhoP" not in m and "PiTwoP" not in m
    assert m["PiTwoPoint"] == "41.2"
    assert (
        m["HOneAVerdict"] == "supported" and m["HFourReason"] == r"arms holding: disconfirm\_cost"
    )
    assert m["PreconditionMet"] == "met"
    assert m["BOneSeeds"] == "1" and m["BOneNSeeds"] == "1" and m["AOneSeeds"] == "1, 2"
    assert m["BootReplicates"] == "2{,}000" and m["BootSeed"] == "20261207"


def test_no_evaluation_gives_all_na_with_the_same_names():
    full = nb.evaluation_numbers(synthetic_evaluation())
    empty = nb.evaluation_numbers(None)
    assert list(full) == list(empty)
    assert all(m.value == NA for m in empty.values())


def test_unknown_contrast_key_is_an_error():
    ev = synthetic_evaluation()
    ev.contrasts["Z9"] = Est(0.1, 0.0, 0.2)
    with pytest.raises(ValueError, match="Z9"):
        nb.evaluation_numbers(ev)


def test_merge_rejects_duplicates():
    a = nb.evaluation_numbers(None)
    with pytest.raises(ValueError, match="duplicate"):
        nb.merge(a, a)


# --- Task 3: design numbers from the committed artefacts ----------------------------------------

import json  # noqa: E402
import statistics  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MODELS = sorted(p.stem for p in (ROOT / "budgets").glob("*.json"))


def _load(*parts):
    return json.loads(ROOT.joinpath(*parts).read_text())


@pytest.fixture(scope="module")
def design():
    return nb.design_numbers(ROOT)


def test_design_covers_every_committed_model(design):
    assert MODELS == ["qwen3-8b", "qwen3.5-9b"]
    for slug in MODELS:
        assert nb.macro_name(slug, "MaxSteps") in design


@pytest.mark.parametrize("slug", MODELS)
def test_design_budgets_match_json(design, slug):
    b = _load("budgets", f"{slug}.json")
    v = lambda *p: design[nb.macro_name(slug, *p)].value  # noqa: E731
    assert v("MaxSteps") == str(b["header"]["max_steps"])
    assert v("StepsMedian") == nb.count(b["header"]["steps"]["median"])
    assert v("StepsPNinetyNine") == nb.count(b["header"]["steps"]["p99"])
    every = []
    for dom, tasks in b["tasks"].items():
        for key, field in (("MedianB", "B"), ("MedianP", "P"), ("MedianDRef", "D_ref")):
            assert v(key, dom) == nb.count(statistics.median(t[field] for t in tasks.values()))
        every += [t["B"] for t in tasks.values()]
    assert v("MedianB", "all") == nb.count(statistics.median(every))


@pytest.mark.parametrize("slug", MODELS)
def test_design_replay_matches_json(design, slug):
    rep = _load("results", "replay", f"{slug}.json")
    variant = _load("budgets", f"{slug}.json")["header"]["dialogue_variant"]
    v = lambda *p: design[nb.macro_name(slug, *p)].value  # noqa: E731
    rates = []
    for r, by_dom in rep["results"][variant].items():
        for dom, row in by_dom.items():
            assert v("FiringRate", dom, "r", r) == nb.pct(row["firing_rate"])
            assert v("RequestAnyBeforeFire", dom, "r", r) == nb.pct(
                row["request_any_before_first_fire"]
            )
            assert v("RequestGoldBeforeFire", dom, "r", r) == nb.pct(
                row["request_gold_before_first_fire"]
            )
            rates.append(row["firing_rate"])
    assert v("FiringRateMin") == nb.pct(min(rates))
    assert design["FiringThreshold"].value == nb.pct(rep["firing_threshold"])


@pytest.mark.parametrize("slug", MODELS)
def test_design_preflight_matches_json(design, slug):
    pf = _load("preflight", f"{slug}.json")
    ov = pf["overflow"]
    v = lambda *p: design[nb.macro_name(slug, *p)].value  # noqa: E731
    assert v("OverflowMaxTotal") == nb.count(ov["max_total"])
    assert v("OverflowHeadroom") == nb.count(ov["headroom"])
    assert v("OverflowHeadroomPct") == nb.pct(ov["headroom"] / ov["window"])
    assert v("MaxPreload") == nb.count(ov["max_P"]["P"])
    assert v("MaxPreloadTask") == f"{ov['max_P']['domain']} {ov['max_P']['task_id']}"
    for dom, n in pf["pinned_prompt_tokens"].items():
        assert v("PinnedPrompt", dom) == nb.count(n)
    assert design["ContextWindow"].value == nb.count(ov["window"])
    for dom, c in pf["counts"].items():
        assert design[nb.macro_name("NTasks", dom)].value == str(c["tasks"])
        assert design[nb.macro_name("NGoldWrites", dom)].value == str(c["writes"])


def test_design_known_values(design):
    # spot checks against the committed files (spec §6.5 counts; qwen3-8b preflight)
    assert design["NTasksTotal"].value == "129" and design["NGoldWritesTotal"].value == "223"
    assert design["ContextWindow"].value == "40{,}960"
    assert design["QwenThreeEightBOverflowHeadroom"].value == "7{,}184"
    assert design["QwenThreeEightBMaxSteps"].value == "44"
    assert design["BudgetFactor"].value == "0.25"
    assert design["RGrid"].value == "0.3, 0.5, 0.7"
    assert design["MarginPP"].value == "10.0"


def test_design_names_valid_and_render_deterministic(design):
    assert all(re.fullmatch(r"[A-Za-z]+", n) for n in design)
    both = nb.merge(design, nb.evaluation_numbers(None))
    assert nb.render(both) == nb.render(
        nb.merge(nb.design_numbers(ROOT), nb.evaluation_numbers(None))
    )


def test_design_rejects_inconsistent_counts(tmp_path):
    for sub in ("budgets", "preflight", "results/replay"):
        (tmp_path / sub).mkdir(parents=True)
    for slug in MODELS:
        for sub in ("budgets", "preflight", "results/replay"):
            (tmp_path / sub / f"{slug}.json").write_text((ROOT / sub / f"{slug}.json").read_text())
    pf = _load("preflight", f"{MODELS[0]}.json")
    pf["counts"]["airline"]["tasks"] = 25
    (tmp_path / "preflight" / f"{MODELS[0]}.json").write_text(json.dumps(pf))
    with pytest.raises(ValueError, match="differ"):
        nb.design_numbers(tmp_path)


# --- Task 4: CLIs ---------------------------------------------------------------------------------


def test_design_only_cli(tmp_path, capsys):
    out = tmp_path / "sub" / "numbers-design.tex"
    assert nb.main(["--design-only", "--out", str(out)]) == 0
    tex = out.read_text()
    m = parse(tex)
    assert m["QwenThreeEightBMaxSteps"] == "44" and m["AOnePoint"] == NA
    assert tex == nb.render(nb.merge(nb.design_numbers(ROOT), nb.evaluation_numbers(None)))
    assert str(out) in capsys.readouterr().out


def test_cli_needs_design_only():
    with pytest.raises(SystemExit):
        nb.main(["--out", "x.tex"])


def test_from_table_runs_evaluate_when_every_column_is_present():
    from analysis.study import stats
    from tests.test_hypotheses import FOR, TBD, make_df

    W = stats.weights(TBD, n_boot=400, seed=11)
    df = make_df(FOR)
    ev = nb.from_table(df, W)
    assert ev is not None
    want = hy.evaluate(df, W)
    assert ev.contrasts["A2"] == want.contrasts["A2"]
    assert nb.from_table(df.drop(columns=[hy.Columns().n_pressure]), W) is None


def test_study_cli_writes_numbers_tex(tmp_path, capsys):
    from analysis.study.__main__ import main
    from tests.test_figures import _write_run

    run_dir = _write_run(tmp_path)
    out = tmp_path / "out"
    assert main(["--run", str(run_dir), "--out", str(out), "--n-boot", "100"]) == 0
    m = parse((out / "numbers.tex").read_text())
    assert m["BootReplicates"] == "100" and m["BootSeed"] == "20261207"
    assert m["QwenThreeEightBMaxSteps"] == "44"
    # the figures fixture lacks some hypotheses.Columns, so the results are \NA
    assert m["HOneAVerdict"] == NA
    printed = capsys.readouterr().out
    assert "numbers.tex" in printed and "skip T9" in printed
    assert not (out / "hypotheses.json").exists()


def test_study_cli_writes_hypotheses_json_for_t9(tmp_path, capsys):
    """With every hypotheses.Columns column, the CLI writes <out>/hypotheses.json from the
    same Evaluation as numbers.tex, and T9 is built from it."""
    import json

    import pandas as pd

    from analysis.study.__main__ import main
    from tests.test_hypotheses import FOR, make_df

    df = make_df(FOR)
    df["episode_id"] = [f"e{i}" for i in range(len(df))]
    df["n_correct"] = (df["accuracy"].clip(0, 1) * 4).round().astype(int)
    df["n_wrong_argument"] = 0
    df["n_gold_writes"] = 4
    df["accuracy"] = df["n_correct"] / 4
    ev = tmp_path / "run" / "eval"
    ev.mkdir(parents=True)
    df.to_csv(ev / "episodes.csv", index=False)
    out = tmp_path / "out"
    assert main(["--run", str(tmp_path / "run"), "--out", str(out), "--n-boot", "100"]) == 0
    doc = json.loads((out / "hypotheses.json").read_text())
    t9 = pd.read_csv(out / "tables" / "T9_verdicts.csv")
    assert list(t9["hypothesis"]) == [h["hypothesis"] for h in doc["hypotheses"]]
    m = parse((out / "numbers.tex").read_text())
    for h in doc["hypotheses"]:
        assert m[nb.macro_name(h["hypothesis"], "Verdict")] == h["verdict"]
    assert doc["bootstrap"] == {"n_boot": 100, "seed": 20261207}


# --- run descriptives the paper quotes (fp4-35k.31) ---------------------------------------------


def _run_df():
    import numpy as np

    from tests.test_hypotheses import FOR, make_df

    df = make_df(FOR)
    rng = np.random.default_rng(5)
    n = len(df)
    df["n_reasks"] = rng.poisson(1.0, n) + (df["policy"] != "L0").astype(int) * rng.binomial(
        1, 0.2, n
    )
    df["termination"] = rng.choice(
        ["max_steps", "user_stop", "too_many_errors"], n, p=[0.3, 0.6, 0.1]
    )
    df["agent_length_cuts"] = rng.binomial(1, 0.1, n)
    df["n_model_calls"] = 10
    summ = df["policy"].isin(["L3", "L4"])
    df["summarizer_calls"] = summ.astype(int) * 4
    df["summary_length_cuts"] = summ.astype(int) * rng.binomial(4, 0.6, n)
    return df


@pytest.fixture(scope="module")
def run_macros():
    from analysis.study import stats
    from tests.test_hypotheses import TBD

    df = _run_df()
    W = stats.weights(TBD, n_boot=300, seed=3)
    targets = {
        (d, t): {0.3: 900.0, 0.5: 1500.0, 0.7: 2100.0}
        if d == "airline"
        else {0.3: 2500.0, 0.5: 4000.0, 0.7: 6000.0}
        for d in TBD
        for t in TBD[d]
    }
    return df, nb.run_numbers(df, W, targets=targets)


def test_run_numbers_without_data_are_na_with_the_same_names(run_macros):
    _, full = run_macros
    empty = nb.run_numbers(None)
    assert list(empty) == list(full)
    assert all(m.value == NA for m in empty.values())
    assert all(re.fullmatch(r"[A-Za-z]+", k) for k in full)


def test_run_numbers_values(run_macros):
    import numpy as np
    import pandas as pd

    df, m = run_macros
    v = {k: x.value for k, x in m.items()}
    l0, comp = df[df["policy"] == "L0"], df[df["policy"] != "L0"]
    assert v["RestatementsLZero"] == nb.dec2(l0["n_reasks"].mean())
    assert v["RestatementsLZeroShare"] == nb.pct((l0["n_reasks"] >= 1).mean())
    assert v["RestatementsCompacted"] == nb.dec2(comp["n_reasks"].mean())
    assert v["RestatementsDiff"] == nb.dec2(comp["n_reasks"].mean() - l0["n_reasks"].mean())
    assert v["RestatementsDiffCI"].startswith("[")
    acc = {p: df.loc[df["policy"] == p, "accuracy"].mean() for p in ("L1", "L2", "L3")}
    assert v["BestSinglePolicy"] == max(acc, key=acc.get)
    for p in ("L1", "L4"):
        s = df[df["policy"] == p]
        assert v[nb.macro_name("PiTwo", p, "Point")] == nb.pct(
            s["n_pressure"].sum() / s["n_gold_writes"].sum()
        )
    miss = comp[(comp["domain"] == "retail") & (comp["n_missing"] > 0)]
    assert v["MissingEndUserStopRetail"] == nb.pct((miss["termination"] == "user_stop").mean())
    assert v["MissingEndEpisodesRetail"] == nb.count(len(miss))
    s = df[(df["domain"] == "airline") & (df["policy"] == "L3") & np.isclose(df["r"], 0.3)]
    assert (
        v["SummaryCutAirlineLThreeRZeroPointThree"]
        == f"{s['summary_length_cuts'].sum()} of {s['summarizer_calls'].sum()}"
    )
    assert v["SummaryCutShareRetailLFour"] != NA
    # kept-token bins: airline r=0.3 (900) is the only <= 1k cell; 2k-3k holds airline 0.7 and
    # retail 0.3; nothing above 5k but retail 0.7
    air = comp[(comp["domain"] == "airline") & np.isclose(comp["r"], 0.3)]
    base = l0.set_index(["domain", "task", "seed"])["accuracy"]
    loss = (
        base.reindex(pd.MultiIndex.from_frame(air[["domain", "task", "seed"]])).to_numpy()
        - air["accuracy"].to_numpy()
    ).mean()
    assert v["LossKeptLeOneK"] == nb.pct(loss)
    assert v["LossKeptLeOneKAirlineShare"] == "100.0"
    assert v["LossKeptTwoThreeKEpisodes"] == nb.count(4 * 12 * 2 + 4 * 24 * 2)
    assert v["LossKeptGtFiveKAirlineShare"] == "0.0"
    piv = l0.pivot_table(index=["domain", "task"], columns="seed", values="accuracy")
    assert v["LZeroSeedCorr"] == nb.dec2(piv[1].corr(piv[2]))
    cell = (
        df.assign(rr=df["r"].fillna(-1))
        .groupby(["domain", "task", "policy", "rr"])["accuracy"]
        .transform("mean")
    )
    ss = ((df["accuracy"] - df["accuracy"].mean()) ** 2).sum()
    assert v["SeedResidualShare"] == nb.pct(((df["accuracy"] - cell) ** 2).sum() / ss)


def test_run_numbers_skip_absent_columns():
    from analysis.study import stats
    from tests.test_hypotheses import FOR, TBD, make_df

    m = nb.run_numbers(make_df(FOR), stats.weights(TBD, n_boot=100, seed=1))
    assert m["RestatementsLZero"].value == NA and m["MissingEndMaxStepsAirline"].value == NA
    assert m["LossKeptLeOneK"].value == NA  # no budget targets
    assert m["BestSinglePolicy"].value in ("L1", "L2", "L3")
    assert m["PiTwoLOnePoint"].value != NA


def test_summary_cap_matches_the_harness():
    from harness.summarizer import summary_cap

    for B in (1965, 2000, 3001, 9000, 40000):
        for r in (0.3, 0.5, 0.7):
            assert nb.summary_cap(B, r) == summary_cap(B, r)


def test_design_summary_cap_is_the_median_over_tasks(design):
    tasks = _load("budgets", "qwen3.5-9b.json")["tasks"]["airline"].values()
    want = statistics.median(nb.summary_cap(t["B"], 0.3) for t in tasks)
    assert design["QwenThreePointFiveNineBSummaryCapAirlineRZeroPointThree"].value == nb.count(want)


def test_budget_targets_from_the_committed_budgets():
    t = nb._budget_targets(nb.ROOT, "Qwen3.5-9B")
    assert t[("airline", "11")][0.3] == 589
    assert nb._budget_targets(nb.ROOT, None) is None
    assert nb._budget_targets(nb.ROOT, "no-such-model") is None
