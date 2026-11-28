"""analysis/study/present.py: the presentation figures P1–P6 (interim report, slides, paper).

Numbers must equal stats.py on the same W and complete seeds; titles state a claim only when the
data support it (rules tested both ways); files are deterministic.
"""

import json

import numpy as np
import pandas as pd
import pytest

from analysis.study import figures as fg
from analysis.study import hypotheses as hy
from analysis.study import present as pr
from analysis.study import stats
from tests.test_figures import make_run

C = stats.Cond


@pytest.fixture(scope="module")
def run():
    episodes, leaves = make_run()
    df = fg.prepare(episodes, leaves)
    W = stats.weights(stats.tasks_by_domain(df), n_boot=300, seed=11)
    return df, W


# --- seed note ---------------------------------------------------------------------------------

@pytest.mark.parametrize("seeds, planned, want", [
    ([2], (1, 2), "Seed 2 only; seed 1 pending."),
    ([1, 2], (1, 2), "Seeds 1 and 2."),
    ([1, 2, 3], (1, 2, 3), "Seeds 1, 2 and 3."),
    ([1], (1, 2, 3), "Seed 1 only; seeds 2 and 3 pending."),
    ([1, 2], (1,), "Seeds 1 and 2."),
])
def test_seed_note(seeds, planned, want):
    assert pr.seed_note(seeds, planned) == want


def test_seed_note_names_seeds_excluded_as_incomplete():
    """Amendment A2: a seed left out as incomplete is 'excluded (incomplete)', not pending."""
    assert pr.seed_note([1, 2], (1, 2, 3), dropped=[3]) == \
        "Seeds 1 and 2 only; seed 3 excluded (incomplete)."
    assert pr.seed_note([1, 2], (1, 2, 3, 4), dropped=[3]) == \
        "Seeds 1 and 2 only; seed 3 excluded (incomplete); seed 4 pending."


# --- numbers -----------------------------------------------------------------------------------

def test_vs_full_pooled_equals_paired_contrast(run):
    df, W = run
    rs = fg.r_values(df)
    est = pr.vs_full(df, W, "accuracy")
    assert list(est["policy"]) == list(fg.POLICIES) and est["r"].isna().all()
    for p in fg.POLICIES:
        b = stats.contrast(df, "accuracy", C(p, rs), C("L0"), W)
        row = est[est["policy"] == p].iloc[0]
        assert row["point"] == pytest.approx(b.point, abs=1e-12)
        assert (row["lo"], row["hi"]) == pytest.approx(b.ci(), abs=1e-12)
        assert (row["lo50"], row["hi50"]) == pytest.approx(b.ci(0.5), abs=1e-12)


def test_vs_full_by_r_and_ratio_metric(run):
    df, W = run
    est = pr.vs_full(df, W, "missing_share", by_r=True)
    assert len(est) == 4 * 3 and set(est["r"]) == {0.3, 0.5, 0.7}
    b = stats.contrast(df, "n_missing", C("L2", 0.5), C("L0"), W, den="n_gold_writes")
    row = est[(est["policy"] == "L2") & np.isclose(est["r"], 0.5)].iloc[0]
    assert row["point"] == pytest.approx(b.point, abs=1e-12)
    assert (row["lo"], row["hi"]) == pytest.approx(b.ci(), abs=1e-12)


def test_numbers_use_complete_seeds_only(run):
    """Review B2: a partial seed (some tasks never run) is left out of every figure."""
    df, W = run
    partial = df[~((df["seed"] == 2) & (df["task"] == "40"))]
    seed1 = df[df["seed"] == 1]
    got, want = pr.vs_full(partial, W, "accuracy"), pr.vs_full(seed1, W, "accuracy")
    pd.testing.assert_frame_equal(got, want)


def test_levels(run):
    df, W = run
    rs = fg.r_values(df)
    lev = pr.levels(df, W, "tps")
    assert list(lev["policy"]) == ["L0", *fg.POLICIES]
    b = stats.boot_ratio(df, "agent_tokens", "success", C("L3", rs), W)
    row = lev[lev["policy"] == "L3"].iloc[0]
    assert row["point"] == pytest.approx(b.point) and (row["lo"], row["hi"]) == pytest.approx(b.ci())
    acc = pr.levels(df, W, "accuracy")
    assert acc.iloc[0]["point"] == pytest.approx(stats.boot_mean(df, "accuracy", C("L0"), W).point)


def test_failure_mix_shares_sum_to_one(run):
    df, W = run
    mix = pr.failure_mix(df, W)
    assert set(mix["scope"]) == {"airline", "retail"}
    assert set(mix["policy"]) == {"L0", *fg.POLICIES}
    tot = mix[["correct", "wrong_argument", "missing"]].sum(axis=1)
    assert np.allclose(tot, 1.0)
    sub = df[(df["domain"] == "airline") & (df["policy"] == "L1")]
    row = mix[(mix["scope"] == "airline") & (mix["policy"] == "L1")].iloc[0]
    assert row["missing"] == pytest.approx(sub["n_missing"].sum() / sub["n_gold_writes"].sum())


# --- title rules -------------------------------------------------------------------------------

def _rows(points, los=None, his=None, r=None):
    los = los or [p - 0.03 for p in points]
    his = his or [p + 0.03 for p in points]
    return pd.DataFrame({"policy": list(fg.POLICIES), "r": r if r is not None else np.nan,
                         "point": points, "lo": los, "hi": his})


def test_title_loss_claims_only_when_every_range_excludes_zero():
    clear = _rows([-0.100, -0.200, -0.050, -0.150])
    assert pr.title_loss(clear) == ("Every policy loses accuracy vs keeping full history "
                                    "(5 to 20 points)")
    below = _rows([-0.100, -0.200, -0.050, -0.01])
    assert pr.title_loss(below) == ("Every policy scores below full history; "
                                    "not every gap is clear yet")
    mixed = _rows([-0.100, 0.02, -0.050, -0.01])
    assert pr.title_loss(mixed) == "Change in accuracy vs full history"


def test_title_cost():
    acc = _rows([-0.10, -0.20, -0.05, -0.15])
    dearer = _rows([10e3, 20e3, 30e3, 40e3], los=[-5e3, 2e3, -1e3, 4e3],
                   his=[50e3, 60e3, 70e3, 80e3])
    assert pr.title_cost(acc, dearer) == ("Full history is the most accurate, "
                                          "and no policy is cheaper per solved task")
    assert pr.title_cost(_rows([-0.10, 0.01, -0.05, -0.15]), dearer) == \
        "No policy is cheaper per solved task than full history"
    cheaper = _rows([-20e3, 10e3, -30e3, 40e3], los=[-35e3, -5e3, -50e3, -1e3],
                    his=[-5e3, 50e3, -10e3, 70e3])
    assert pr.title_cost(acc, cheaper) == ("Truncation and summarization cost fewer tokens per solved "
                                           "task than full history")
    unclear = _rows([10e3, -2e3, 30e3, 5e3], los=[-5e3, -35e3, -1e3, -50e3],
                    his=[50e3, 20e3, 70e3, 10e3])
    assert pr.title_cost(acc, unclear) == "Accuracy vs tokens per solved task"


def _by_r(points_by_policy, his_by_policy=None):
    rows = []
    for p, pts in points_by_policy.items():
        his = (his_by_policy or {}).get(p, [x + 0.03 for x in pts])
        for r, x, h in zip((0.3, 0.5, 0.7), pts, his):
            rows.append({"policy": p, "r": r, "point": x, "lo": x - 0.05, "hi": h})
    return pd.DataFrame(rows)


def test_title_by_r():
    grow = {"L1": [-0.30, -0.20, -0.10], "L2": [-0.25, -0.15, -0.05],
            "L3": [-0.35, -0.25, -0.15], "L4": [-0.40, -0.30, -0.20]}
    near = {"L1": [-0.20, -0.10, 0.01]}
    assert pr.title_by_r(_by_r(grow, near)) == ("Keeping more memory narrows the loss; "
                                                "only truncation at 70% comes close to full history")
    assert pr.title_by_r(_by_r(grow)) == ("Keeping more memory narrows the loss; "
                                          "no setting comes close to full history")
    two = {"L1": [-0.20, -0.10, 0.01], "L2": [-0.2, -0.1, 0.0]}
    assert pr.title_by_r(_by_r(grow, two)) == (
        "Keeping more memory narrows the loss; only truncation at 70% and masking at 70% "
        "come close to full history")
    flat = dict(grow, L2=[-0.10, -0.20, -0.15])
    many = {p: [0.0, 0.0, 0.0] for p in grow}
    assert pr.title_by_r(_by_r(flat, many)) == ("Change in accuracy vs full history by memory "
                                                "kept; 12 of 12 settings come close")


def test_title_failures():
    m = _rows([0.20, 0.15, 0.10, 0.25])
    w = _rows([0.05, 0.02, 0.01, 0.03])
    assert pr.title_failures(m, w) == ("Most of the lost accuracy is actions never done, "
                                       "not wrong details")
    assert pr.title_failures(w, m) == ("Most of the lost accuracy is wrong details, "
                                       "not actions never done")
    assert pr.title_failures(_rows([0.20, 0.01, 0.10, 0.25]), w) == \
        "What happened to each required database change"


def test_title_scorecard():
    v = {"H1a": "inconclusive", "H1b": "disconfirmed", "H2": "inconclusive",
         "H3a": "inconclusive", "H3b": "inconclusive", "H4": "inconclusive"}
    assert pr.title_scorecard(v) == ("Pre-registered hypotheses: one disconfirmed, "
                                     "five not yet decided")
    assert pr.title_scorecard({h: "supported" for h in v}) == \
        "Pre-registered hypotheses: six supported"
    mix = dict(v, H1a="supported", H4="partial", H3a="disconfirmed")
    assert pr.title_scorecard(mix) == ("Pre-registered hypotheses: one supported, one partly "
                                       "supported, two disconfirmed, two not yet decided")


@pytest.mark.parametrize("verdict, want", [
    ("disconfirmed", "H2: masking and summarization fail on the same kinds of facts"),
    ("supported", "H2: masking and summarization fail on different kinds of facts"),
    ("partial", "H2: masking and summarization fail on partly different kinds of facts"),
    ("inconclusive", "H2: too early to tell whether the error patterns cross"),
])
def test_title_h2(verdict, want):
    assert pr.title_h2(verdict) == want


# --- scorecard rows ----------------------------------------------------------------------------

@pytest.fixture(scope="module")
def t1(run):
    df, W = run
    return fg.contrast_table(df, W)


def test_scorecard_rows_zones_follow_prereg_rules(t1):
    rows = pr.scorecard_rows(t1, {"H1a": "inconclusive", "H2": "disconfirmed"})
    by = {(r["hypothesis"], r["id"]): r for r in rows}
    assert [r["id"] for r in rows] == ["A2", "A7", "A9", "B1", "B2", "B3", "B4", "B5", "A8"]
    assert [r["id"] for r in rows if r["hypothesis"] == "H3b"] == ["B3", "B4", "B5"]   # §7.5
    rules = hy.DEFAULT_RULES
    assert by[("H1a", "A2")]["zone"] == ("below", rules.margin)
    assert by[("H2", "A9")]["zone"] == ("above", rules.h2_partial_min)
    assert by[("H4", "A8")]["zone"] == ("above", -rules.h4_shortfall_max)
    assert by[("H1b", "A7")]["zone"] == ("above", 0.0)
    assert "r = 0.5" in by[("H1a", "A2")]["label"]
    a2 = t1.set_index("id").loc["A2"]
    assert (by[("H1a", "A2")]["point"], by[("H1a", "A2")]["lo"]) == (a2["point"], a2["ci_lo"])
    assert by[("H2", "A9")]["verdict"] == "disconfirmed"
    assert by[("H3a", "B1")]["verdict"] is None            # no verdict given


def test_scorecard_row_not_run(t1):
    t = t1.copy()
    t.loc[t["id"] == "A7", ["point", "ci_lo", "ci_hi"]] = np.nan
    t.loc[t["id"] == "A7", "note"] = "not run"
    row = [r for r in pr.scorecard_rows(t, {}) if r["id"] == "A7"][0]
    assert np.isnan(row["point"]) and row["note"] == "not run"


# --- files -------------------------------------------------------------------------------------

VERDICTS = {"hypotheses": [
    {"hypothesis": h, "verdict": v} for h, v in (
        ("H1a", "inconclusive"), ("H1b", "disconfirmed"), ("H2", "inconclusive"),
        ("H3a", "inconclusive"), ("H3b", "inconclusive"), ("H4", "inconclusive"))],
    "contrasts": {"rho": {"point": 1.50, "lo": 1.10, "hi": 1.90},   # synthetic
                  "rho4": {"point": 0.60, "lo": 0.40, "hi": 0.80}}}
NAMES = ("P1_loss_vs_full", "P2_cost_map", "P3_loss_by_r", "P4_failure_mix", "P5_hypotheses",
         "P6_h2_crossover")


def test_make_all_writes_every_figure_and_facts(run, t1, tmp_path):
    df, W = run
    facts = pr.make_all(df, W, tmp_path, t1=t1, verdicts=VERDICTS, planned=(1, 2))
    files = {p.name for p in tmp_path.iterdir()}
    for n in NAMES:
        assert {f"{n}.png", f"{n}.pdf", f"{n}.csv"} <= files, n
    assert facts["seeds"] == [1, 2] and facts["seed_note"] == "Seeds 1 and 2."
    assert facts["n_episodes"] == len(df)
    assert facts["tasks"] == {"airline": 3, "retail": 4}
    assert facts["titles"]["P1"] == pr.exploratory(pr.title_loss(pr.vs_full(df, W, "accuracy")))
    assert all(facts["titles"][k].endswith("(exploratory)") for k in ("P1", "P2", "P3", "P4"))
    assert facts["titles"]["P5"].startswith("Pre-registered hypotheses: one disconfirmed")
    assert facts["l0_accuracy"] == pytest.approx(
        stats.boot_mean(df, "accuracy", C("L0"), W).point)
    assert facts["cost_ratios"] == {"rho": 1.5, "rho4": 0.6}
    json.dumps(facts, allow_nan=False)                     # strict JSON for the report


def test_make_all_without_verdicts_or_leaves(tmp_path):
    episodes, _ = make_run()
    df = fg.prepare(episodes)
    W = stats.weights(stats.tasks_by_domain(df), n_boot=100, seed=3)
    facts = pr.make_all(df, W, tmp_path, t1=fg.contrast_table(df, W), verdicts=None)
    files = {p.name for p in tmp_path.iterdir()}
    assert "P5_hypotheses.png" not in files and "P6_h2_crossover.png" not in files
    assert "P1_loss_vs_full.png" in files and "P5" not in facts["titles"]


def test_figures_are_deterministic(run, t1, tmp_path):
    df, W = run
    pr.make_all(df, W, tmp_path / "a", t1=t1, verdicts=VERDICTS)
    pr.make_all(df, W, tmp_path / "b", t1=t1, verdicts=VERDICTS)
    for n in NAMES:
        for ext in ("png", "pdf", "csv"):
            assert (tmp_path / "a" / f"{n}.{ext}").read_bytes() == \
                (tmp_path / "b" / f"{n}.{ext}").read_bytes(), (n, ext)


# --- CLI ---------------------------------------------------------------------------------------

def test_cli_writes_presentation_figures_and_report(tmp_path):
    from analysis.study.__main__ import main
    from tests.test_figures import _write_run
    run_dir = _write_run(tmp_path)
    (tmp_path / "v.json").write_text(json.dumps(VERDICTS))
    assert main(["--run", str(run_dir), "--n-boot", "100", "--verdicts",
                 str(tmp_path / "v.json")]) == 0
    out = run_dir / "analysis"
    figs = {p.name for p in (out / "figures").iterdir()}
    assert {f"{n}.png" for n in NAMES} <= figs
    facts = json.loads((out / "presentation.json").read_text())
    assert facts["seeds"] == [1, 2] and facts["planned_seeds"] == [1, 2, 3]
    assert facts["seed_note"] == ("Seeds 1 and 2 only; seed 3 pending. "     # PLANNED_SEEDS
                                  "Primary (A2 applied).")
    assert facts["cost_ratios"] == {"rho": 1.5, "rho4": 0.6}
    assert facts["framing"]["framing"] == "undetermined"      # fixture leaves: no dependence_l0
    assert (out / "report.pdf").read_bytes().startswith(b"%PDF")


def test_cli_planned_seeds_and_no_verdicts(tmp_path):
    from analysis.study.__main__ import main
    from tests.test_figures import _write_run
    run_dir = _write_run(tmp_path, with_leaves=False)
    out = tmp_path / "o"
    assert main(["--run", str(run_dir), "--out", str(out), "--n-boot", "50",
                 "--planned-seeds", "1,2,3"]) == 0
    facts = json.loads((out / "presentation.json").read_text())
    assert facts["seed_note"] == "Seeds 1 and 2 only; seed 3 pending. Primary (A2 applied)."
    figs = {p.name for p in (out / "figures").iterdir()}
    assert "P4_failure_mix.png" in figs and "P5_hypotheses.png" not in figs
    assert (out / "report.pdf").exists()


# --- PREREG §8.4 framing and the recovery-cost facts (fp4-35k.5) ------------------------------

def _refetch(point, lo=None, hi=None, framing=None):
    from analysis.study import secondary as sec
    return pd.DataFrame([
        {"scope": "all", "point": point, "ci_lo": lo, "ci_hi": hi,
         "threshold": sec.DEPENDENCE_SHARE_MIN, "seeds": "1,2",
         "framing": sec.framing(point) if framing is None else framing},
        {"scope": "airline", "point": 0.5, "ci_lo": 0.4, "ci_hi": 0.6,
         "threshold": sec.DEPENDENCE_SHARE_MIN, "seeds": "1,2", "framing": ""}])


def test_framing_facts_follow_the_secondary_t15_row():
    got = pr.framing_facts({"refetch": _refetch(0.034, 0.020, 0.050)})
    assert got == {"framing": "cost of recovering compacted state", "share": 0.034,
                   "lo": 0.020, "hi": 0.050, "threshold": 0.05, "seeds": "1,2"}
    got = pr.framing_facts({"refetch": _refetch(0.12, 0.08, 0.16)})
    assert got["framing"] == "lost memory" and got["share"] == 0.12
    assert pr.framing_facts({"refetch": _refetch(0.05)})["framing"] == "lost memory"   # not < 5%
    for res in (None, {}, {"refetch": None}, {"refetch": _refetch(float("nan"))}):
        got = pr.framing_facts(res)
        assert got["framing"] == "undetermined" and got["threshold"] == 0.05, res
    json.dumps(pr.framing_facts({"refetch": _refetch(float("nan"))}), allow_nan=False)


def test_add_framing_writes_the_fact():
    facts = {"seeds": [1, 2]}
    pr.add_framing(facts, {"refetch": _refetch(0.034, 0.020, 0.050)})
    assert facts["framing"]["framing"] == "cost of recovering compacted state"
    pr.add_framing(facts, None)
    assert facts["framing"]["framing"] == "undetermined"


def _with_recovery_columns(df):
    rng = np.random.default_rng(4)
    comp = (df["policy"] != "L0").to_numpy()
    return df.assign(n_relookups=rng.poisson(0.5 + comp, len(df)),
                     n_relookups_prev_hidden=rng.poisson(0.6, len(df)) * comp,
                     n_model_calls=rng.poisson(15 + 3 * comp, len(df)))


def test_recovery_costs_equal_the_t20_estimates(run):
    """Re-lookups (and hidden re-lookups) per episode are T20's rows for L0 and L1-L4 pooled; calls
    per episode use the same estimator on n_model_calls (T12's count)."""
    from analysis.study import descriptives as ds
    df, W = run
    d = _with_recovery_columns(df)
    got = pr.recovery_costs(d, W)
    assert set(got) == {"relookups", "relookups_prev_hidden", "calls"}
    t20 = ds.descriptive_table(d, W)[0].set_index(["scope", "policy", "r", "metric"])
    for key in ("relookups", "relookups_prev_hidden"):
        for pol, rlab in (("L0", ""), (ds.COMPACTED, ds.POOLED)):
            row = t20.loc[("all", pol, rlab, key)]
            assert got[key][pol] == pytest.approx(
                {"point": row["point"], "lo": row["ci_lo"], "hi": row["ci_hi"]}), (key, pol)
    calls = stats.boot_mean(pr._frame(d, W), "n_model_calls", C("L0"), W)
    assert got["calls"]["L0"]["point"] == pytest.approx(calls.point)
    assert got["calls"]["L1-L4"]["point"] > got["calls"]["L0"]["point"]
    assert pr.recovery_costs(df, W) == {}                     # columns absent: nothing claimed


def test_make_all_carries_the_recovery_costs(run, tmp_path):
    df, W = run
    facts = pr.make_all(_with_recovery_columns(df), W, tmp_path)
    assert set(facts["recovery"]) == {"relookups", "relookups_prev_hidden", "calls"}
    assert pr.make_all(df, W, tmp_path)["recovery"] == {}
    json.dumps(facts, allow_nan=False)


def test_recovery_costs_skip_conditions_that_are_not_paired(run):
    """A run without every (policy, r) (e.g. a partial evaluation): L1-L4 is left out, as T20
    leaves it out, instead of raising; L0 is still reported."""
    df, W = run
    d = _with_recovery_columns(df)
    d = d[~((d["policy"] == "L3") & (d["r"] == 0.5))]
    got = pr.recovery_costs(d, W)
    assert set(got["relookups"]) == {"L0"}
