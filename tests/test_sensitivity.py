"""analysis/study/sensitivity.py: PREREG A4 Change 3, task success without retail tasks 20, 21,
36, 37 and 100 (the τ² modify_pending_order_items bug, fp4-35k.10), on synthetic data."""

import json

import numpy as np
import pandas as pd
import pytest

from analysis.study import figures as fg
from analysis.study import hypotheses as hy
from analysis.study import sensitivity as sens
from analysis.study import stats
from tests.test_exclusions import SCANNED
from tests.test_numbers import NA, parse
from tests.test_secondary import make_sec_run

# make_run's retail tasks are 12, 40, 57, 88: two of them become bug tasks.
RENAME = {"57": "21", "88": "100"}


def _rename(eps, lv):
    eps, lv = eps.copy(), lv.copy()
    old = eps["episode_id"].copy()
    retail = eps["domain"] == "retail"
    eps.loc[retail, "task"] = eps.loc[retail, "task"].astype(str).replace(RENAME)
    for a, b in RENAME.items():
        eps["episode_id"] = eps["episode_id"].str.replace(
            f"retail_{a}_", f"retail_{b}_", regex=False
        )
    ids = dict(zip(old, eps["episode_id"]))
    lv["episode_id"] = lv["episode_id"].map(ids)
    return eps, lv


def make_bug_run(seed: int = 0):
    """make_sec_run with bug tasks retail 21 and 100, the evaluator's termination and
    n_extra_writes columns, and two planted bug episodes (all correct, no extra write, normal
    end, success 0) plus three near misses that must not count."""
    eps, lv = _rename(*make_sec_run(seed))
    eps["termination"] = "user_stop"
    eps["n_extra_writes"] = 0
    eps["success"] = (eps["n_correct"] == eps["n_gold_writes"]).astype(int)  # no stray fails

    def at(task, pol, r, s):
        m = (eps.domain == "retail") & (eps.task == task) & (eps.policy == pol) & (eps.seed == s)
        m &= eps.r.isna() if r is None else np.isclose(eps.r.fillna(-1), r)
        assert m.sum() == 1
        return m

    def all_correct(m):
        eps.loc[m, "n_correct"] = eps.loc[m, "n_gold_writes"]
        eps.loc[m, ["n_wrong_argument", "n_missing"]] = 0

    for task, pol, r, s in [("21", "L0", None, 1), ("100", "L2", 0.5, 2)]:  # bug episodes
        m = at(task, pol, r, s)
        all_correct(m)
        eps.loc[m, "success"] = 0
    m = at("21", "L1", 0.3, 1)  # ended at the step cap: τ² gives 0 anyway
    all_correct(m)
    eps.loc[m, ["success", "termination"]] = [0, "max_steps"]
    m = at("100", "L3", 0.7, 1)  # an extra write
    all_correct(m)
    eps.loc[m, ["success", "n_extra_writes"]] = [0, 1]
    m = at("40", "L0", None, 2)  # not a bug task
    all_correct(m)
    eps.loc[m, "success"] = 0
    return eps, lv


PLANTED = {"retail_21_L0_s1", "retail_100_L2_r0.5_s2"}


@pytest.fixture(scope="module")
def data():
    eps, lv = make_bug_run()
    df = fg.prepare(eps, lv)
    W = stats.weights(stats.tasks_by_domain(df), n_boot=400, seed=5)
    return df, W


@pytest.fixture(scope="module")
def result(data):
    df, W = data
    return sens.compute(df, W)


# --- bug episodes --------------------------------------------------------------------------------


def test_bug_episodes_are_all_correct_no_extra_write_normal_end_and_failed(data):
    df, _ = data
    got = sens.bug_episodes(df)
    assert set(got["episode_id"]) == PLANTED
    assert list(got.columns[:5]) == ["episode_id", "domain", "task", "seed", "policy"]


def test_bug_episodes_counts_agent_stop_as_a_normal_end(data):
    df, _ = data
    d = df.copy()
    d.loc[d.episode_id == "retail_21_L0_s1", "termination"] = "agent_stop"
    assert "retail_21_L0_s1" in set(sens.bug_episodes(d)["episode_id"])


def test_bug_episodes_needs_the_evaluator_columns(data):
    df, _ = data
    assert sens.bug_episodes(df.drop(columns=["n_extra_writes"])) is None


def test_default_tasks_are_the_five_multi_item_modify_tasks():
    assert sens.DOMAIN == "retail"
    assert sens.TASKS == ("20", "21", "36", "37", "100")


# --- the reduced table and weights ---------------------------------------------------------------


def test_without_tasks_keeps_w_paired_and_both_seeds_complete(data):
    df, W = data
    d2, W2 = sens.without_tasks(df, W)
    assert not ((d2.domain == "retail") & d2.task.isin(sens.TASKS)).any()
    assert len(d2) == len(df) - 2 * 2 * 13
    assert W2.key == W.key and W2.matrix is W.matrix  # same replicates: paired
    assert W2.expected is None and W.expected is None
    conds = fg.conditions(d2)
    assert stats.complete_seeds(d2, conds, W2.excluded, W2.expected) == [1, 2]


def test_without_tasks_shrinks_the_expected_task_set(data):
    df, W = data
    We = stats.BootWeights(
        W.matrix, W.tasks, W.seed, W.n_boot, W.excluded, frozenset((d, str(t)) for d, t in W.tasks)
    )
    _, W2 = sens.without_tasks(df, We)
    assert W2.expected == We.expected - {("retail", "21"), ("retail", "100")}


def test_success_without_tasks_is_the_same_w_on_the_other_clusters(data):
    df, W = data
    d2, W2 = sens.without_tasks(df, W)
    b = stats.boot_mean(d2, "success", stats.Cond("L2", 0.5), W2)
    rows = df[(df.policy == "L2") & np.isclose(df.r.fillna(-1), 0.5)]
    keep = ~((rows.domain == "retail") & rows.task.isin(sens.TASKS))
    assert b.point == pytest.approx(rows.loc[keep, "success"].mean())
    num = np.zeros(len(W.tasks))
    den = np.zeros(len(W.tasks))
    for d, t, y in zip(rows.domain[keep], rows.task[keep], rows.success[keep]):
        num[W.index[(d, t)]] += y
        den[W.index[(d, t)]] += 1
    np.testing.assert_allclose(b.dist, (W.matrix @ num) / (W.matrix @ den))


# --- success by condition ------------------------------------------------------------------------


def test_success_rows_put_primary_and_sensitivity_side_by_side(data, result):
    df, W = data
    t = result["success"]
    assert len(t) == 13
    assert list(t["policy"])[:1] == ["L0"] and t["r"].isna().sum() == 1
    d2, W2 = sens.without_tasks(df, W)
    for _, row in t.iterrows():
        c = stats.Cond("L0") if row["policy"] == "L0" else stats.Cond(row["policy"], row["r"])
        p = stats.boot_mean(df, "success", c, W)
        s = stats.boot_mean(d2, "success", c, W2)
        assert row["success_primary"] == pytest.approx(p.point)
        assert row["success_sens"] == pytest.approx(s.point)
        assert (row["success_primary_lo"], row["success_primary_hi"]) == pytest.approx(p.ci())
        assert (row["success_sens_lo"], row["success_sens_hi"]) == pytest.approx(s.ci())
        assert row["change"] == pytest.approx(s.point - p.point)
        tp = stats.boot_ratio(df, "agent_tokens", "success", c, W).point
        assert row["tps_primary"] == pytest.approx(tp)
        assert row["seeds"] == "1,2"
        assert row["n_episodes_primary"] - row["n_episodes_sens"] == 4


# --- success-based statistics the verdicts read --------------------------------------------------


def test_ratio_rows_are_the_cost_ratios_and_their_rule_arms(data, result):
    df, W = data
    t = result["ratios"].set_index("key")
    assert list(t.index) == ["rho", "rho4", "kappa"]
    assert list(t["hypothesis"]) == ["H1a", "H4", "H4"]
    assert list(t["arm"]) == ["cost", "cost", "disconfirm_cost"]
    ev = hy.evaluate(df, W)
    ev2 = hy.evaluate(*sens.without_tasks(df, W))
    for k in t.index:
        assert t.loc[k, "primary"] == pytest.approx(ev.contrasts[k].point, nan_ok=True)
        assert t.loc[k, "primary_hi"] == pytest.approx(ev.contrasts[k].hi, nan_ok=True)
        assert t.loc[k, "sens"] == pytest.approx(ev2.contrasts[k].point, nan_ok=True)
        assert t.loc[k, "sens_lo"] == pytest.approx(ev2.contrasts[k].lo, nan_ok=True)
        h, arm = t.loc[k, "hypothesis"], t.loc[k, "arm"]
        assert t.loc[k, "arm_primary"] == ev.results[h].arms[arm]
        assert t.loc[k, "arm_sens"] == ev2.results[h].arms[arm]
        assert t.loc[k, "crosses"] == (ev.results[h].arms[arm] != ev2.results[h].arms[arm])


def test_compute_reuses_a_given_primary_evaluation(data):
    df, W = data
    ev = hy.evaluate(df, W)
    a = sens.compute(df, W, ev=ev)["ratios"]
    b = sens.compute(df, W)["ratios"]
    pd.testing.assert_frame_equal(a, b)


def test_compute_without_hypothesis_columns_skips_the_ratios(data):
    df, W = data
    res = sens.compute(df.drop(columns=["n_pressure"]), W)
    assert res["ratios"] is None and "ratios" in res["skipped"]
    assert len(res["success"]) == 13


# --- the descriptive statement -------------------------------------------------------------------


def _ratios(crosses=()):
    rows = []
    for key, h, arm, p, s in [
        ("rho", "H1a", "cost", 1.04, 1.05),
        ("rho4", "H4", "cost", 0.93, 0.89),
        ("kappa", "H4", "disconfirm_cost", 0.98, 0.97),
    ]:
        x = key in crosses
        rows.append(
            {
                "key": key,
                "hypothesis": h,
                "arm": arm,
                "primary": p,
                "sens": s,
                "arm_primary": False,
                "arm_sens": x,
                "crosses": x,
            }
        )
    return pd.DataFrame(rows)


def _success(change=0.013):
    return pd.DataFrame({"policy": ["L0", "L2"], "r": [np.nan, 0.5], "change": [change, -0.004]})


def test_verdict_text_without_a_crossing():
    s = sens.verdict_text(_ratios(), _success())
    assert s.startswith("no success-based threshold is crossed")
    assert "1.3 pp" in s and "rho 1.05 (primary 1.04)" in s and "kappa 0.97" in s


def test_verdict_text_names_each_crossing_and_keeps_the_verdicts():
    s = sens.verdict_text(_ratios(crosses=("rho4",)), _success())
    assert "H4 cost arm would hold" in s and "rho4 0.89 (primary 0.93)" in s
    assert "descriptive only" in s and "no verdict changes" in s
    assert "H1a" not in s


def test_verdict_text_tex_uses_greek_letters():
    s = sens.verdict_text(_ratios(), _success(), tex=True)
    assert r"$\rho$ 1.05" in s and r"$\rho_4$" in s and r"$\kappa$" in s
    assert "rho4" not in s


def test_verdict_text_without_ratios_reports_success_only():
    s = sens.verdict_text(None, _success())
    assert "cost ratios not run" in s and "1.3 pp" in s


# --- outputs -------------------------------------------------------------------------------------


def test_write_table_writes_three_formats(result, tmp_path):
    sens.write_table(result, tmp_path, label="Primary (A2 applied).")
    for ext in ("csv", "tex", "md"):
        assert (tmp_path / f"{sens.TABLE}.{ext}").exists()
    md = (tmp_path / f"{sens.TABLE}.md").read_text()
    assert "Primary (A2 applied)" in md and "20, 21, 36, 37 and 100" in md
    raw = pd.read_csv(tmp_path / f"{sens.TABLE}.csv")
    assert set(raw["block"]) == {"success", "ratio"}


def test_macros_names_and_values(result):
    m = sens.macros(result)
    assert m["TauBugEpisodes"].value == "2"
    assert m["TauBugEpisodesSeedOne"].value == "1" and m["TauBugEpisodesSeedTwo"].value == "1"
    assert m["SuccessSensitivityVerdict"].value == sens.verdict_text(
        result["ratios"], result["success"], tex=True
    )
    assert m["SuccessSensTasks"].value == "20, 21, 36, 37 and 100"
    for k in (
        "SuccessSensRhoPoint",
        "SuccessSensRhoFourPoint",
        "SuccessSensKappaPoint",
        "SuccessSensMaxChange",
    ):
        assert m[k].value != NA
    assert set(sens.macros(result, prefix="KeepAtwo")) == {"KeepAtwo" + k for k in m}


def test_macros_without_a_result_are_na():
    m = sens.macros(None)
    assert m["TauBugEpisodes"].value == NA and m["SuccessSensitivityVerdict"].value == NA
    assert m["SuccessSensTasks"].value == "20, 21, 36, 37 and 100"


def test_status_for_scope_json(result):
    st = sens.status(result)
    assert st["tasks_excluded"] == [
        "retail 20",
        "retail 21",
        "retail 36",
        "retail 37",
        "retail 100",
    ]
    assert st["bug_episodes"] == {"1": 1, "2": 1, "total": 2}
    assert sorted(st["bug_episode_ids"]) == sorted(PLANTED)
    assert st["crossings"] == [] or all(isinstance(x, str) for x in st["crossings"])
    json.dumps(st, allow_nan=False)


# --- CLI -----------------------------------------------------------------------------------------


def _cli(tmp_path, eps, lv, *extra):
    from analysis.study.__main__ import main

    run = tmp_path / "run"
    if not run.exists():
        (run / "eval").mkdir(parents=True)
        eps.to_csv(run / "eval" / "episodes.csv", index=False)
        lv.to_csv(run / "eval" / "leaves.csv", index=False)
    x = tmp_path / "exclusions.json"
    block = {
        "domain": "retail",
        "task": "21",
        "seed": 2,
        "scope": "block",
        "rule": "A2",
        "reason": "test",
        "date": "2026-11-27",
    }
    x.write_text(json.dumps({"a2_scanned_seeds": SCANNED, "exclusions": [block]}))
    return main(["--run", str(run), "--n-boot", "60", "--exclusions", str(x), *extra])


def test_cli_writes_the_table_macros_and_scope_in_both_variants(tmp_path, capsys):
    eps, lv = make_bug_run()
    assert _cli(tmp_path, eps, lv) == 0
    assert _cli(tmp_path, eps, lv, "--keep-a2") == 0
    printed = capsys.readouterr().out
    assert "success sensitivity (PREREG A4)" in printed
    prim, keep = tmp_path / "run" / "analysis", tmp_path / "run" / "analysis-keepA2"
    for out in (prim, keep):
        assert (out / "tables" / f"{sens.TABLE}.csv").exists()
        scope = json.loads((out / "scope.json").read_text())
        assert scope["success_sensitivity"]["bug_episodes"]["total"] == 2
    mp, mk = (parse((o / "numbers.tex").read_text()) for o in (prim, keep))
    assert mp["TauBugEpisodes"] == "2" and mk["KeepAtwoTauBugEpisodes"] == "2"
    assert mp["SuccessSensitivityVerdict"] != NA
    assert "TauBugEpisodes" not in mk
