"""analysis/study/confusion_sens.py: H3b confusion without payment and new-variant arguments
(fp4-35k.25, T25; post-hoc, descriptive), on synthetic data."""

import json

import numpy as np
import pandas as pd
import pytest

from analysis.study import confusion_sens as cs
from analysis.study import figures as fg
from analysis.study import hypotheses as hy
from analysis.study import stats
from tests.test_exclusions import SCANNED
from tests.test_numbers import NA, parse
from tests.test_secondary import make_sec_run

# make_run's leaf layout: L2's wrong leaf is k = 0, L3's is k = 1, others' k in 0..2;
# k = 3 is low-information. Leaf args: L2's and L3's wrong leaves are excluded arguments.
ARGS = {
    0: "payment_method_id",
    1: "new_item_ids[]",
    2: "flights[].flight_number",
    3: "payment_id",
    4: "zip",
}
RECORD_CONFUSED = {"airline_3_L3_r0.5_s1", "retail_12_L2_r0.3_s2"}


def make_conf_run(seed: int = 0):
    """make_sec_run plus the evaluator's confusion columns: every wrong high-information leaf of
    a matched write is a leaf confusion; two planted record confusions; `confused` as run_eval
    writes it (any leaf or record confusion)."""
    eps, lv = make_sec_run(seed)
    lv = lv.copy()
    lv["arg"] = lv["leaf_index"].map(ARGS)
    lv["leaf_confusion"] = lv["matched"] & ~lv["right_primary"] & ~lv["low_info"]
    lv["confusion_records"] = np.where(lv["leaf_confusion"], '["order:#W1"]', "")
    eps = eps.copy()
    ids = set(eps["episode_id"])
    assert RECORD_CONFUSED <= ids
    eps["n_leaf_confusions"] = (
        eps["episode_id"]
        .map(lv.groupby("episode_id")["leaf_confusion"].sum())
        .fillna(0)
        .astype(int)
    )
    eps["n_record_confusions"] = eps["episode_id"].isin(RECORD_CONFUSED).astype(int)
    eps["confused"] = ((eps["n_leaf_confusions"] > 0) | (eps["n_record_confusions"] > 0)).astype(
        int
    )
    return eps, lv


@pytest.fixture(scope="module")
def data():
    eps, lv = make_conf_run()
    df = fg.prepare(eps, lv)
    W = stats.weights(stats.tasks_by_domain(df), n_boot=300, seed=3)
    return df, lv, W


@pytest.fixture(scope="module")
def result(data):
    df, lv, W = data
    return cs.compute(df, lv, W)


# --- the per-episode indicator -------------------------------------------------------------------


def test_default_arguments_are_payment_and_new_variant():
    assert cs.ARGS == ("payment_id", "payment_method_id", "new_item_ids[]")


def test_confused_without_drops_only_the_excluded_leaves(data):
    df, lv, _ = data
    sens = cs.confused_without(df, lv)
    hi = lv[lv["leaf_confusion"]]
    kept = hi[~hi["arg"].isin(cs.ARGS)].groupby("episode_id").size()
    want = (df["episode_id"].map(kept).fillna(0).gt(0) | df["n_record_confusions"].gt(0)).astype(
        int
    )
    assert (sens.to_numpy() == want.to_numpy()).all()
    assert (sens <= df["confused"]).all()
    # L3's (k = 1) and L2's (k = 0) leaf confusions are all on excluded arguments
    for pol in ("L2", "L3"):
        m = (df["policy"] == pol).to_numpy() & ~df["episode_id"].isin(RECORD_CONFUSED).to_numpy()
        assert sens[m].sum() == 0 and df.loc[m, "confused"].sum() > 0


def test_confused_without_keeps_record_confusions(data):
    df, lv, _ = data
    sens = cs.confused_without(df, lv)
    m = df["episode_id"].isin(RECORD_CONFUSED).to_numpy()
    assert (sens[m] == 1).all()


def test_confused_without_with_no_arguments_is_the_primary(data):
    df, lv, _ = data
    assert (cs.confused_without(df, lv, args=()).to_numpy() == df["confused"].to_numpy()).all()


def test_confused_without_checks_leaves_against_episodes(data):
    df, lv, _ = data
    bad = lv.copy()
    i = bad.index[bad["leaf_confusion"]][0]
    bad.loc[i, "leaf_confusion"] = False
    with pytest.raises(ValueError, match="n_leaf_confusions"):
        cs.confused_without(df, bad)
    df2 = df.copy()
    df2.loc[df2.index[0], "confused"] = 1 - df2.loc[df2.index[0], "confused"]
    with pytest.raises(ValueError, match="confused"):
        cs.confused_without(df2, lv)


def test_confused_without_reads_csv_strings(data):
    df, lv, _ = data
    as_csv = lv.astype(
        {"leaf_confusion": str, "matched": str, "low_info": str, "right_primary": str}
    )
    assert (
        cs.confused_without(df, as_csv).to_numpy() == cs.confused_without(df, lv).to_numpy()
    ).all()


# --- argument counts -----------------------------------------------------------------------------


def test_arg_counts_flagged_over_wrong_by_seed(data):
    df, lv, _ = data
    t = cs.arg_counts(df, lv)
    seed_of = df.set_index("episode_id")["seed"]
    x = lv.assign(seed=lv["episode_id"].map(seed_of))
    wrong = x[x["matched"] & ~x["right_primary"] & ~x["low_info"]]
    for s in (1, 2):
        row = t[(t["arg"] == "new_item_ids[]") & (t["seed"] == str(s))].iloc[0]
        w = wrong[(wrong["arg"] == "new_item_ids[]") & (wrong["seed"] == s)]
        assert row["wrong"] == len(w) and row["flagged"] == int(w["leaf_confusion"].sum())
    tot = t[t["seed"] == "all"].set_index("arg")
    assert list(tot.index) == [*cs.ARGS, "other"]
    assert tot["flagged"].sum() == int(lv["leaf_confusion"].sum())


def test_share_of_confusion_leaves_on_excluded_arguments(data, result):
    _, lv, _ = data
    flagged = lv[lv["leaf_confusion"]]
    assert result["share"] == pytest.approx(flagged["arg"].isin(cs.ARGS).mean())
    assert result["n_flagged"] == len(flagged)
    assert result["n_flagged_excluded"] == int(flagged["arg"].isin(cs.ARGS).sum())


# --- the contrasts -------------------------------------------------------------------------------


def test_contrasts_are_hypotheses_evaluate_on_the_reduced_indicator(data, result):
    df, lv, W = data
    ev = hy.evaluate(df, W)
    ev2 = hy.evaluate(df.assign(confused=cs.confused_without(df, lv)), W)
    t = result["contrasts"].set_index("key")
    assert list(t.index) == ["B3", "B4", "B5"]
    for k in t.index:
        for tag, e in (("primary", ev), ("sens", ev2)):
            est = e.contrasts[k]
            assert t.loc[k, tag] == pytest.approx(est.point)
            assert t.loc[k, f"{tag}_lo"] == pytest.approx(est.lo)
            assert t.loc[k, f"{tag}_hi"] == pytest.approx(est.hi)
            assert t.loc[k, f"{tag}_p"] == pytest.approx(est.p)
    assert result["h3b_primary"] == ev.results["H3b"].verdict.value
    assert result["h3b_sens"] == ev2.results["H3b"].verdict.value


def test_compute_does_not_touch_the_table(data):
    df, lv, W = data
    before = df["confused"].copy()
    cs.compute(df, lv, W)
    assert (df["confused"] == before).all() and "confused_sens" not in df.columns


def test_compute_reuses_a_given_primary_evaluation(data, result):
    df, lv, W = data
    again = cs.compute(df, lv, W, hy.evaluate(df, W))
    pd.testing.assert_frame_equal(again["contrasts"], result["contrasts"])


def test_rates_by_policy_side_by_side(data, result):
    df, _, W = data
    t = result["rates"].set_index("policy")
    assert list(t.index) == ["L0", "L1", "L2", "L3", "L4"]
    pooled = stats.Cond("L3", hy.DEFAULT_RULES.rs)
    assert t.loc["L3", "primary"] == pytest.approx(stats.boot_mean(df, "confused", pooled, W).point)
    assert (t["sens"] <= t["primary"] + 1e-12).all()


def test_compute_without_leaves_is_skipped(data):
    df, _, W = data
    res = cs.compute(df, None, W)
    assert res["contrasts"] is None and "leaves" in res["skipped"]
    res = cs.compute(df.drop(columns="n_record_confusions"), data[1], W)
    assert res["contrasts"] is None and "n_record_confusions" in res["skipped"]["confusion"]


# --- outputs -------------------------------------------------------------------------------------


def test_write_table_is_labelled_post_hoc_with_a_construct_caveat(result, tmp_path):
    cs.write_table(result, tmp_path, label="Primary (A2 applied)")
    for ext in ("csv", "tex", "md"):
        assert (tmp_path / f"{cs.TABLE}.{ext}").exists()
    md = (tmp_path / f"{cs.TABLE}.md").read_text()
    assert "Post-hoc" in md and "Construct caveat" in md and "Primary (A2 applied)" in md
    assert "B4" in md and "payment_id" in md
    tex = (tmp_path / f"{cs.TABLE}.tex").read_text()
    assert r"\label{tab:T25_confusion_sensitivity}" in tex


def test_macros_names_and_values(result):
    m = cs.macros(result)
    for k in ("BThree", "BFour", "BFive"):
        assert m[f"ConfusionSens{k}"].value != NA
        assert m[f"ConfusionSens{k}CI"].value.startswith("[")
        assert m[f"ConfusionSens{k}P"].value != NA
        assert m[f"ConfusionSens{k}Primary"].value != NA
    assert m["ConfusionSensShare"].value != NA
    assert m["ConfusionSensStatement"].value != NA
    assert m["ConfusionSensPaymentIdFlagged"].value != NA
    assert "KeepAtwoConfusionSensBFour" in cs.macros(result, "KeepAtwo")


def test_macros_without_a_result_are_na():
    m = cs.macros(None)
    assert m["ConfusionSensBFour"].value == NA and m["ConfusionSensShare"].value == NA
    assert set(m) == set(cs.macros({"skipped": {"leaves": "x"}}))


def test_statement_is_descriptive(result):
    s = result["statement"]
    assert "descriptive" in s and "no verdict changes" in s


def test_status_for_scope_json(result):
    st = cs.status(result)
    json.dumps(st)
    assert st["arguments_excluded"] == list(cs.ARGS)
    assert st["post_hoc"] is True
    assert set(st["contrasts"]) == {"B3", "B4", "B5"}


# --- CLI -----------------------------------------------------------------------------------------


def test_cli_writes_t25_macros_scope_and_leaves_hypotheses_primary(tmp_path, capsys):
    from analysis.study.__main__ import main

    eps, lv = make_conf_run()
    run = tmp_path / "run"
    (run / "eval").mkdir(parents=True)
    eps.to_csv(run / "eval" / "episodes.csv", index=False)
    lv.to_csv(run / "eval" / "leaves.csv", index=False)
    x = tmp_path / "exclusions.json"
    x.write_text(json.dumps({"a2_scanned_seeds": SCANNED, "exclusions": []}))
    assert (
        main(["--run", str(run), "--n-boot", "60", "--exclusions", str(x), "--no-cache-cost"]) == 0
    )
    assert "confusion sensitivity (post hoc" in capsys.readouterr().out
    out = run / "analysis"
    assert (out / "tables" / f"{cs.TABLE}.csv").exists()
    scope = json.loads((out / "scope.json").read_text())
    assert scope["confusion_sensitivity"]["post_hoc"] is True
    m = parse((out / "numbers.tex").read_text())
    assert m["ConfusionSensBFour"] != NA
    h = json.loads((out / "hypotheses.json").read_text())
    t = pd.read_csv(out / "tables" / f"{cs.TABLE}.csv")
    b4 = t[(t["block"] == "contrast") & (t["key"] == "B4")].iloc[0]
    assert h["contrasts"]["B4"]["point"] == pytest.approx(b4["primary"])
    assert h["contrasts"]["B4"]["point"] != pytest.approx(b4["sens"])


def test_statement_tex_uses_latex_minus_and_percent():
    t = pd.DataFrame([{"key": "B4", "sens": -0.009, "primary": 0.016}])
    s = cs.statement(t, "inconclusive", "inconclusive", 0.62, tex=True)
    assert r"\ensuremath{-}0.9~pp" in s and r"62.0\%" in s and "+1.6~pp" in s
    assert "-0.9 pp" in cs.statement(t, "inconclusive", "inconclusive", 0.62)
