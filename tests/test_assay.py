"""analysis/study/assay.py: the share of L1-L4 decisions with a gold value not in view, reported
beside Π2 (PREREG A4 Change 3, fp4-35k.8), on synthetic data."""

import json

import numpy as np
import pandas as pd
import pytest

from analysis.study import assay
from analysis.study import figures as fg
from analysis.study import hypotheses as hy
from analysis.study import numbers as nb
from analysis.study import report as rp
from analysis.study import secondary as sec
from analysis.study import stats
from tests.test_numbers import NA, parse
from tests.test_secondary import _cli, make_sec_run

C = stats.Cond
COMPACTING = ("L1", "L2", "L3", "L4")


def make_assay_run(seed: int = 0):
    """make_sec_run plus leaves.csv value_in_context and episodes.csv n_pressure.

    Not in view: the high-information leaf 0 of gold write g of an L1-L4 episode when
    task + seed + g is divisible by 3, and leaf 1 of L1's writes at r = 0.3 (so a write can
    have two leaves out of view and must count once). The low-information leaf 3 is always out
    of view (must not count) and leaf 2 has an empty cell in airline L4 (no decision call: must
    not count). Under pressure: every write of L1 and L3, all but one of L2 and L4, none of L0
    (as run_eval counts it, independently of the view)."""
    eps, lv = make_sec_run(seed)
    meta = eps.set_index("episode_id")[["domain", "task", "seed", "policy", "r"]]
    j = lv.join(meta, on="episode_id")
    out = (((j["leaf_index"] == 0) & ((j["task"].astype(int) + j["seed"] + j["gold_index"]) % 3
                                      == 0))
           | ((j["leaf_index"] == 1) & (j["policy"] == "L1") & np.isclose(j["r"], 0.3))
           | (j["leaf_index"] == 3))
    out &= j["policy"] != "L0"
    vic = (~out).astype(object)
    vic[(j["leaf_index"] == 2) & (j["domain"] == "airline") & (j["policy"] == "L4")] = None
    lv = lv.copy()
    lv["value_in_context"] = vic.to_numpy()
    eps = eps.copy()
    n = eps["n_gold_writes"]
    eps["n_pressure"] = np.select([eps["policy"].isin(["L1", "L3"]),
                                   eps["policy"].isin(["L2", "L4"])], [n, n - 1], 0)
    return eps, lv


def _by_hand(eps, lv):
    """Per-episode (writes not in view, of them missing / wrong-argument / correct)."""
    hi = lv[~lv["low_info"].astype(bool)]
    off = hi[hi["value_in_context"].map(lambda v: v is False or str(v) == "False")]
    w = off[["episode_id", "gold_index", "write_label"]].drop_duplicates()
    n = w.groupby("episode_id").size()
    lab = {k: w[w["write_label"] == k].groupby("episode_id").size()
           for k in ("missing", "wrong-argument", "correct")}
    ids = eps["episode_id"]
    return (ids.map(n).fillna(0).to_numpy(),
            {k: ids.map(v).fillna(0).to_numpy() for k, v in lab.items()})


@pytest.fixture(scope="module")
def data():
    eps, lv = make_assay_run()
    df = fg.prepare(eps, lv)
    W = stats.weights(stats.tasks_by_domain(df), n_boot=300, seed=7)
    return df, lv, W


@pytest.fixture(scope="module")
def result(data, tmp_path_factory):
    df, lv, W = data
    return assay.run(df, lv, W, tmp_path_factory.mktemp("tabs"), label="Primary (A2 applied).")


def _row(t, scope="all", policies="L1-L4", r="pooled"):
    hit = t[(t["scope"] == scope) & (t["policies"] == policies) & (t["r"].astype(str) == r)]
    assert len(hit) == 1, (scope, policies, r)
    return hit.iloc[0]


def _compacting(d, policies=COMPACTING, r=None):
    m = d["policy"].isin(policies)
    if r is not None:
        m &= np.isclose(d["r"], r)
    return d[m]


# --- per-episode columns -------------------------------------------------------------------------

def test_prepare_counts_each_write_with_a_high_info_value_out_of_view_once(data):
    df, lv, _ = data
    d, skipped = assay.prepare(df, lv)
    assert skipped is None
    n, lab = _by_hand(df, lv)
    assert (d["n_not_in_view"].to_numpy() == n).all()
    assert (d["n_niv_missing"].to_numpy() == lab["missing"]).all()
    assert (d["n_niv_wrong"].to_numpy() == lab["wrong-argument"]).all()
    assert (d["n_niv_correct"].to_numpy() == lab["correct"]).all()
    assert (d["n_niv_missing"] + d["n_niv_wrong"] + d["n_niv_correct"]
            == d["n_not_in_view"]).all()
    # L0 never; the low-information leaf 3 alone never; at most one per write
    assert (d.loc[d["policy"] == "L0", "n_not_in_view"] == 0).all()
    assert (d["n_not_in_view"] <= d["n_gold_writes"]).all()
    # L1 at r = 0.3 has leaves 0 and 1 out of view: every write counts, once
    l1 = d[(d["policy"] == "L1") & np.isclose(d["r"], 0.3)]
    assert (l1["n_not_in_view"] == l1["n_gold_writes"]).all()
    assert d["n_not_in_view"].sum() > 0


def test_prepare_reads_csv_booleans_and_empty_cells(data, tmp_path):
    df, lv, _ = data
    lv.to_csv(tmp_path / "leaves.csv", index=False)
    back = pd.read_csv(tmp_path / "leaves.csv")
    a, _ = assay.prepare(df, lv)
    b, _ = assay.prepare(df, back)
    assert (a["n_not_in_view"].to_numpy() == b["n_not_in_view"].to_numpy()).all()


def test_prepare_skips_without_its_columns(data):
    df, lv, _ = data
    d, why = assay.prepare(df, None)
    assert why == "no eval/leaves.csv" and "n_not_in_view" not in d
    _, why = assay.prepare(df, lv.drop(columns=["value_in_context"]))
    assert why == "leaves.csv lacks value_in_context"
    _, why = assay.prepare(df.drop(columns=["n_pressure"]), lv)
    assert why == "episodes.csv lacks n_pressure"
    res = assay.compute(df, None, stats.weights(stats.tasks_by_domain(df), n_boot=20, seed=1))
    assert res["table"] is None and res["skipped"] == "no eval/leaves.csv"


# --- the table -----------------------------------------------------------------------------------

def test_table_layout(data, result):
    df, _, _ = data
    t = result["table"]
    rs = [f"{r:g}" for r in fg.r_values(df)]
    want = []
    for scope in ("all", "airline", "retail"):
        want += [(scope, "L1-L4", "pooled")] + [(scope, "L1-L4", r) for r in rs]
        want += [(scope, p, "pooled") for p in COMPACTING]
    assert list(zip(t["scope"], t["policies"], t["r"].astype(str))) == want
    assert set(t["seeds"]) == {"1,2"}
    assert list(t.columns) == assay.COLUMNS


def test_pooled_row_is_a_ratio_of_sums_over_l1_l4(data, result):
    df, lv, W = data
    row = _row(result["table"])
    d = _compacting(df)
    n, lab = _by_hand(d, lv)
    assert row["n_episodes"] == len(d)
    assert row["n_gold_writes"] == d["n_gold_writes"].sum()
    assert row["n_pressure"] == d["n_pressure"].sum()
    assert row["n_not_in_view"] == n.sum()
    assert row["niv_point"] == pytest.approx(n.sum() / d["n_gold_writes"].sum())
    assert row["pressure_point"] == pytest.approx(d["n_pressure"].sum() / d["n_gold_writes"].sum())
    for k, col in (("missing", "missing"), ("wrong-argument", "wrong"), ("correct", "correct")):
        assert row[f"n_niv_{col}"] == lab[k].sum()
        assert row[f"{col}_point"] == pytest.approx(lab[k].sum() / n.sum())
    assert row["missing_point"] + row["wrong_point"] + row["correct_point"] == pytest.approx(1)
    for k in ("pressure", "niv", "missing", "wrong", "correct"):
        assert row[f"{k}_lo"] <= row[f"{k}_point"] <= row[f"{k}_hi"]
    assert row["niv_point"] < row["pressure_point"]      # the two readings of "pressure" differ


def test_pressure_column_equals_hypotheses_pi2(data, result):
    df, _, W = data
    ev = hy.evaluate(df, W)
    pi2 = ev.contrasts["pi2"]
    row = _row(result["table"])
    assert row["pressure_point"] == pi2.point
    assert (row["pressure_lo"], row["pressure_hi"]) == pytest.approx((pi2.lo, pi2.hi))


def test_ci_uses_the_shared_w_and_each_domains_columns(data, result):
    df, lv, W = data
    d, _ = assay.prepare(df, lv)
    for scope in ("all", "airline"):
        sub, Ws = (d, W) if scope == "all" else (d[d["domain"] == scope], W.subset([scope]))
        conds = [C(p, tuple(fg.r_values(df))) for p in COMPACTING]
        num = stats.boot_means(sub, "n_not_in_view", conds, Ws)
        den = stats.boot_means(sub, "n_gold_writes", conds, Ws)
        b = sum(num[1:], num[0]) / sum(den[1:], den[0])
        row = _row(result["table"], scope=scope)
        assert row["niv_point"] == pytest.approx(b.point)
        assert (row["niv_lo"], row["niv_hi"]) == pytest.approx(b.ci())


def test_per_r_and_per_policy_rows(data, result):
    df, lv, _ = data
    t = result["table"]
    for r in fg.r_values(df):
        d = _compacting(df, r=r)
        n, _ = _by_hand(d, lv)
        row = _row(t, r=f"{r:g}")
        assert row["niv_point"] == pytest.approx(n.sum() / d["n_gold_writes"].sum())
        assert row["n_episodes"] == len(d)
    for p in COMPACTING:
        d = _compacting(df, policies=(p,))
        n, _ = _by_hand(d, lv)
        row = _row(t, policies=p)
        assert row["niv_point"] == pytest.approx(n.sum() / d["n_gold_writes"].sum())
        assert row["pressure_point"] == pytest.approx(d["n_pressure"].sum()
                                                      / d["n_gold_writes"].sum())
    # L1 at r = 0.3 has every write out of view
    l1 = _compacting(df, policies=("L1",))
    assert _row(t, policies="L1")["niv_point"] > _row(t, policies="L2")["niv_point"]
    assert _row(t, policies="L1")["n_gold_writes"] == l1["n_gold_writes"].sum()


def test_table_files_and_caption_disclose_d31(data, result, tmp_path):
    assay.write_table(result["table"], tmp_path, label="Primary (A2 applied).")
    names = {p.name for p in tmp_path.iterdir()}
    assert {f"{assay.TABLE}.{x}" for x in ("csv", "tex", "md")} <= names
    assert assay.TABLE == "T18_not_in_view"
    md = (tmp_path / f"{assay.TABLE}.md").read_text()
    assert "even when the value is still visible" in md and "D31" in md
    assert "does not show assay sensitivity" in md
    assert "Primary (A2 applied)" in md
    back = pd.read_csv(tmp_path / f"{assay.TABLE}.csv")
    assert len(back) == len(result["table"])


def test_an_incomplete_seed_is_left_out(data):
    df, lv, W = data
    drop = df[(df["seed"] == 2) & (df["policy"] == "L4") & (df["domain"] == "retail")]
    d = df.drop(drop.index[:1])
    t = assay.compute(d, lv, W)["table"]
    assert _row(t)["seeds"] == "1"
    assert _row(t, policies="L1")["seeds"] == "1,2"


# --- macros and report ---------------------------------------------------------------------------

def test_macros(result):
    full, empty = assay.macros(result), assay.macros(None)
    assert list(full) == list(empty)
    assert all(m.value == NA for m in empty.values())
    nb.merge(nb.evaluation_numbers(None), sec.macros(None), full)      # no clash
    m = parse(nb.render(full))
    t = result["table"]
    row = _row(t)
    assert m["NotInViewShare"] == nb.pct(row["niv_point"])
    assert m["NotInViewShareCI"] == nb.ci(row["niv_lo"], row["niv_hi"], nb.pct)
    assert m["NotInViewMissing"] == nb.pct(row["missing_point"])
    assert m["NotInViewWrong"] == nb.pct(row["wrong_point"])
    assert m["NotInViewCorrect"] == nb.pct(row["correct_point"])
    assert m["NotInViewCorrectCI"] == nb.ci(row["correct_lo"], row["correct_hi"], nb.pct)
    assert m["NotInViewPressure"] == nb.pct(row["pressure_point"])
    assert m["NotInViewWrites"] == nb.count(row["n_not_in_view"])
    assert m["NotInViewDecisions"] == nb.count(row["n_gold_writes"])
    assert m["NotInViewShareAirline"] == nb.pct(_row(t, scope="airline")["niv_point"])
    assert m["NotInViewShareRetailCI"] == nb.ci(_row(t, scope="retail")["niv_lo"],
                                                _row(t, scope="retail")["niv_hi"], nb.pct)
    assert m["NotInViewShareRZeroPointThree"] == nb.pct(_row(t, r="0.3")["niv_point"])
    assert m["NotInViewShareLOne"] == nb.pct(_row(t, policies="L1")["niv_point"])
    assert m["NotInViewSeeds"] == "1, 2"


def test_report_facts_add_rows_and_the_d31_sentence(result):
    facts = {"secondary": sec.report_facts(None)}
    assay.add_report_facts(facts, result)
    page = rp.secondary_page(facts)
    assert page is not None
    head, bullets, rows = page
    assert any("D31" in b and "does not show assay sensitivity" in b for b in bullets)
    assert any(r[0].startswith("A4 Value not in view") for r in rows)
    assert any("missing" in r[1] for r in rows)
    for s in [*bullets, *(x for r in rows for x in r)]:
        rp.ascii_safe(s).encode("cp1252")
    # appended to the §8 rows when they exist; nothing added when the analysis was skipped
    base = {"secondary": {"rows": [["x", "y", "1", "", ""]], "skipped": []}}
    assay.add_report_facts(base, result)
    assert base["secondary"]["rows"][0] == ["x", "y", "1", "", ""]
    assert len(base["secondary"]["rows"]) == 1 + len(assay.report_facts(result)["rows"])
    none = {"secondary": None}
    assay.add_report_facts(none, {"table": None, "skipped": "no eval/leaves.csv"})
    assert none["secondary"] is None
    json.dumps(facts, allow_nan=False)


# --- CLI -----------------------------------------------------------------------------------------

def test_cli_writes_t18_in_both_variants(tmp_path, capsys):
    eps, lv = make_assay_run()
    assert _cli(tmp_path, eps, lv) == 0
    assert _cli(tmp_path, eps, lv, "--keep-a2", "--compare-with",
                str(tmp_path / "run" / "analysis")) == 0
    capsys.readouterr()
    prim, sens = tmp_path / "run" / "analysis", tmp_path / "run" / "analysis-keepA2"
    tp, ts = (pd.read_csv(o / "tables" / f"{assay.TABLE}.csv") for o in (prim, sens))
    # the A2 block (retail 40, seed 2) is out of the primary only: its 12 L1-L4 episodes
    assert _row(ts)["n_episodes"] - _row(tp)["n_episodes"] == 12
    assert "Sensitivity: A2 blocks kept" in (sens / "tables" / f"{assay.TABLE}.md").read_text()
    mp, ms = (parse((o / "numbers.tex").read_text()) for o in (prim, sens))
    for name in ("NotInViewShare", "NotInViewMissing", "NotInViewShareAirlineCI"):
        assert mp[name] != NA and ms["KeepAtwo" + name] != NA
    assert mp["NotInViewShare"] == nb.pct(_row(tp)["niv_point"])
    # the primary Π2 macro and the table's pressure column agree
    assert mp["PiTwoPoint"] == nb.pct(_row(tp)["pressure_point"])
    facts = json.loads((prim / "presentation.json").read_text())
    assert any(r[0].startswith("A4 Value not in view") for r in facts["secondary"]["rows"])
    assert any("D31" in b for b in facts["secondary"]["bullets"])


def test_cli_without_value_in_context_skips_and_leaves_macros_na(tmp_path, capsys):
    eps, lv = make_assay_run()
    assert _cli(tmp_path, eps, lv.drop(columns=["value_in_context"])) == 0
    assert "skip A4 value not in view: leaves.csv lacks value_in_context" in \
        capsys.readouterr().out
    out = tmp_path / "run" / "analysis"
    assert not (out / "tables" / f"{assay.TABLE}.csv").exists()
    assert parse((out / "numbers.tex").read_text())["NotInViewShare"] == NA
