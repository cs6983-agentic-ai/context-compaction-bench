"""analysis/study/secondary.py: PREREG §8 items 1 (H2 matched-only), 2 (H2 own-trace label),
4 (re-fetch framing) and 5 (accuracy contrasts in the dependence subset), on synthetic data."""

import json

import numpy as np
import pandas as pd
import pytest

from analysis.study import figures as fg
from analysis.study import hypotheses as hy
from analysis.study import numbers as nb
from analysis.study import report as rp
from analysis.study import secondary as sec
from analysis.study import stats
from tests.test_exclusions import SCANNED
from tests.test_figures import make_run
from tests.test_numbers import NA, parse

HI_STRATA = {"record-only": "rec", "dialogue": "dia"}


def _own_label(policy, prov_l0, leaf_index):
    """The run's own label: L3 hears less of the dialogue (leaf 1 becomes record-only), L2
    sees fewer records (leaf 0 becomes dialogue); other policies agree with L0."""
    if policy == "L3" and leaf_index == 1:
        return "record-only"
    if policy == "L2" and leaf_index == 0:
        return "dialogue"
    return prov_l0


def make_sec_run(seed: int = 0):
    """make_run plus every column the §8 analyses read: leaves.csv matched, right_matched,
    provenance (own), dependence_l0; episodes.csv n_/wrong_{rec,dia}[_own] as run_eval counts
    them. Dependence: leaf 0 (record-only, high-info) of gold write g in (task, seed) when
    task + seed + g is even, and the derived leaf 4 of the same writes (it puts no extra write
    in the subset, but must not count in the §8.4 share); the low-information leaf 3 is always
    flagged (must not count)."""
    eps, lv = make_run(seed)
    lv = lv.copy()
    meta = eps.set_index("episode_id")[["domain", "task", "seed", "policy"]]
    lv = lv.join(meta, on="episode_id")
    lv["matched"] = lv["write_label"] != "missing"
    lv["right_matched"] = lv["right_primary"].where(lv["matched"], None)
    lv["provenance"] = [_own_label(p, q, k) for p, q, k in
                        zip(lv["policy"], lv["provenance_l0"], lv["leaf_index"])]
    lv["dependence_l0"] = [(k in (0, 4) and (int(t) + s + g) % 2 == 0) or k == 3
                           for k, t, s, g in zip(lv["leaf_index"], lv["task"], lv["seed"],
                                                 lv["gold_index"])]
    hi = lv[~lv["low_info"]]
    eps = eps.copy()
    for suf, label in (("rec", "record-only"), ("dia", "dialogue")):
        for col, src in ((suf, "provenance_l0"), (f"{suf}_own", "provenance")):
            part = hi[hi[src] == label]
            eps[f"n_{col}"] = eps["episode_id"].map(part.groupby("episode_id").size()) \
                .fillna(0).astype(int)
            eps[f"wrong_{col}"] = eps["episode_id"].map(
                (~part["right_primary"]).groupby(part["episode_id"]).sum()).fillna(0).astype(int)
    eps["n_pressure"] = 0          # every hypotheses.Columns column: hypotheses.json is written
    lv = lv.drop(columns=["domain", "task", "seed", "policy"])
    # as pandas reads the CSV: right_matched has empty cells
    return eps, lv


@pytest.fixture(scope="module")
def data():
    eps, lv = make_sec_run()
    df = fg.prepare(eps, lv)
    W = stats.weights(stats.tasks_by_domain(df), n_boot=300, seed=7)
    return df, lv, W


@pytest.fixture(scope="module")
def result(data, tmp_path_factory):
    df, lv, W = data
    return sec.run(df, lv, W, tmp_path_factory.mktemp("tabs"), label="Primary (A2 applied).")


def _rows(df, policy, r=None):
    m = df["policy"] == policy
    if r is not None:
        m &= np.isclose(df["r"], r) if not isinstance(r, tuple) else df["r"].isin(r)
    return df[m]


# --- per-episode columns -----------------------------------------------------------------------

def test_prepare_matched_only_drops_missing_writes_low_info_and_derived(data):
    df, lv, _ = data
    d, skipped = sec.prepare(df, lv)
    assert skipped == {}
    # by hand from the leaves: matched, high-information, L0-run stratum
    ok = lv[lv["matched"] & ~lv["low_info"]]
    for label, suf in HI_STRATA.items():
        part = ok[ok["provenance_l0"] == label]
        n = part.groupby("episode_id").size()
        w = (~part["right_matched"].astype(bool)).groupby(part["episode_id"]).sum()
        got = d.set_index("episode_id")
        assert (got[f"n_{suf}_matched"] == n.reindex(got.index).fillna(0)).all()
        assert (got[f"wrong_{suf}_matched"] == w.reindex(got.index).fillna(0)).all()
    # an episode whose every write is missing has no matched leaf
    all_missing = d[d["n_missing"] == d["n_gold_writes"]]
    assert len(all_missing) and (all_missing[["n_rec_matched", "n_dia_matched"]] == 0).all().all()
    # matched-only never has more leaves than primary scoring
    assert (d["n_rec_matched"] <= d["n_rec"]).all() and (d["n_dia_matched"] <= d["n_dia"]).all()


def test_prepare_dependence_writes_and_leaves(data):
    df, lv, _ = data
    d, _ = sec.prepare(df, lv)
    # leaves 0 and 4 (high-info; 4 is derived) put a write in the subset; 3 is low-information
    hi = lv[~lv["low_info"]]
    dep = hi[hi["dependence_l0"]]
    assert set(dep["leaf_index"]) == {0, 4}
    assert set(dep.loc[dep["provenance_l0"] == "derived", "leaf_index"]) == {4}
    writes = dep[["episode_id", "gold_index", "write_label"]].drop_duplicates()
    got = d.set_index("episode_id")
    n = writes.groupby("episode_id").size().reindex(got.index).fillna(0)
    c = (writes["write_label"] == "correct").groupby(writes["episode_id"]).sum() \
        .reindex(got.index).fillna(0)
    assert (got["n_dep_writes"] == n).all()
    assert np.allclose(got["acc_dep"], np.where(n > 0, c / n.clip(lower=1), 0.0))
    assert (got["has_dep"] == (n > 0)).all()
    assert 0 < got["has_dep"].mean() < 1          # some episodes have no dependence write
    # §8.4 counts: derived leaves (PREREG §3) are dropped from both sums
    nd = hi[hi["provenance_l0"] != "derived"]
    assert len(nd) < len(hi)
    assert (got["n_hi_leaves"] == nd.groupby("episode_id").size().reindex(got.index)).all()
    assert (got["n_dep_leaves"] == n).all()       # one non-derived dependence leaf per write


def test_prepare_reads_csv_booleans_and_empty_cells(data, tmp_path):
    df, lv, _ = data
    lv.to_csv(tmp_path / "leaves.csv", index=False)
    back = pd.read_csv(tmp_path / "leaves.csv")
    assert back["right_matched"].isna().any()      # missing writes: empty cell
    a, _ = sec.prepare(df, lv)
    b, _ = sec.prepare(df, back)
    pd.testing.assert_frame_equal(a, b)
    bad = back.assign(matched="maybe")
    with pytest.raises(ValueError, match="matched"):
        sec.prepare(df, bad)


def test_prepare_skips_what_its_columns_do_not_allow(data):
    df, lv, _ = data
    d, sk = sec.prepare(df, None)
    assert set(sk) == {"matched_only", "refetch", "dependence"}
    d, sk = sec.prepare(df.drop(columns=["n_rec_own"]), lv.drop(columns=["dependence_l0"]))
    assert set(sk) == {"own_trace", "matched_only", "refetch", "dependence"}
    assert "dependence_l0" in sk["refetch"] and "n_rec_own" in sk["own_trace"]


# --- §8 items 1 and 2: H2 sensitivity ----------------------------------------------------------

def _manual_h2(d, wr, nr, wd, nd, r):
    def rate(p, w, n):
        x = _rows(d, p, r)
        return x[w].sum() / x[n].sum()
    e_rec = rate("L2", wr, nr) - rate("L3", wr, nr)
    e_dia = rate("L3", wd, nd) - rate("L2", wd, nd)
    return {"e_rec": e_rec, "e_dia": e_dia, "I": (e_rec + e_dia) / 2}


def test_h2_table_layout_and_estimates(data, result):
    df, lv, W = data
    t = result["h2"]
    d, _ = sec.prepare(df, lv)
    rs = fg.r_values(df)
    assert set(t["item"]) == {"7.3", "8.1", "8.2"}
    assert set(t["scope"]) == {"all", "airline", "retail"}
    assert set(t["r"]) == {"pooled", "0.3", "0.5", "0.7"}
    assert len(t) == 3 * 3 * 4 * 3                 # variants × scopes × r × statistics
    assert (t.loc[t["item"] != "7.3", "kind"] == "sensitivity").all()
    assert t["note"].str.contains("no verdict").all()
    for key, item, label, kind, cols in sec.H2_VARIANTS:
        for r, rl in ((rs, "pooled"), (0.5, "0.5")):
            want = _manual_h2(d, *cols, r)
            got = t[(t["item"] == item) & (t["scope"] == "all") & (t["r"] == rl)] \
                .set_index("statistic")
            for s in sec.H2_STATS:
                assert got.loc[s, "point"] == pytest.approx(want[s])
                assert got.loc[s, "ci_lo"] <= got.loc[s, "point"] <= got.loc[s, "ci_hi"]
                assert 0 < got.loc[s, "p"] <= 1
                assert got.loc[s, "seeds"] == "1,2"
    # the variants differ from the primary (they are not the same analysis)
    pooled = t[(t["scope"] == "all") & (t["r"] == "pooled") & (t["statistic"] == "I")] \
        .set_index("item")["point"]
    assert len(set(np.round(pooled, 9))) == 3
    # leaf counts: matched-only has fewer leaves than primary
    n = t[(t["scope"] == "all") & (t["r"] == "pooled") & (t["statistic"] == "I")] \
        .set_index("item")
    assert n.loc["8.1", "n_leaves_rec"] < n.loc["7.3", "n_leaves_rec"]


def test_h2_primary_reference_equals_hypotheses_evaluate(data, result):
    """The reference row reads the same columns as hypotheses.json (e_rec, e_dia, I = A9)."""
    df, _, W = data
    ev = hy.evaluate(df, W)
    t = result["h2"]
    got = t[(t["item"] == "7.3") & (t["scope"] == "all") & (t["r"] == "pooled")] \
        .set_index("statistic")
    for s, key in (("e_rec", "e_rec"), ("e_dia", "e_dia"), ("I", "A9")):
        e = ev.contrasts[key]
        assert (got.loc[s, "point"], got.loc[s, "ci_lo"], got.loc[s, "ci_hi"]) == \
            pytest.approx((e.point, e.lo, e.hi))


def test_h2_per_domain_uses_that_domains_bootstrap(data, result):
    df, lv, W = data
    d, _ = sec.prepare(df, lv)
    t = result["h2"]
    row = t[(t["item"] == "8.2") & (t["scope"] == "airline") & (t["r"] == "pooled")
            & (t["statistic"] == "I")].iloc[0]
    air = d[d["domain"] == "airline"]
    assert row["point"] == pytest.approx(_manual_h2(air, *sec.H2_VARIANTS[2][4],
                                                    fg.r_values(df))["I"])
    Wa = W.subset(["airline"])
    conds = [stats.Cond("L2", fg.r_values(df)), stats.Cond("L3", fg.r_values(df))]
    m, s_ = stats.boot_means(air, "wrong_rec_own", conds, Wa, den="n_rec_own")
    md, sd = stats.boot_means(air, "wrong_dia_own", conds, Wa, den="n_dia_own")
    want = ((m - s_) + (sd - md)) * 0.5
    assert (row["ci_lo"], row["ci_hi"]) == pytest.approx(want.ci())


# --- §8 item 4: re-fetch framing ----------------------------------------------------------------

def test_refetch_share_is_a_ratio_of_sums_over_l0(data, result):
    df, lv, W = data
    d, _ = sec.prepare(df, lv)
    t = result["refetch"].set_index("scope")
    l0 = d[d["policy"] == "L0"]
    assert t.loc["all", "point"] == pytest.approx(l0["n_dep_leaves"].sum()
                                                  / l0["n_hi_leaves"].sum())
    # by hand from the leaves: L0 runs, high-information, not derived
    raw = lv[lv["episode_id"].isin(l0["episode_id"]) & ~lv["low_info"]]
    nd = raw[raw["provenance_l0"] != "derived"]
    assert t.loc["all", "point"] == pytest.approx(nd["dependence_l0"].mean())
    assert t.loc["all", "n_hi_leaves"] == len(nd)
    assert t.loc["all", "n_dep_leaves"] == nd["dependence_l0"].sum()
    assert t.loc["all", "point"] != pytest.approx(raw["dependence_l0"].mean())  # derived out
    assert t.loc["all", "n_episodes"] == len(l0)
    assert t.loc["all", "ci_lo"] <= t.loc["all", "point"] <= t.loc["all", "ci_hi"]
    assert t.loc["all", "framing"] == sec.framing(t.loc["all", "point"])
    assert t.loc["airline", "framing"] == ""       # per domain: descriptive only
    assert t.loc["retail", "point"] == pytest.approx(
        l0.loc[l0.domain == "retail", "n_dep_leaves"].sum()
        / l0.loc[l0.domain == "retail", "n_hi_leaves"].sum())


@pytest.mark.parametrize("share, framing", [
    (0.0, "cost of recovering compacted state"), (0.0499, "cost of recovering compacted state"),
    (0.05, "lost memory"), (0.32, "lost memory"), (float("nan"), "undetermined"),
    (None, "undetermined")])
def test_framing_rule_is_strictly_below_five_percent(share, framing):
    assert sec.framing(share) == framing


def test_refetch_framing_flips_when_l0_rarely_depends(data, tmp_path):
    df, lv, W = data
    few = lv.assign(dependence_l0=False)
    res = sec.run(df, few, W, tmp_path)
    row = res["refetch"].set_index("scope").loc["all"]
    assert row["point"] == 0 and row["framing"] == "cost of recovering compacted state"
    # and the dependence-subset contrasts have no episode to use: NaN, not a crash
    dep = res["dependence"]
    assert dep["n_episodes"].fillna(0).eq(0).all() and dep["point"].isna().all()


# --- §8 item 5: dependence subset ---------------------------------------------------------------

def test_dependence_table_layout_and_estimates(data, result):
    df, lv, W = data
    d, _ = sec.prepare(df, lv)
    t = result["dependence"]
    allt = t[t["scope"] == "all"]
    assert list(allt["id"]) == ["A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8", "A8", "A8",
                                "A8", "E1", "E2", "Pi1"]
    assert list(allt.loc[allt["id"] == "A8", "r"]) == ["pooled", "0.3", "0.5", "0.7"]

    def acc(p, r=None):
        x = _rows(d, p, r)
        return x["acc_dep"].sum() / x["has_dep"].sum()

    row = allt.set_index(["id", "r"])
    assert row.loc[("A2", "0.5"), "point"] == pytest.approx(acc("L3", 0.5) - acc("L2", 0.5))
    assert row.loc[("E1", "0.5"), "point"] == row.loc[("A2", "0.5"), "point"]
    assert row.loc[("Pi1", "0.3"), "point"] == pytest.approx(acc("L0") - acc("L1", 0.3))
    rs = fg.r_values(df)
    singles = [acc(p, rs) for p in ("L1", "L2", "L3")]
    assert row.loc[("A8", "pooled"), "point"] == pytest.approx(acc("L4", rs) - max(singles))
    assert row.loc[("E2", "pooled"), "point"] == pytest.approx(-row.loc[("A8", "pooled"),
                                                                        "point"])
    four = [acc(p, 0.3) for p in fg.POLICIES]
    assert row.loc[("A4", "0.3"), "point"] == pytest.approx(max(four) - min(four))
    assert row.loc[("A4", "0.3"), "test"] == "range test"
    # E rows carry one-sided margin and TOST p; the others no TOST p
    assert allt.loc[allt["id"].isin(["E1", "E2"]), "p_tost"].notna().all()
    assert allt.loc[~allt["id"].isin(["E1", "E2"]), "p_tost"].isna().all()
    assert ((allt["ci_lo"] <= allt["point"]) & (allt["point"] <= allt["ci_hi"])).all()
    # counts: episodes with a dependence write, among the contrast's conditions
    a2 = d[d["policy"].isin(["L2", "L3"]) & np.isclose(d["r"], 0.5)]
    assert row.loc[("A2", "0.5"), "n_episodes"] == a2["has_dep"].sum()
    assert row.loc[("A2", "0.5"), "n_dep_writes"] == a2["n_dep_writes"].sum()


def test_dependence_contrast_matches_stats_with_the_shared_w(data, result):
    """Same W, same paired bootstrap: the CI is stats.contrast's on the restricted metric."""
    df, lv, W = data
    d, _ = sec.prepare(df, lv)
    b = stats.contrast(d, "acc_dep", stats.Cond("L3", 0.3), stats.Cond("L2", 0.3), W,
                       den="has_dep")
    row = result["dependence"].set_index(["scope", "id"]).loc[("all", "A1")]
    assert (row["ci_lo"], row["ci_hi"]) == pytest.approx(b.ci())
    assert row["p"] == pytest.approx(b.p_two_sided())


# --- seeds, exclusions and both variants -------------------------------------------------------

def test_a_contrast_uses_only_seeds_where_its_conditions_are_complete(data, tmp_path):
    df, lv, W = data
    gone = (df["seed"] == 2) & (df["policy"] == "L4")
    res = sec.run(df[~gone], lv, W, tmp_path)
    dep = res["dependence"].set_index(["scope", "id", "r"])
    assert dep.loc[("all", "A2", "0.5"), "seeds"] == "1,2"           # L2, L3 complete in both
    assert dep.loc[("all", "A8", "pooled"), "seeds"] == "1"          # needs L4
    assert set(res["h2"]["seeds"]) == {"1,2"}
    gone = df["policy"] == "L4"                                      # a cut cell (PREREG §9.4)
    res = sec.run(df[~gone], lv, W, tmp_path)
    dep = res["dependence"].set_index(["scope", "id", "r"])
    assert dep.loc[("all", "A8", "pooled"), "note"] == "not run"
    assert pd.isna(dep.loc[("all", "A8", "pooled"), "point"])
    m = parse(nb.render(sec.macros(res)))
    assert m["DepAEightPoint"] == NA and m["DepATwoPoint"] != NA


A2_BLOCK = {"domain": "retail", "task": "40", "rule": "A2", "scope": "block", "seed": 2,
            "reason": "first user message ###STOP###", "date": "2026-11-26"}


def _cli(tmp_path, eps, lv, *extra, entries=(A2_BLOCK,)):
    from analysis.study.__main__ import main
    run = tmp_path / "run"
    if not run.exists():
        (run / "eval").mkdir(parents=True)
        eps.to_csv(run / "eval" / "episodes.csv", index=False)
        lv.to_csv(run / "eval" / "leaves.csv", index=False)
    x = tmp_path / "exclusions.json"
    x.write_text(json.dumps({"a2_scanned_seeds": SCANNED, "exclusions": list(entries)}))
    return main(["--run", str(run), "--n-boot", "60", "--exclusions", str(x), *extra])


def test_cli_writes_t14_t16_in_both_variants_and_respects_a2(tmp_path, capsys):
    eps, lv = make_sec_run()
    assert _cli(tmp_path, eps, lv) == 0
    assert _cli(tmp_path, eps, lv, "--keep-a2", "--compare-with",
                str(tmp_path / "run" / "analysis")) == 0
    capsys.readouterr()
    prim, sens = tmp_path / "run" / "analysis", tmp_path / "run" / "analysis-keepA2"
    for out in (prim, sens):
        names = {p.name for p in (out / "tables").iterdir()}
        for t in ("T14_h2_sensitivity", "T15_refetch_framing", "T16_dependence_subset",
                  "T16b_dependence_no_l0_miss"):
            assert {f"{t}.csv", f"{t}.tex", f"{t}.md"} <= names
        scope = json.loads((out / "scope.json").read_text())
        assert scope["secondary"]["T16_dependence_subset"]["rows"] > 0
        assert all(not v["skipped"] for v in scope["secondary"].values())
    # the A2 block (retail 40, seed 2: 13 episodes, one L0) is out of the primary only
    rp_, rs_ = (pd.read_csv(o / "tables" / "T15_refetch_framing.csv").set_index("scope")
                for o in (prim, sens))
    assert rs_.loc["all", "n_episodes"] - rp_.loc["all", "n_episodes"] == 1
    blk = eps[(eps.domain == "retail") & (eps.task == "40") & (eps.seed == 2)]
    hi = lv[lv.episode_id.isin(blk.loc[blk.policy == "L0", "episode_id"]) & ~lv.low_info
            & (lv.provenance_l0 != "derived")]
    assert rs_.loc["all", "n_hi_leaves"] - rp_.loc["all", "n_hi_leaves"] == len(hi)
    hp, hs = (pd.read_csv(o / "tables" / "T14_h2_sensitivity.csv") for o in (prim, sens))
    key = (hp["scope"] == "all") & (hp["r"] == "pooled") & (hp["statistic"] == "I")
    assert (hs.loc[key, "n_leaves_rec"].to_numpy() >= hp.loc[key, "n_leaves_rec"].to_numpy()).all()
    assert (hs.loc[key, "n_leaves_rec"].to_numpy() > hp.loc[key, "n_leaves_rec"].to_numpy()).any()
    # captions name the variant
    assert "Sensitivity: A2 blocks kept" in (sens / "tables" / "T16_dependence_subset.md").read_text()
    assert "Primary (A2 applied)" in (prim / "tables" / "T14_h2_sensitivity.md").read_text()
    # numbers.tex: the same macros, prefixed in the sensitivity
    mp, ms = (parse((o / "numbers.tex").read_text()) for o in (prim, sens))
    for name in ("HTwoMatchedIPoint", "HTwoOwnERecRZeroPointFiveCI", "RefetchSharePoint",
                 "RefetchFraming", "DepATwoPoint", "DepEOnePTost", "DepPiOneSeeds",
                 "DepAEightRZeroPointThreeHi", "RefetchShareRetailPoint",
                 "DependenceShareNoLZeroMissPoint", "DepNoLZeroMissPiOneCI"):
        assert mp[name] != NA and ms["KeepAtwo" + name] != NA
    assert mp["DepATwoSeeds"] == "1, 2"
    # report page
    facts = json.loads((prim / "presentation.json").read_text())
    assert facts["secondary"]["rows"] and facts["secondary"]["skipped"] == []
    for s in rp.all_text(facts):
        rp.ascii_safe(s).encode("cp1252")


def test_cli_drops_an_incomplete_seed_from_the_secondary_tables(tmp_path, capsys):
    eps, lv = make_sec_run()
    s3 = eps[(eps.seed == 1) & eps.policy.isin(["L0", "L2", "L3"])].copy()
    s3["seed"] = 3
    old = s3["episode_id"]
    s3["episode_id"] = old.str.replace(r"_s1$", "_s3", regex=True)
    l3 = lv[lv.episode_id.isin(old)].copy()
    l3["episode_id"] = l3["episode_id"].str.replace(r"_s1$", "_s3", regex=True)
    assert _cli(tmp_path, pd.concat([eps, s3]), pd.concat([lv, l3]), entries=()) == 0
    assert "seed 3 excluded (incomplete)" in capsys.readouterr().out
    out = tmp_path / "run" / "analysis" / "tables"
    for t in ("T14_h2_sensitivity", "T15_refetch_framing", "T16_dependence_subset"):
        seeds = set(pd.read_csv(out / f"{t}.csv", dtype={"seeds": str})["seeds"].dropna())
        assert seeds == {"1,2"}, t


def test_cli_without_the_new_columns_skips_and_leaves_macros_na(tmp_path, capsys):
    from tests.test_figures import _write_run
    from analysis.study.__main__ import main
    run = _write_run(tmp_path)
    assert main(["--run", str(run), "--n-boot", "60"]) == 0
    printed = capsys.readouterr().out
    assert "skip PREREG §8 matched_only: leaves.csv lacks matched, right_matched" in printed
    assert "skip PREREG §8 own_trace: episodes.csv lacks" in printed
    names = {p.name for p in (run / "analysis" / "tables").iterdir()}
    assert not any(n.startswith(("T14", "T15", "T16")) for n in names)
    m = parse((run / "analysis" / "numbers.tex").read_text())
    assert m["HTwoMatchedIPoint"] == m["RefetchFraming"] == m["DepATwoPoint"] == NA
    assert m["RefetchThreshold"] == "5.0"
    facts = json.loads((run / "analysis" / "presentation.json").read_text())
    assert rp.secondary_page(facts) is None


# --- macros and report -------------------------------------------------------------------------

def test_macro_names_do_not_depend_on_the_data(result):
    full, empty = sec.macros(result), sec.macros(None)
    assert list(full) == list(empty)
    assert all(m.value == NA for k, m in empty.items() if k != "RefetchThreshold")
    nb.merge(nb.evaluation_numbers(None), full)        # no clash with the result macros
    m = parse(nb.render(full))
    row = result["h2"].set_index(["item", "scope", "r", "statistic"]).loc[
        ("8.1", "all", "pooled", "I")]
    assert m["HTwoMatchedIPoint"] == nb.pct(row["point"])
    assert m["HTwoMatchedICI"] == nb.ci(row["ci_lo"], row["ci_hi"], nb.pct)
    assert m["HTwoMatchedIPRaw"] == nb.pval(row["p"])
    assert m["HTwoMatchedISeeds"] == "1, 2"
    assert m["RefetchFraming"] in sec.FRAMING.values()


def test_report_page(result, tmp_path):
    facts = sec.report_facts(result)
    labels = [r[0] for r in facts["rows"]]
    assert any(x.startswith("§8.1 H2 matched-only") for x in labels)
    assert any(x.startswith("§8.2 H2 own-trace") for x in labels)
    assert "§8.4 Re-fetch framing" in labels and "§8.5 Dependence subset" in labels
    head, bullets, rows = rp.secondary_page({"secondary": facts})
    assert head == "Secondary analyses (PREREG §8)" and "no verdict" in bullets[0]
    assert len(rows) == len(facts["rows"])


def test_report_pdf_gets_one_more_page(result, tmp_path):
    from tests.test_report import _pages
    from analysis.study import present as pr
    from tests.test_present import VERDICTS
    eps, lv = make_sec_run()
    df = fg.prepare(eps, lv)
    W = stats.weights(stats.tasks_by_domain(df), n_boot=100, seed=5)
    figs = tmp_path / "figs"
    facts = pr.make_all(df, W, figs, t1=fg.contrast_table(df, W), verdicts=VERDICTS,
                        planned=(1, 2))
    base = _pages(rp.build(tmp_path / "a.pdf", figs, facts).read_bytes())
    with_sec = {**facts, "secondary": sec.report_facts(result)}
    assert _pages(rp.build(tmp_path / "b.pdf", figs, with_sec).read_bytes()) >= base + 1
    assert rp.build(tmp_path / "c.pdf", figs, with_sec).read_bytes() == \
        (tmp_path / "b.pdf").read_bytes()


# --- §8.5 subset without the writes L0 missed (fp4-35k.28, review R3-3) -------------------------

@pytest.fixture(scope="module")
def missed(data):
    """data with the L0 run of retail 57 (both seeds) missing gold write 0, a dependence write
    in seed 1: the synthetic L0 runs make every dependence write, and the variant must differ
    from the full subset."""
    df, lv, W = data
    meta = df.set_index("episode_id")["policy"]
    l0 = lv["episode_id"].map(meta).eq("L0") & lv["gold_index"].eq(0) \
        & lv["episode_id"].str.startswith("retail_57_")
    return df, lv.assign(write_label=lv["write_label"].where(~l0, "missing")), W


@pytest.fixture(scope="module")
def missed_result(missed):
    df, lv, W = missed
    return sec.compute(df, lv, W)


def _l0_missed(df, lv):
    """{(domain, task, seed, gold_index): the L0 run's write is missing}, by hand."""
    meta = df.set_index("episode_id")[["domain", "task", "seed", "policy"]]
    x = lv.join(meta, on="episode_id", how="inner")
    x = x[x["policy"] == "L0"]
    return {(d, t, int(s), int(g)): lab == "missing" for d, t, s, g, lab in
            zip(x["domain"], x["task"], x["seed"], x["gold_index"], x["write_label"])}


def _keep(df, lv):
    """Per leaf: the L0 run of its (task, seed) made this gold write (False if L0 missed it or
    is absent)."""
    miss = _l0_missed(df, lv)
    meta = df.set_index("episode_id")[["domain", "task", "seed"]]
    x = lv.join(meta, on="episode_id", how="inner")
    return x, np.array([miss.get((d, t, int(s), int(g)), True) is False for d, t, s, g in
                        zip(x["domain"], x["task"], x["seed"], x["gold_index"])])


def test_prepare_no_l0_miss_drops_the_writes_l0_missed_for_every_condition(missed):
    df, lv, _ = missed
    d, _ = sec.prepare(df, lv)
    x, keep = _keep(df, lv)
    hi = ~x["low_info"].to_numpy()
    dep = x["dependence_l0"].to_numpy().astype(bool)
    got = d.set_index("episode_id")
    # §8.5 variant: dependence writes whose L0-run write is not missing
    w = x[hi & dep & keep][["episode_id", "gold_index", "write_label"]].drop_duplicates()
    n = w.groupby("episode_id").size().reindex(got.index).fillna(0)
    c = (w["write_label"] == "correct").groupby(w["episode_id"]).sum() \
        .reindex(got.index).fillna(0)
    assert (got["n_dep_writes_nomiss"] == n).all()
    assert (got["has_dep_nomiss"] == (n > 0)).all()
    assert np.allclose(got["acc_dep_nomiss"], np.where(n > 0, c / n.clip(lower=1), 0.0))
    # a strict, non-empty part of the subset: some dependence writes are L0 misses, some not
    assert 0 < got["n_dep_writes_nomiss"].sum() < got["n_dep_writes"].sum()
    assert (got["n_dep_writes_nomiss"] <= got["n_dep_writes"]).all()
    # the L0 episodes in the variant have no missing write in it (selected on L0's outcome)
    l0 = got[got["policy"] == "L0"]
    assert (l0["n_dep_writes_nomiss"] > 0).any()
    # §8.4 variant: leaves of those writes out of both sums (high-info, not derived)
    nd = hi & (x["provenance_l0"] != "derived").to_numpy()
    nh = x[nd & keep].groupby("episode_id").size().reindex(got.index).fillna(0)
    nd_dep = x[nd & keep & dep].groupby("episode_id").size().reindex(got.index).fillna(0)
    assert (got["n_hi_leaves_nomiss"] == nh).all()
    assert (got["n_dep_leaves_nomiss"] == nd_dep).all()
    assert (got["n_hi_leaves_nomiss"] <= got["n_hi_leaves"]).all()
    assert got["n_hi_leaves_nomiss"].sum() < got["n_hi_leaves"].sum()


def test_t16_rows_do_not_change_and_t16b_has_the_variant(missed, missed_result):
    df, lv, W = missed
    result = missed_result
    d, _ = sec.prepare(df, lv)
    # T16 is the same table as before the variant existed: its own columns only
    plain = d.drop(columns=[c for c in d.columns if c.endswith("_nomiss")])
    pd.testing.assert_frame_equal(result["dependence"], sec.dependence_table(plain, W))
    t = result["dependence_no_l0_miss"]
    share = t[t["id"] == "share"].set_index("scope")
    assert list(share.index) == ["all", "airline", "retail"]
    l0 = d[d["policy"] == "L0"]
    assert share.loc["all", "point"] == pytest.approx(l0["n_dep_leaves_nomiss"].sum()
                                                      / l0["n_hi_leaves_nomiss"].sum())
    assert share.loc["all", "n_hi_leaves"] == l0["n_hi_leaves_nomiss"].sum()
    assert share.loc["all", "n_dep_leaves"] == l0["n_dep_leaves_nomiss"].sum()
    assert share.loc["all", "n_episodes"] == len(l0)
    assert share.loc["all", "framing"] == sec.framing(share.loc["all", "point"])
    assert share.loc["all", "ci_lo"] <= share.loc["all", "point"] <= share.loc["all", "ci_hi"]
    # the contrasts: T16's rows on the variant's accuracy
    allt = t[(t["scope"] == "all") & (t["id"] != "share")]
    assert list(allt["id"]) == list(result["dependence"].query("scope == 'all'")["id"])

    def acc(p, r=None):
        x = _rows(d, p, r)
        return x["acc_dep_nomiss"].sum() / x["has_dep_nomiss"].sum()

    pi1 = allt.set_index("id").loc["Pi1"]
    assert pi1["point"] == pytest.approx(acc("L0") - acc("L1", 0.3))
    b = stats.contrast(d, "acc_dep_nomiss", stats.Cond("L0"), stats.Cond("L1", 0.3), W,
                       den="has_dep_nomiss")
    ok = ~np.isnan(b.dist)
    assert pi1["n_boot_defined"] == ok.sum() and pi1["n_boot"] == W.n_boot
    assert (pi1["ci_lo"], pi1["ci_hi"]) == pytest.approx(stats.percentile_ci(b.dist[ok]))
    assert pi1["p"] == pytest.approx(stats.p_two_sided(b.dist[ok]))
    used = d[(d["policy"] == "L0") | ((d["policy"] == "L1") & np.isclose(d["r"], 0.3))]
    assert pi1["n_episodes"] == used["has_dep_nomiss"].sum()
    assert pi1["n_dep_writes"] == used["n_dep_writes_nomiss"].sum()
    assert (t["variant"] == sec.NO_L0_MISS).all()


def test_t16_caption_says_it_is_selected_on_l0s_outcome(missed_result, tmp_path):
    result = missed_result
    sec.write_tables(result, tmp_path, label="Primary (A2 applied).")
    t16 = (tmp_path / "T16_dependence_subset.md").read_text()
    assert "selected on the L0 run's own outcome" in t16
    assert "not an effect of compaction" in t16
    for ext in ("csv", "tex", "md"):
        assert (tmp_path / f"T16b_dependence_no_l0_miss.{ext}").exists()
    t16b = (tmp_path / "T16b_dependence_no_l0_miss.md").read_text()
    assert "L0 missed" in t16b and "Primary (A2 applied)." in t16b
    assert "T16b_dependence_no_l0_miss" in sec.status(result)
    assert sec.status(result)["T16b_dependence_no_l0_miss"]["rows"] > 0


def test_no_l0_miss_macros_and_the_framing_macro_is_t15s(missed, missed_result):
    result = missed_result
    m = parse(nb.render(sec.macros(result)))
    t = result["dependence_no_l0_miss"]
    share = t[(t["id"] == "share") & (t["scope"] == "all")].iloc[0]
    assert m["DependenceShareNoLZeroMissPoint"] == nb.pct(share["point"])
    assert m["DependenceShareNoLZeroMissCI"] == nb.ci(share["ci_lo"], share["ci_hi"], nb.pct)
    assert m["DependenceLeavesNoLZeroMiss"] == nb.count(share["n_hi_leaves"])
    assert m["DependenceSubsetLeavesNoLZeroMiss"] == nb.count(share["n_dep_leaves"])
    assert m["DependenceFramingNoLZeroMiss"] == share["framing"]
    t15 = result["refetch"].set_index("scope").loc["all"]
    assert m["DependenceSubsetLeavesLZeroMissed"] == \
        nb.count(t15["n_dep_leaves"] - share["n_dep_leaves"]) != nb.count(0)
    pi1 = t[(t["id"] == "Pi1") & (t["scope"] == "all")].iloc[0]
    assert m["DepNoLZeroMissPiOnePoint"] == nb.pct(pi1["point"])
    assert m["DepNoLZeroMissPiOneEpisodes"] == nb.count(pi1["n_episodes"])
    assert m["DepNoLZeroMissPiOneWrites"] == nb.count(pi1["n_dep_writes"])
    assert m["DepNoLZeroMissPiOneReplicates"] == nb.count(pi1["n_boot_defined"])
    # \RefetchFraming stays T15's (the preregistered rule), whatever the variant says
    df, lv, W = missed
    flipped = sec.compute(df, lv.assign(write_label="missing"), W)
    mf = parse(nb.render(sec.macros(flipped)))
    assert mf["RefetchFraming"] == m["RefetchFraming"] == \
        result["refetch"].set_index("scope").loc["all", "framing"]
    assert mf["DependenceShareNoLZeroMissPoint"] == NA          # no write L0 made: not run
    # the report page names the selection and gives the variant
    facts = sec.report_facts(result)
    assert any("selected on the L0 run's own outcome" in b for b in facts["bullets"])
    assert any(r[0].startswith("§8.5 variant") for r in facts["rows"])


def test_t16b_ci_uses_the_defined_replicates_and_t16_does_not():
    """A replicate that draws no task with a subset write for a condition is NaN: T16b's CI and
    p use the others (and say how many); the shared machinery (T16) gives no CI."""
    W = stats.weights({"airline": ["0", "3"]}, n_boot=50, seed=1)
    dist = np.linspace(-0.2, 0.4, 50)
    dist[:7] = np.nan
    b = stats.Boot(0.1, dist, W.key)
    assert np.isnan(b.ci()).all() and np.isnan(b.p_two_sided())
    d, p, p_tost, k = sec._defined(b, "two-sided", b.p_two_sided(), np.nan)
    assert k == 43 and d.ci() == pytest.approx(stats.percentile_ci(dist[7:]))
    assert p == pytest.approx(stats.p_two_sided(dist[7:])) and np.isnan(p_tost)
    m = f"one-sided margin, H0: δ ≥ +{sec.MARGIN * 100:g} pp"
    _, p, p_tost, _ = sec._defined(b, m, np.nan, np.nan)
    assert p == pytest.approx(stats.p_margin_upper(dist[7:], sec.MARGIN))
    assert p_tost == pytest.approx(stats.tost_p(dist[7:], sec.MARGIN))
    _, p, _, _ = sec._defined(b, "range test", np.nan, np.nan)
    assert np.isnan(p)                                   # needs every candidate's replicates
    full = stats.Boot(0.1, np.linspace(-0.2, 0.4, 50), W.key)
    same, p, _, k = sec._defined(full, "two-sided", 0.5, np.nan)
    assert same is full and p == 0.5 and k == 50          # all defined: untouched
