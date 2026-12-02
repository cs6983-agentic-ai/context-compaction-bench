"""analysis/study/annotation_sens.py: the D59 sensitivity with adjudicated human leaf labels
(fp4-35k.47), on synthetic runs and synthetic keys (no real label, no real key)."""

import json

import numpy as np
import pandas as pd
import pytest

from analysis.annotate import annotate as an
from analysis.study import annotation_sens as asn
from analysis.study import figures as fg
from analysis.study import hypotheses as hy
from analysis.study import secondary as sec
from analysis.study import stats
from tests.test_exclusions import SCANNED
from tests.test_numbers import NA, parse
from tests.test_secondary import make_sec_run

INSTR = {"record-only": "tool", "dialogue": "both", "derived": "derived"}


def make_ann_run(seed: int = 0):
    """make_sec_run plus what leaves.csv carries for the join: domain, task, the instruction
    label (record-only -> tool, dialogue -> both, derived -> derived; the L0 label of the same
    (domain, task, seed, gold, leaf), so it is constant over conditions within a seed) and
    instruction_user_fuzzy; episodes.csv n_dependence / wrong_dependence."""
    eps, lv = make_sec_run(seed)
    meta = eps.set_index("episode_id")[["domain", "task", "seed", "policy"]]
    x = lv.join(meta, on="episode_id")
    l0 = x[x["policy"] == "L0"].set_index(["domain", "task", "seed", "gold_index", "leaf_index"])[
        "provenance_l0"
    ]
    lv = lv.copy()
    lv["domain"], lv["task"] = x["domain"].to_numpy(), x["task"].to_numpy()
    # one instruction label per leaf (seed 1's L0 label), as the labeler is run-independent
    first = l0.groupby(level=[0, 1, 3, 4]).first()
    k2 = pd.MultiIndex.from_frame(x[["domain", "task", "gold_index", "leaf_index"]])
    lv["instruction_label"] = first.reindex(k2).map(INSTR).to_numpy()
    lv["instruction_user_fuzzy"] = False
    hi = lv[~lv["low_info"].astype(bool)]
    dep = hi[hi["dependence_l0"].astype(bool)]
    eps = eps.copy()
    eps["n_dependence"] = (
        eps["episode_id"].map(dep.groupby("episode_id").size()).fillna(0).astype(int)
    )
    eps["wrong_dependence"] = (
        eps["episode_id"]
        .map((~dep["right_primary"]).groupby(dep["episode_id"]).sum())
        .fillna(0)
        .astype(int)
    )
    return eps, lv


def human_from(lv, flips=None, para=None):
    """A human_labels frame over every distinct high-information leaf (labeler = instruction
    label); flips: {(domain, task, gold, leaf): human label}; para: keys humans call
    paraphrase."""
    u = lv.drop_duplicates(asn.KEY)
    u = u[~u["low_info"].astype(bool)].reset_index(drop=True)
    flips, para = flips or {}, para or set()
    keys = list(zip(u["domain"], u["task"], u["gold_index"], u["leaf_index"]))
    return pd.DataFrame(
        {
            "item_id": [f"L{i:03d}" for i in range(len(u))],
            "domain": u["domain"],
            "task": u["task"].astype(str),
            "gold_index": u["gold_index"],
            "tool": "w",
            "leaf_index": u["leaf_index"],
            "leaf": "x",
            "value": "v",
            "stratum": "tool-preload",
            "labeler_label": u["instruction_label"],
            "labeler_paraphrase": "no",
            "human_label": [flips.get(k, lab) for k, lab in zip(keys, u["instruction_label"])],
            "human_paraphrase": ["yes" if k in para else "no" for k in keys],
        }
    )


@pytest.fixture(scope="module")
def data():
    eps, lv = make_ann_run()
    df = fg.prepare(eps, lv)
    W = stats.weights(stats.tasks_by_domain(df), n_boot=200, seed=7)
    return df, lv, W


def _typed(h):
    p = h.copy()
    p["human_paraphrase"] = p["human_paraphrase"] == "yes"
    p["labeler_paraphrase"] = p["labeler_paraphrase"] == "yes"
    return p


# --- selection ------------------------------------------------------------------------------------


def test_disagree_is_one_vs_rest_per_category_and_always_drops_human_derived():
    h = _typed(
        pd.DataFrame(
            {
                "labeler_label": ["tool", "tool", "both", "user", "derived", "tool"],
                "human_label": ["tool", "both", "user", "user", "tool", "derived"],
                "labeler_paraphrase": ["no", "no", "no", "yes", "no", "no"],
                "human_paraphrase": ["no", "no", "no", "no", "no", "no"],
            }
        )
    )
    assert asn.disagree(h, ()).tolist() == [False] * 6
    assert asn.disagree(h, ("tool",)).tolist() == [False, True, False, False, True, True]
    assert asn.disagree(h, ("both",)).tolist() == [False, True, True, False, False, True]
    assert asn.disagree(h, ("user",)).tolist() == [False, False, True, False, False, True]
    assert asn.disagree(h, ("paraphrase",)).tolist() == [False, False, False, True, False, True]
    assert asn.disagree(h, ("derived",)).tolist() == [False, False, False, False, True, True]


def test_variants_follow_the_flags():
    assert asn.variants([]) == [("primary", ()), ("any", asn.CATEGORIES)]
    assert asn.variants(["tool"]) == [
        ("primary", ()),
        ("flagged", ("tool",)),
        ("any", asn.CATEGORIES),
    ]
    assert [v for v, _ in asn.variants(["tool", "paraphrase"])] == [
        "primary",
        "flagged",
        "tool",
        "paraphrase",
        "any",
    ]


def test_read_flags_from_summary(tmp_path):
    p = tmp_path / "human_labels.csv"
    assert asn.read_flags(p) is None
    (tmp_path / "summary.json").write_text(
        json.dumps(
            {
                "flags": [
                    {"column": "paraphrase", "category": "(all)"},
                    {"column": "label", "category": "tool"},
                ]
            }
        )
    )
    assert asn.read_flags(p) == ["tool", "paraphrase"]


# --- recount and statistics -----------------------------------------------------------------------


def test_recount_of_full_leaves_reproduces_the_episode_columns(data):
    df, lv, _ = data
    asn.check_reproduces(df, lv)
    bad = df.copy()
    bad.loc[bad.index[0], "n_rec"] += 1
    with pytest.raises(ValueError, match="n_rec"):
        asn.check_reproduces(bad, lv)


def test_no_disagreement_reproduces_the_primary_analysis(data):
    df, lv, W = data
    res = asn.compute(df, lv, W, asn.read_human_labels_frame(human_from(lv)), ["tool"])
    t = res["table"]
    assert set(t["variant"]) == {"primary", "flagged", "any"}
    assert (t["n_leaf_rows_dropped"] == 0).all()
    assert np.allclose(t["change"].fillna(0), 0)
    p = t[t["variant"] == "primary"].set_index("statistic")
    ev = hy.evaluate(df, W)
    for key, stat in (("e_rec", "H2 e_rec"), ("e_dia", "H2 e_dia"), ("A9", "H2 I (A9)")):
        assert p.loc[stat, "point"] == pytest.approx(ev.contrasts[key].point)
        assert p.loc[stat, "ci_lo"] == pytest.approx(ev.contrasts[key].lo)
    assert p.loc["H2 I (A9)", "p"] == pytest.approx(ev.contrasts["A9"].p)
    s = sec.compute(df, lv, W)
    h2 = s["h2"].query("scope == 'all' and r == 'pooled'").set_index(["item", "statistic"])
    assert p.loc["matched_only I", "point"] == pytest.approx(h2.loc[("8.1", "I"), "point"])
    assert p.loc["own_trace e_dia", "point"] == pytest.approx(h2.loc[("8.2", "e_dia"), "point"])
    share = s["refetch"].query("scope == 'all'").iloc[0]
    assert p.loc["dependence share, L0", "point"] == pytest.approx(share["point"])
    assert {"error record-only, L2", "error dialogue, L3"} <= set(p.index)


def test_disagreeing_leaf_is_dropped_in_every_episode_condition_and_seed(data):
    df, lv, W = data
    # leaf 0 of airline task 0, gold 0: labeler tool (record-only); humans say both
    k = ("airline", "0", 0, 0)
    res = asn.compute(df, lv, W, asn.read_human_labels_frame(human_from(lv, {k: "both"})), ["tool"])
    sel = (
        (lv["domain"] == "airline")
        & (lv["task"] == "0")
        & (lv["gold_index"] == 0)
        & (lv["leaf_index"] == 0)
    )
    info = res["variants"]["flagged"]
    assert info["n_items_dropped"] == 1 and info["n_leaf_rows_dropped"] == int(sel.sum()) == 26
    # by hand: the same leaves removed, the columns recounted, hypotheses.evaluate
    df2 = asn.apply(df, asn.recount(df, lv[~sel]))
    eps0 = df["domain"].eq("airline") & df["task"].eq("0")
    assert (df2.loc[eps0, "n_rec"] == df.loc[eps0, "n_rec"] - 1).all()
    assert (df2.loc[~eps0, "n_rec"] == df.loc[~eps0, "n_rec"]).all()
    ev2 = hy.evaluate(df2, W)
    f = res["table"].query("variant == 'flagged'").set_index("statistic")
    assert f.loc["H2 e_rec", "point"] == pytest.approx(ev2.contrasts["e_rec"].point)
    assert f.loc["H2 I (A9)", "point"] == pytest.approx(ev2.contrasts["A9"].point)
    assert f.loc["H2 e_rec", "primary"] == pytest.approx(
        hy.evaluate(df, W).contrasts["e_rec"].point
    )
    # a paraphrase-only disagreement does not touch the tool variant
    res2 = asn.compute(df, lv, W, asn.read_human_labels_frame(human_from(lv, para={k})), ["tool"])
    assert res2["variants"]["flagged"]["n_leaf_rows_dropped"] == 0
    assert res2["variants"]["any"]["n_leaf_rows_dropped"] == 26


def test_a_labels_file_from_another_labeler_is_refused(data, capsys, tmp_path):
    df, lv, W = data
    h = human_from(lv)
    h.loc[0, "labeler_label"] = "user" if h.loc[0, "labeler_label"] != "user" else "tool"
    with pytest.raises(ValueError, match="instruction_label"):
        asn.compute(df, lv, W, asn.read_human_labels_frame(h), ["tool"])
    p = tmp_path / "human_labels.csv"
    h.to_csv(p, index=False)
    res = asn.run(df, lv, W, None, tmp_path / "tabs", p)
    assert "skipped" in res and "skip annotation sensitivity" in capsys.readouterr().out
    assert not (tmp_path / "tabs" / f"{asn.TABLE}.csv").exists()
    assert asn.run(df, lv, W, None, tmp_path / "tabs", None) is None
    assert capsys.readouterr().out == ""


def test_macros_are_na_without_labels_and_keep_their_names():
    m = asn.macros(None)
    assert m and all(v.value == NA for v in m.values())
    assert "AnnotationKappa" in m and "AnnotationSensFlaggedIPoint" in m
    assert set(asn.macros(None, "KeepAtwo")) == {"KeepAtwo" + k for k in m}


# --- end to end: synthetic sheets and key -> kappa --adjudicated -> analysis.study ---------------


def _sheets_and_key(tmp_path, lv):
    """Two synthetic annotator sheets, a key (labeler = instruction label) and a manifest for
    12 high-information leaves; annotator B differs on one item (adjudicated), and both say
    `both` where the labeler says tool on item L001."""
    h = human_from(lv)
    h = h[h["labeler_label"] != "derived"].head(12).reset_index(drop=True)
    h["item_id"] = [f"L{i:03d}" for i in range(1, len(h) + 1)]
    key_rows = [
        {
            "item_id": r.item_id,
            "domain": r.domain,
            "task": r.task,
            "gold_index": r.gold_index,
            "tool": "w",
            "leaf_index": r.leaf_index,
            "leaf": "x",
            "arg": "x",
            "value": "v",
            "stratum": "both" if r.labeler_label == "both" else "tool-preload",
            "label": r.labeler_label,
            "user_fuzzy": False,
            "tool_source": "preload",
        }
        for r in h.itertuples()
    ]
    key = tmp_path / "key.csv"
    an.write_csv(key, an.LEAF_KEY_COLUMNS, key_rows)
    labs = list(h["labeler_label"])
    target = labs.index("tool")
    a = list(labs)
    a[target] = "both"
    b = list(a)
    b[(target + 1) % len(b)] = "derived"
    paths = []
    for name, ls in (("aa", a), ("bb", b)):
        rows = [
            {
                "item_id": i,
                "domain": "d",
                "task": "t",
                "tool": "w",
                "leaf": "x",
                "value": "v",
                "packet": "p",
                "label": lab,
                "paraphrase": "no",
            }
            for i, lab in zip(h["item_id"], ls)
        ]
        p = tmp_path / f"leaves_{name}.csv"
        an.write_csv(p, an.LEAF_SHEET_COLUMNS, rows)
        paths.append(p)
    strata = [r["stratum"] for r in key_rows]
    man = {
        "available": {"both": 100, "tool-preload": 800},
        "drawn": {s: strata.count(s) for s in ("both", "tool-preload")},
    }
    mpath = tmp_path / "manifest.json"
    mpath.write_text(json.dumps(man))
    split = (target + 1) % len(b)
    return (
        paths,
        key,
        mpath,
        h.loc[target, "item_id"],
        (h.loc[split, "item_id"], h.loc[split, "labeler_label"]),
    )


def _cli(tmp_path, eps, lv, *extra):
    from analysis.study.__main__ import main

    run = tmp_path / "run"
    if not run.exists():
        (run / "eval").mkdir(parents=True)
        eps.to_csv(run / "eval" / "episodes.csv", index=False)
        lv.to_csv(run / "eval" / "leaves.csv", index=False)
    x = tmp_path / "exclusions.json"
    x.write_text(json.dumps({"a2_scanned_seeds": SCANNED, "exclusions": []}))
    return main(
        [
            "--run",
            str(run),
            "--n-boot",
            "60",
            "--exclusions",
            str(x),
            "--no-mc-error",
            "--no-cache-cost",
            "--no-regime",
            *extra,
        ]
    )


def test_end_to_end_fake_labels_file(tmp_path, capsys):
    from analysis.annotate.__main__ import main as annotate

    eps, lv = make_ann_run()
    out = tmp_path / "run" / "analysis"
    assert _cli(tmp_path, eps, lv) == 0
    first = (out / "hypotheses.json").read_bytes()
    numbers0 = parse((out / "numbers.tex").read_text())
    assert numbers0["AnnotationKappa"] == NA and numbers0["AnnotationSensFlaggedIPoint"] == NA
    assert not (out / "tables" / f"{asn.TABLE}.csv").exists()
    assert "annotation_sensitivity" not in json.loads((out / "scope.json").read_text())

    paths, key, mpath, agreed, (split, split_label) = _sheets_and_key(tmp_path, lv)
    lab = tmp_path / "labels"
    assert (
        annotate(["kappa", "--labels", *map(str, paths), "--key", str(key), "--out", str(lab)]) == 0
    )
    adj = an.read_csv(lab / "adjudication.csv")
    assert {r["item_id"] for r in adj} == {agreed, split}
    for r in adj:
        r["adjudicated_label"] = split_label if r["item_id"] == split else ""
    an.write_csv(lab / "adjudication.csv", list(adj[0]), adj)
    assert (
        annotate(
            [
                "kappa",
                "--labels",
                *map(str, paths),
                "--key",
                str(key),
                "--out",
                str(lab),
                "--adjudicated",
                str(lab / "adjudication.csv"),
                "--manifest",
                str(mpath),
            ]
        )
        == 0
    )
    summary = json.loads((lab / "summary.json").read_text())
    # 12 items: one tool -> both flip keeps κ(tool) at 0.83 but flags `both` (and the unused
    # categories, whose κ is undefined)
    assert ("label", "both") in {(f["column"], f["category"]) for f in summary["flags"]}
    assert ("label", "tool") not in {(f["column"], f["category"]) for f in summary["flags"]}
    assert summary["error_rates"]["(all)"]["n_disagree_sample"] == 1

    capsys.readouterr()
    assert _cli(tmp_path, eps, lv, "--human-labels", str(lab / "human_labels.csv")) == 0
    assert (out / "hypotheses.json").read_bytes() == first
    t = pd.read_csv(out / "tables" / f"{asn.TABLE}.csv")
    assert {"primary", "flagged", "any"} <= set(t["variant"])
    flagged = t[t["variant"] == "flagged"]
    assert (flagged["n_items_dropped"] == 1).all()  # the item humans call both
    m = parse((out / "numbers.tex").read_text())
    k = pd.read_csv(lab / "kappa.csv")
    pair = k[(k["pair"] == "aa-bb") & (k["column"] == "label") & (k["category"] == "(all)")]
    assert m["AnnotationKappa"] == f"{pair.iloc[0]['kappa']:.2f}"
    assert m["AnnotationKappaCI"].startswith("[")
    assert m["AnnotationSensFlaggedNItems"] == "1" and m["AnnotationSensFlaggedIPoint"] != NA
    assert m["AnnotationErrorRateTool"] != NA and "both" in m["AnnotationKappaFlags"]
    scope = json.loads((out / "scope.json").read_text())["annotation_sensitivity"]
    assert scope["flags"] and scope["n_items"] == 12 and "gee" in scope
    assert "annotation sensitivity (D59, no verdict)" in capsys.readouterr().out
