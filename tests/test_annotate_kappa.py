"""Agreement (spec §6.12): Cohen's κ per category between annotators and against the labeler,
D59 flags at κ < 0.8 (caveat + sensitivity, not full hand-labelling), percentile bootstrap CIs,
adjudication sheet, adjudicated human labels and the labeler's re-weighted error rates.
Known matrices and synthetic keys; no τ²."""

import json
import math

import pytest

from analysis.annotate import annotate as an
from analysis.annotate.__main__ import main
from analysis.study.stats import cohen_kappa

A = ["user", "user", "tool", "tool", "tool", "both", "both", "derived", "tool", "tool"]
B = ["user", "user", "both", "tool", "tool", "both", "both", "derived", "tool", "tool"]
PA = ["no"] * 5 + ["yes", "no", "no", "no", "no"]
PB = ["no"] * 5 + ["yes", "yes", "no", "no", "no"]


def sheet(tmp_path, name, labels, para, defect=None, notes=None):
    rows = [
        {
            "item_id": f"L{i:03d}",
            "domain": "retail",
            "task": "1",
            "tool": "w",
            "leaf": "x",
            "value": f"v{i}",
            "packet": f"packets/L{i:03d}.html",
            "label": lab.upper() if i == 1 else lab,
            "paraphrase": "" if p == "no" else p,
            "gold_defect": (defect or {}).get(i, ""),
            "notes": (notes or {}).get(i, ""),
        }
        for i, (lab, p) in enumerate(zip(labels, para), start=1)
    ]
    path = tmp_path / f"leaves_{name}.csv"
    an.write_csv(path, an.LEAF_SHEET_COLUMNS, rows)
    return path


def key(tmp_path, labels, para):
    rows = [
        {
            "item_id": f"L{i:03d}",
            "domain": "retail",
            "task": "1",
            "gold_index": 0,
            "tool": "w",
            "leaf_index": 0,
            "leaf": "x",
            "arg": "x",
            "value": f"v{i}",
            "stratum": "s",
            "label": lab,
            "user_fuzzy": p == "yes",
            "tool_source": "",
        }
        for i, (lab, p) in enumerate(zip(labels, para), start=1)
    ]
    path = tmp_path / "key.csv"
    an.write_csv(path, an.LEAF_KEY_COLUMNS, rows)
    return path


def by(rows, pair, column, category):
    (r,) = [
        r for r in rows if r["pair"] == pair and r["column"] == column and r["category"] == category
    ]
    return r


def test_per_category_kappa_matches_one_vs_rest_matrices(tmp_path):
    raters = an.load_raters(
        [sheet(tmp_path, "aa", A, PA), sheet(tmp_path, "bb", B, PB)], key=key(tmp_path, A, PA)
    )
    rows = an.agreement(raters, "leaves")
    assert by(rows, "aa-bb", "label", "user")["kappa"] == 1.0
    assert by(rows, "aa-bb", "label", "tool")["kappa"] == pytest.approx(0.8)
    assert by(rows, "aa-bb", "label", "both")["kappa"] == pytest.approx(0.28 / 0.38)
    assert by(rows, "aa-bb", "label", "both")["kappa"] == pytest.approx(
        cohen_kappa([[7, 1], [0, 2]])
    )
    overall = by(rows, "aa-bb", "label", "(all)")
    assert overall["kappa"] == pytest.approx(cohen_kappa(an.confusion_counts(A, B, an.LEAF_LABELS)))
    assert overall["n"] == 10 and overall["agree"] == pytest.approx(0.9)
    assert by(rows, "aa-labeler", "label", "both")["kappa"] == 1.0
    assert by(rows, "bb-labeler", "label", "both")["kappa"] == pytest.approx(0.28 / 0.38)
    # blank paraphrase = no
    assert by(rows, "aa-labeler", "paraphrase", "(all)")["kappa"] == 1.0
    assert by(rows, "aa-bb", "paraphrase", "(all)")["kappa"] == pytest.approx(
        cohen_kappa([[8, 1], [0, 1]])
    )


def test_flags_category_below_target_against_labeler_and_undefined():
    rows = [
        {"pair": "aa-labeler", "column": "label", "category": "tool", "kappa": 0.8},
        {"pair": "bb-labeler", "column": "label", "category": "tool", "kappa": 0.95},
        {"pair": "bb-labeler", "column": "label", "category": "both", "kappa": 0.7368},
        {"pair": "aa-bb", "column": "label", "category": "user", "kappa": 0.1},
        {"pair": "aa-labeler", "column": "label", "category": "derived", "kappa": float("nan")},
        {"pair": "aa-labeler", "column": "label", "category": "(all)", "kappa": 0.5},
    ]
    flags = an.d59_flags(rows)
    assert [(f["column"], f["category"]) for f in flags] == [
        ("label", "both"),
        ("label", "derived"),
    ]
    assert "D59" in flags[0]["action"] and "fully hand-label" not in flags[0]["action"]
    assert "no full hand-labelling" in flags[0]["action"]


def test_adjudication_lists_every_disagreement_and_gold_defect(tmp_path):
    raters = an.load_raters(
        [
            sheet(tmp_path, "aa", A, PA, defect={9: "yes"}, notes={3: "<odd>"}),
            sheet(tmp_path, "bb", B, PB),
        ],
        key=key(tmp_path, A, PA),
    )
    adj = an.adjudication(raters, "leaves")
    assert [r["item_id"] for r in adj] == ["L003", "L007", "L009"]
    r3 = adj[0]
    assert (r3["aa_label"], r3["bb_label"], r3["labeler_label"]) == ("tool", "both", "tool")
    assert r3["aa_notes"] == "<odd>" and r3["disagreement"] == "label: aa-bb, bb-labeler"
    assert adj[1]["disagreement"] == "paraphrase: aa-bb, bb-labeler"
    assert adj[2]["disagreement"] == "gold_defect flagged"
    assert r3["adjudicated_label"] == "" and "rationale" in r3


def test_invalid_or_missing_labels_are_rejected_with_item_ids(tmp_path):
    bad = list(A)
    bad[3] = "record"
    with pytest.raises(ValueError, match="L004"):
        an.load_raters([sheet(tmp_path, "aa", bad, PA), sheet(tmp_path, "bb", B, PB)])
    bad[3] = ""
    with pytest.raises(ValueError, match="L004"):
        an.load_raters([sheet(tmp_path, "aa", bad, PA), sheet(tmp_path, "bb", B, PB)])
    short = sheet(tmp_path, "cc", A[:9], PA[:9])
    with pytest.raises(ValueError, match="L010"):
        an.load_raters([sheet(tmp_path, "aa", A, PA), short])


def test_kappa_cli_writes_tables_and_flags(tmp_path, capsys):
    a, b = sheet(tmp_path, "aa", A, PA), sheet(tmp_path, "bb", B, PB)
    out = tmp_path / "agree"
    assert (
        main(
            [
                "kappa",
                "--labels",
                str(a),
                str(b),
                "--key",
                str(key(tmp_path, A, PA)),
                "--out",
                str(out),
            ]
        )
        == 0
    )
    k = an.read_csv(out / "kappa.csv")
    assert list(k[0]) == an.KAPPA_COLUMNS
    summary = json.loads((out / "summary.json").read_text())
    assert summary["kind"] == "leaves" and summary["raters"] == ["aa", "bb", "labeler"]
    assert [(f["column"], f["category"]) for f in summary["flags"]] == [
        ("label", "both"),
        ("paraphrase", "(all)"),
    ]
    assert len(an.read_csv(out / "adjudication.csv")) == 2
    printed = capsys.readouterr().out
    assert "fully hand-label" not in printed and "D59" in printed and "caveat" in printed
    assert all("ci" in f for f in summary["flags"])


def test_kappa_is_nan_when_both_raters_use_one_category():
    rows = an.agreement(
        {
            "aa": {"L1": {"label": "tool", "paraphrase": "no"}},
            "bb": {"L1": {"label": "tool", "paraphrase": "no"}},
        },
        "leaves",
    )
    assert math.isnan(by(rows, "aa-bb", "label", "tool")["kappa"])


def test_failure_sheets_have_no_labeler_and_accept_code_spellings(tmp_path):
    def fsheet(name, codes, loss):
        rows = [
            {
                "item_id": f"E{i:02d}",
                "episode_id": f"e{i}",
                "packet": "p",
                "viewer": "v",
                "code": c,
                "context_loss": l,
            }
            for i, (c, l) in enumerate(zip(codes, loss), 1)
        ]
        path = tmp_path / f"failures_{name}.csv"
        an.write_csv(path, an.FAILURE_SHEET_COLUMNS, rows)
        return path

    a = fsheet("aa", ["F01", "f02", "F03: wrong item", "F09"], ["yes", "no", "n", "unclear"])
    b = fsheet("bb", ["F01", "F02", "F04", "F09"], ["yes", "no", "no", "unclear"])
    s = an.run_agreement([a, b], tmp_path / "out")
    assert s["kind"] == "failures" and s["raters"] == ["aa", "bb"] and s["flags"] == []
    rows = an.read_csv(tmp_path / "out" / "kappa.csv")
    assert by(rows, "aa-bb", "context_loss", "(all)")["kappa"] == "1.0"
    assert [r["item_id"] for r in an.read_csv(tmp_path / "out" / "adjudication.csv")] == ["E03"]
    with pytest.raises(ValueError, match="--key"):
        an.load_raters([a, b], key=a)
    bad = fsheet("cc", ["F12", "F02", "F04", "F09"], ["yes", "no", "no", "unclear"])
    with pytest.raises(ValueError, match="E01"):
        an.load_raters([a, bad])


# --- D59: bootstrap CI, adjudicated labels, labeler error rates -----------------------------------


def test_bootstrap_kappa_matches_cohen_kappa_on_each_replicate():
    rng = __import__("random").Random(1)
    a = [rng.choice(an.LEAF_LABELS) for _ in range(40)]
    b = [x if rng.random() < 0.8 else rng.choice(an.LEAF_LABELS) for x in a]
    idx = an.bootstrap_indices(len(a), 25, seed=3)
    assert idx.shape == (25, 40)
    ks = an.kappa_replicates(a, b, an.LEAF_LABELS, idx)
    for row, k in zip(idx, ks):
        want = cohen_kappa(
            an.confusion_counts([a[i] for i in row], [b[i] for i in row], an.LEAF_LABELS)
        )
        assert (math.isnan(want) and math.isnan(k)) or k == pytest.approx(want)


def test_agreement_rows_carry_percentile_ci_and_undefined_count(tmp_path):
    raters = an.load_raters(
        [sheet(tmp_path, "aa", A, PA), sheet(tmp_path, "bb", B, PB)], key=key(tmp_path, A, PA)
    )
    rows = an.agreement(raters, "leaves")
    r = by(rows, "aa-bb", "label", "both")
    assert r["n_boot"] == an.N_BOOT_KAPPA == 2000 and an.BOOT_SEED == 20261207
    assert r["ci_lo"] <= r["kappa"] <= r["ci_hi"] <= 1.0
    # recomputed by hand from the same replicates (same seed, paired over every pair)
    idx = an.bootstrap_indices(10, 2000, seed=20261207)
    items = sorted(raters["aa"])
    ks = an.kappa_replicates(
        ["yes" if raters["aa"][i]["label"] == "both" else "no" for i in items],
        ["yes" if raters["bb"][i]["label"] == "both" else "no" for i in items],
        ("yes", "no"),
        idx,
    )
    ok = ks[~__import__("numpy").isnan(ks)]
    assert r["n_boot_undefined"] == 2000 - len(ok) > 0  # 'both' is rare: replicates lack it
    assert r["ci_lo"] == pytest.approx(__import__("numpy").percentile(ok, 2.5))
    assert r["ci_hi"] == pytest.approx(__import__("numpy").percentile(ok, 97.5))
    # identical raters: κ 1 on every defined replicate
    assert by(rows, "aa-labeler", "label", "user")["ci_lo"] == 1.0
    # deterministic
    assert an.agreement(raters, "leaves") == rows


def test_ci_is_nan_when_every_replicate_is_undefined():
    rows = an.agreement(
        {
            "aa": {
                "L1": {"label": "tool", "paraphrase": "no"},
                "L2": {"label": "tool", "paraphrase": "no"},
            },
            "bb": {
                "L1": {"label": "tool", "paraphrase": "no"},
                "L2": {"label": "tool", "paraphrase": "no"},
            },
        },
        "leaves",
        n_boot=50,
    )
    r = by(rows, "aa-bb", "label", "tool")
    assert math.isnan(r["ci_lo"]) and math.isnan(r["ci_hi"]) and r["n_boot_undefined"] == 50


# A synthetic 12-item leaf sample in three strata with known sampling fractions.
STRATA = ["user"] * 2 + ["both"] * 4 + ["tool-preload"] * 6
LAB = ["user", "user", "both", "both", "both", "both"] + ["tool"] * 6
LPARA = ["no"] * 12
H_A = [
    "user",
    "both",
    "both",
    "both",
    "both",
    "tool",
    "tool",
    "tool",
    "tool",
    "tool",
    "derived",
    "tool",
]
MANIFEST = {
    "kind": "leaves",
    "n_high_info": 2 + 40 + 600,
    "available": {"user": 2, "both": 40, "tool-preload": 600},
    "drawn": {"user": 2, "both": 4, "tool-preload": 6},
}


def skey(tmp_path, labels=LAB, para=LPARA, strata=STRATA):
    rows = [
        {
            "item_id": f"L{i:03d}",
            "domain": "retail",
            "task": str(i),
            "gold_index": i % 2,
            "tool": "w",
            "leaf_index": i,
            "leaf": f"x{i}",
            "arg": "x",
            "value": f"v{i}",
            "stratum": s,
            "label": lab,
            "user_fuzzy": p == "yes",
            "tool_source": "preload",
        }
        for i, (lab, p, s) in enumerate(zip(labels, para, strata), start=1)
    ]
    path = tmp_path / "key.csv"
    an.write_csv(path, an.LEAF_KEY_COLUMNS, rows)
    return path


def test_final_labels_use_agreement_then_adjudication_and_refuse_open_items(tmp_path):
    b = list(H_A)
    b[1] = "user"  # L002: aa both, bb user -> must adjudicate
    raters = an.load_raters(
        [sheet(tmp_path, "aa", H_A, LPARA), sheet(tmp_path, "bb", b, LPARA)], key=skey(tmp_path)
    )
    adj = an.adjudication(raters, "leaves")
    with pytest.raises(ValueError, match="L002"):
        an.final_labels(raters, adj)
    for r in adj:
        if r["item_id"] == "L002":
            r["adjudicated_label"] = "USER"
    final = an.final_labels(raters, adj)
    assert final["L002"]["label"] == "user"
    assert final["L006"]["label"] == "tool"  # annotators agree, labeler said both
    assert final["L011"] == {"label": "derived", "paraphrase": "no"}
    bad = [dict(r, adjudicated_label="record") if r["item_id"] == "L002" else r for r in adj]
    with pytest.raises(ValueError, match="L002"):
        an.final_labels(raters, bad)


def test_error_rates_are_reweighted_by_the_sampling_fractions(tmp_path):
    raters = an.load_raters(
        [sheet(tmp_path, "aa", H_A, LPARA), sheet(tmp_path, "bb", H_A, LPARA)], key=skey(tmp_path)
    )
    final = an.final_labels(raters, [])
    rows = an.human_label_rows(final, an.read_csv(skey(tmp_path)))
    assert list(rows[0]) == an.HUMAN_LABEL_COLUMNS
    er = {r["category"]: r for r in an.labeler_error_rates(rows, MANIFEST)}
    # weights: user 1, both 10, tool-preload 100. Disagreeing items: L002 (user->both, w 1),
    # L006 (both->tool, w 10), L011 (tool->derived, w 100); population 642.
    assert er["(all)"]["error_rate"] == pytest.approx((1 + 10 + 100) / 642)
    assert er["(all)"]["n_disagree_sample"] == 3
    assert er["user"]["error_rate"] == pytest.approx(1 / 642)
    assert er["user"]["false_rate"] == pytest.approx(1 / 2)  # labeler user, humans not
    assert math.isnan(er["user"]["missed_rate"]) is False
    assert er["user"]["missed_rate"] == pytest.approx(0.0)  # humans user: L001 only
    assert er["both"]["error_rate"] == pytest.approx((1 + 10) / 642)
    assert er["both"]["false_rate"] == pytest.approx(10 / 40)
    assert er["both"]["missed_rate"] == pytest.approx(1 / (30 + 1))
    assert er["tool"]["false_rate"] == pytest.approx(100 / 600)
    assert er["tool"]["missed_rate"] == pytest.approx(10 / (500 + 10))
    assert er["derived"]["false_rate"] != er["derived"]["false_rate"]  # no labeler-derived leaf
    assert er["derived"]["missed_rate"] == pytest.approx(1.0)
    assert er["(all)"]["est_leaves_wrong"] == pytest.approx(111)
    assert er["paraphrase"]["error_rate"] == 0.0


def test_kappa_cli_with_adjudication_writes_human_labels_and_error_rates(tmp_path, capsys):
    b = list(H_A)
    b[1] = "user"
    a_path, b_path = sheet(tmp_path, "aa", H_A, LPARA), sheet(tmp_path, "bb", b, LPARA)
    k = skey(tmp_path)
    out = tmp_path / "agree"
    assert (
        main(["kappa", "--labels", str(a_path), str(b_path), "--key", str(k), "--out", str(out)])
        == 0
    )
    adj_path = out / "adjudication.csv"
    adj = an.read_csv(adj_path)
    for r in adj:
        r["adjudicated_label"] = "user" if r["item_id"] == "L002" else ""
    an.write_csv(adj_path, list(adj[0]), adj)
    mpath = tmp_path / "manifest.json"
    mpath.write_text(json.dumps(MANIFEST))
    before = adj_path.read_bytes()
    assert (
        main(
            [
                "kappa",
                "--labels",
                str(a_path),
                str(b_path),
                "--key",
                str(k),
                "--out",
                str(out),
                "--adjudicated",
                str(adj_path),
                "--manifest",
                str(mpath),
            ]
        )
        == 0
    )
    assert adj_path.read_bytes() == before  # the filled sheet is an input: kept
    human = an.read_csv(out / "human_labels.csv")
    assert len(human) == 12 and human[1]["human_label"] == "user"
    assert human[10]["human_label"] == "derived" and human[10]["labeler_label"] == "tool"
    er = an.read_csv(out / "error_rates.csv")
    assert {r["category"] for r in er} == {"(all)", *an.LEAF_LABELS, "paraphrase"}
    summary = json.loads((out / "summary.json").read_text())
    assert summary["error_rates"]["(all)"]["error_rate"] == pytest.approx(
        (0 + 10 + 100) / 642, abs=1e-4
    )
    assert summary["human_labels"] == "human_labels.csv"
    assert "error rate" in capsys.readouterr().out
    with pytest.raises(ValueError, match="--key"):
        an.run_agreement([a_path, b_path], tmp_path / "x", adjudicated=adj_path)
