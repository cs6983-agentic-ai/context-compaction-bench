"""Agreement (spec §6.12): Cohen's κ per category between annotators and against the labeler,
"fully hand-label" flags at κ < 0.8, adjudication sheet. Known matrices; no τ²."""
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
    rows = [{"item_id": f"L{i:03d}", "domain": "retail", "task": "1", "tool": "w",
             "leaf": "x", "value": f"v{i}", "packet": f"packets/L{i:03d}.html",
             "label": lab.upper() if i == 1 else lab, "paraphrase": "" if p == "no" else p,
             "gold_defect": (defect or {}).get(i, ""), "notes": (notes or {}).get(i, "")}
            for i, (lab, p) in enumerate(zip(labels, para), start=1)]
    path = tmp_path / f"leaves_{name}.csv"
    an.write_csv(path, an.LEAF_SHEET_COLUMNS, rows)
    return path


def key(tmp_path, labels, para):
    rows = [{"item_id": f"L{i:03d}", "domain": "retail", "task": "1", "gold_index": 0,
             "tool": "w", "leaf_index": 0, "leaf": "x", "arg": "x", "value": f"v{i}",
             "stratum": "s", "label": lab, "user_fuzzy": p == "yes", "tool_source": ""}
            for i, (lab, p) in enumerate(zip(labels, para), start=1)]
    path = tmp_path / "key.csv"
    an.write_csv(path, an.LEAF_KEY_COLUMNS, rows)
    return path


def by(rows, pair, column, category):
    (r,) = [r for r in rows if r["pair"] == pair and r["column"] == column
            and r["category"] == category]
    return r


def test_per_category_kappa_matches_one_vs_rest_matrices(tmp_path):
    raters = an.load_raters([sheet(tmp_path, "aa", A, PA), sheet(tmp_path, "bb", B, PB)],
                            key=key(tmp_path, A, PA))
    rows = an.agreement(raters, "leaves")
    assert by(rows, "aa-bb", "label", "user")["kappa"] == 1.0
    assert by(rows, "aa-bb", "label", "tool")["kappa"] == pytest.approx(0.8)
    assert by(rows, "aa-bb", "label", "both")["kappa"] == pytest.approx(0.28 / 0.38)
    assert by(rows, "aa-bb", "label", "both")["kappa"] == pytest.approx(
        cohen_kappa([[7, 1], [0, 2]]))
    overall = by(rows, "aa-bb", "label", "(all)")
    assert overall["kappa"] == pytest.approx(cohen_kappa(
        an.confusion_counts(A, B, an.LEAF_LABELS)))
    assert overall["n"] == 10 and overall["agree"] == pytest.approx(0.9)
    assert by(rows, "aa-labeler", "label", "both")["kappa"] == 1.0
    assert by(rows, "bb-labeler", "label", "both")["kappa"] == pytest.approx(0.28 / 0.38)
    # blank paraphrase = no
    assert by(rows, "aa-labeler", "paraphrase", "(all)")["kappa"] == 1.0
    assert by(rows, "aa-bb", "paraphrase", "(all)")["kappa"] == pytest.approx(
        cohen_kappa([[8, 1], [0, 1]]))


def test_flags_category_below_target_against_labeler_and_undefined():
    rows = [{"pair": "aa-labeler", "column": "label", "category": "tool", "kappa": 0.8},
            {"pair": "bb-labeler", "column": "label", "category": "tool", "kappa": 0.95},
            {"pair": "bb-labeler", "column": "label", "category": "both", "kappa": 0.7368},
            {"pair": "aa-bb", "column": "label", "category": "user", "kappa": 0.1},
            {"pair": "aa-labeler", "column": "label", "category": "derived",
             "kappa": float("nan")},
            {"pair": "aa-labeler", "column": "label", "category": "(all)", "kappa": 0.5}]
    flags = an.hand_label_flags(rows)
    assert [(f["column"], f["category"]) for f in flags] == [("label", "both"),
                                                             ("label", "derived")]
    assert flags[0]["action"] == "fully hand-label"


def test_adjudication_lists_every_disagreement_and_gold_defect(tmp_path):
    raters = an.load_raters([sheet(tmp_path, "aa", A, PA, defect={9: "yes"},
                                   notes={3: "<odd>"}),
                             sheet(tmp_path, "bb", B, PB)], key=key(tmp_path, A, PA))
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
    assert main(["kappa", "--labels", str(a), str(b), "--key", str(key(tmp_path, A, PA)),
                 "--out", str(out)]) == 0
    k = an.read_csv(out / "kappa.csv")
    assert list(k[0]) == an.KAPPA_COLUMNS
    summary = json.loads((out / "summary.json").read_text())
    assert summary["kind"] == "leaves" and summary["raters"] == ["aa", "bb", "labeler"]
    assert [(f["column"], f["category"]) for f in summary["flags"]] == [("label", "both"),
                                                                        ("paraphrase", "(all)")]
    assert len(an.read_csv(out / "adjudication.csv")) == 2
    assert "fully hand-label" in capsys.readouterr().out


def test_kappa_is_nan_when_both_raters_use_one_category():
    rows = an.agreement({"aa": {"L1": {"label": "tool", "paraphrase": "no"}},
                         "bb": {"L1": {"label": "tool", "paraphrase": "no"}}}, "leaves")
    assert math.isnan(by(rows, "aa-bb", "label", "tool")["kappa"])


def test_failure_sheets_have_no_labeler_and_accept_code_spellings(tmp_path):
    def fsheet(name, codes, loss):
        rows = [{"item_id": f"E{i:02d}", "episode_id": f"e{i}", "packet": "p", "viewer": "v",
                 "code": c, "context_loss": l} for i, (c, l) in enumerate(zip(codes, loss), 1)]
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
