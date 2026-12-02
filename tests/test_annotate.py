"""Annotation tooling, pure parts (spec §6.12; analysis/annotate): leaf strata and quotas,
seeded blind sampling, sheets. No τ² needed."""

import csv

import pytest

from analysis.annotate import annotate as an


def leaf(task, g, k, label, fuzzy=False, source=None, low=False, domain="retail"):
    return {
        "domain": domain,
        "task": str(task),
        "gold_index": g,
        "tool": "w",
        "leaf_index": k,
        "leaf": f"a{k}",
        "arg": f"a{k}",
        "value": f"v{task}-{g}-{k}",
        "label": label,
        "user_exact": label in ("user", "both") and not fuzzy,
        "user_fuzzy": fuzzy,
        "in_tool_gold_reads": False,
        "in_tool": label in ("tool", "both"),
        "low_info": low,
        "tool_source": source,
    }


def population(n_tool=200):
    rows = [leaf(i, 0, 0, "tool", source="preload") for i in range(n_tool)]
    rows += [leaf(1000 + i, 0, 0, "tool", source="fetched") for i in range(25)]
    rows += [leaf(2000 + i, 0, 0, "both", source="preload") for i in range(134)]
    rows += [
        leaf(3000 + i, 0, 0, "both", fuzzy=True, source="preload", domain="airline")
        for i in range(16)
    ]
    rows += [leaf(4000 + i, 0, 0, "user") for i in range(14)]
    rows += [leaf(5000 + i, 0, 0, "derived") for i in range(14)]
    rows += [leaf(6000 + i, 0, 0, "tool", source="preload", low=True) for i in range(50)]
    return rows


def test_stratum_is_first_match_in_quota_order():
    assert an.stratum(leaf(1, 0, 0, "both", fuzzy=True)) == "paraphrase"
    assert an.stratum(leaf(1, 0, 0, "derived")) == "derived"
    assert an.stratum(leaf(1, 0, 0, "user")) == "user"
    assert an.stratum(leaf(1, 0, 0, "both", source="fetched")) == "both"
    assert an.stratum(leaf(1, 0, 0, "tool", source="fetched")) == "tool-fetched"
    assert an.stratum(leaf(1, 0, 0, "tool", source="preload")) == "tool-preload"
    assert sum(an.LEAF_QUOTAS.values()) == 150


def test_allocate_takes_quotas_and_moves_shortfall_to_largest_remaining():
    q = {"a": 5, "b": 5, "c": 5}
    assert an.allocate({"a": 10, "b": 10, "c": 10}, q) == {"a": 5, "b": 5, "c": 5}
    # b has 2: its 3 missing go one by one to whichever stratum has most left (a: 20 → 15...)
    assert an.allocate({"a": 20, "b": 2, "c": 6}, q) == {"a": 8, "b": 2, "c": 5}
    # total available below the total quota: everything
    assert an.allocate({"a": 1, "b": 2, "c": 3}, q) == {"a": 1, "b": 2, "c": 3}


def test_sample_leaves_meets_quotas_excludes_low_info_and_is_deterministic():
    rows = population()
    s = an.sample_leaves(rows, seed=7)
    assert len(s) == 150
    assert not any(r["low_info"] for r in s)
    counts = {k: sum(r["stratum"] == k for r in s) for k in an.LEAF_QUOTAS}
    assert counts == an.LEAF_QUOTAS
    assert [r["item_id"] for r in s] == [f"L{i:03d}" for i in range(1, 151)]
    assert s == an.sample_leaves(list(reversed(rows)), seed=7)  # input order is irrelevant
    other = an.sample_leaves(rows, seed=8)
    assert [r["value"] for r in other] != [r["value"] for r in s]
    # shuffled: the strata are not in blocks
    first = [r["stratum"] for r in s[:16]]
    assert first != ["paraphrase"] * 16


def test_sample_leaves_shortfall_is_reported_and_filled():
    rows = population(n_tool=10)  # tool-preload has 10 < 50
    s = an.sample_leaves(rows, seed=1)
    assert len(s) == 150
    assert sum(r["stratum"] == "tool-preload" for r in s) == 10


def test_leaf_sheet_is_blind_and_key_has_labels(tmp_path):
    s = an.sample_leaves(population(), seed=3)
    an.write_leaf_sheets(s, tmp_path)
    with open(tmp_path / "annotators" / "sheet.csv", newline="") as f:
        sheet = list(csv.DictReader(f))
    with open(tmp_path / "key.csv", newline="") as f:
        key = list(csv.DictReader(f))
    assert list(sheet[0]) == an.LEAF_SHEET_COLUMNS
    for col in ("label", "paraphrase", "gold_defect", "notes"):
        assert all(r[col] == "" for r in sheet)
    leaked = {
        "stratum",
        "user_fuzzy",
        "user_exact",
        "tool_source",
        "in_tool",
        "low_info",
        "in_tool_gold_reads",
        "gold_index",
        "leaf_index",
    }
    assert not leaked & set(sheet[0])
    assert [r["item_id"] for r in sheet] == [r["item_id"] for r in key]
    assert {"stratum", "label", "user_fuzzy", "tool_source", "gold_index", "leaf_index"} <= set(
        key[0]
    )
    assert sheet[0]["packet"] == f"packets/{sheet[0]['item_id']}.html"
    assert all(r["label"] in an.LEAF_LABELS for r in key)


def test_write_csv_is_deterministic(tmp_path):
    rows = [{"a": 1, "b": None, "c": True}]
    an.write_csv(tmp_path / "x.csv", ["a", "b", "c"], rows)
    assert (tmp_path / "x.csv").read_text() == "a,b,c\n1,,True\n"


@pytest.mark.parametrize("bad", [{"leaf_index": 0}])
def test_sample_leaves_needs_label_fields(bad):
    with pytest.raises(KeyError):
        an.sample_leaves([bad])


def test_guidelines_document_every_label_code_quota_and_file_name():
    text = an.GUIDELINES.read_text()
    for lab in an.LEAF_LABELS:
        assert f"`{lab}`" in text
    for code, (name, _) in an.FAILURE_CODES.items():
        assert f"`{code}` {name}" in text, code
    for s, q in an.LEAF_QUOTAS.items():
        assert f"| {s} | {q} |" in text, s
    for kind in an.KINDS:
        assert f"analysis/annotate/labels/{kind}/{kind}_<initials>.csv" in text
    for col in {c for k in an.KINDS.values() for c in [*k["scored"], *k["free"]]}:
        assert f"`{col}`" in text, col
    assert "PROPOSAL" in text and "κ < 0.8" in text
