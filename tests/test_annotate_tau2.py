"""Leaf sample on the real study tasks (spec §6.12): packets show the labeler's whole search
space verbatim, the full sample meets the fixed quotas, and the CLI writes the documented
layout. No LLM calls."""

import json

import pytest

pytest.importorskip("tau2")

from analysis.annotate import annotate as an  # noqa: E402
from analysis.annotate.__main__ import main  # noqa: E402
from harness import tau2_adapter as t  # noqa: E402
from harness.evaluation import provenance as p  # noqa: E402


@pytest.mark.parametrize("domain,task_id", [("airline", "7"), ("airline", "19"), ("retail", "20")])
def test_reachable_outputs_cover_exactly_the_labelers_search_space(domain, task_id):
    task = t.load_task(domain, task_id)
    outs = an.reachable_outputs(domain, task)
    ref = p.tool_outputs(domain, task)
    for section, key in (("preload", "preload"), ("gold", "gold_reads"), ("search", "other")):
        values = set()
        for o in outs:
            if o["section"] == section and o["output"] is not None:
                try:
                    obj = json.loads(o["output"])
                except json.JSONDecodeError:
                    obj = o["output"]
                p.leaf_values(obj, values)
        assert values == ref[key], section


def test_instruction_parts_join_to_the_labelers_text():
    for domain, tid in (("airline", "7"), ("retail", "20")):
        task = t.load_task(domain, tid)
        parts = an.instruction_parts(task)
        assert "\n".join(text for _, text in parts) == p.instructions_text(task)


@pytest.fixture(scope="module")
def sample_dir(tmp_path_factory):
    out = tmp_path_factory.mktemp("leaves")
    assert main(["leaves", "--out", str(out)]) == 0
    return out


def test_full_sample_meets_fixed_quotas(sample_dir):
    key = an.read_csv(sample_dir / "key.csv")
    assert len(key) == 150
    assert {s: sum(r["stratum"] == s for r in key) for s in an.LEAF_QUOTAS} == an.LEAF_QUOTAS
    man = json.loads((sample_dir / "manifest.json").read_text())
    assert man["available"] == {
        "paraphrase": 16,
        "derived": 14,
        "user": 14,
        "both": 134,
        "tool-fetched": 25,
        "tool-preload": 855,
    }
    assert man["drawn"] == an.LEAF_QUOTAS and man["seed"] == an.SEED
    assert man["n_high_info"] == 1058


def test_every_item_has_a_packet_holding_its_value(sample_dir):
    sheet = an.read_csv(sample_dir / "annotators" / "sheet.csv")
    for r in sheet:
        page = (sample_dir / "annotators" / r["packet"]).read_text()
        assert r["item_id"] in page
        assert an.esc(r["leaf"]) in page
    assert (sample_dir / "annotators" / "GUIDELINES.md").exists()


def test_cli_is_deterministic(sample_dir, tmp_path):
    assert main(["leaves", "--out", str(tmp_path)]) == 0
    for rel in (
        "key.csv",
        "annotators/sheet.csv",
        "manifest.json",
        "annotators/packets/L001.html",
        "annotators/packets/L150.html",
    ):
        assert (tmp_path / rel).read_bytes() == (sample_dir / rel).read_bytes(), rel
