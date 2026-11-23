"""Instruction-level provenance labeler against τ² data (spec §6.10, §14): it reproduces
analysis/feasibility/out/provenance.json exactly, its rows join matching's leaves 1:1, and
effective gold keeps leaves.csv's gold_index. No LLM calls."""
import json
from pathlib import Path

import pytest

pytest.importorskip("tau2")

from harness import tau2_adapter as t  # noqa: E402
from harness.episode import effective_gold_writes, excluded_tools  # noqa: E402
from harness.evaluation.matching import compare_args  # noqa: E402
from harness.evaluation.provenance import (  # noqa: E402
    REFERENCE_FIELDS, domain_report, instruction_labels,
)

PROVENANCE = Path(__file__).resolve().parents[1] / "analysis/feasibility/out/provenance.json"
DOMAINS = ["airline", "retail"]


@pytest.fixture(scope="module")
def reference():
    return json.loads(PROVENANCE.read_text())


@pytest.fixture(scope="module")
def all_rows():
    return {d: [r for task in t.all_tasks(d) for r in instruction_labels(d, task)]
            for d in DOMAINS}


@pytest.mark.parametrize("domain", DOMAINS)
def test_rows_reproduce_provenance_json(domain, reference, all_rows):
    ref = reference[domain]["rows"]
    ours = [{k: r[k] for k in REFERENCE_FIELDS} for r in all_rows[domain]]
    assert len(ours) == len(ref)
    for i, (a, b) in enumerate(zip(ours, ref)):
        assert a == b, (i, a, b)


@pytest.mark.parametrize("domain", DOMAINS)
def test_report_reproduces_provenance_json(domain, reference, all_rows):
    assert domain_report(all_rows[domain]) == reference[domain]


@pytest.mark.parametrize("domain", DOMAINS)
def test_rows_join_matching_leaves(domain, all_rows):
    leaves = [(str(task.id), g, w["name"], k, leaf.path, leaf.arg, leaf.gold)
              for task in t.all_tasks(domain) for g, w in enumerate(t.gold_writes(task, domain))
              for k, leaf in enumerate(compare_args(w["arguments"], None)[0])]
    ours = [(r["task"], r["gold_index"], r["tool"], r["leaf_index"], r["leaf"], r["arg"],
             r["value"]) for r in all_rows[domain]]
    assert ours == leaves


def test_effective_gold_keeps_gold_index_and_labels(all_rows):
    task = t.load_task("retail", "64")
    gold = effective_gold_writes("retail", task)
    rows = instruction_labels("retail", task, gold)
    assert [w["name"] for w in gold] != [w["name"] for w in t.gold_writes(task, "retail")]
    assert sorted({r["gold_index"] for r in rows}) == list(range(len(gold)))
    assert [r["tool"] for r in rows] == [w["name"] for g, w in enumerate(gold)
                                         for _ in compare_args(w["arguments"], None)[0]]
    full = {(r["tool"], r["leaf"]): r for r in all_rows["retail"] if r["task"] == "64"}
    for r in rows:
        assert {**r, "gold_index": None} == {**full[(r["tool"], r["leaf"])], "gold_index": None}


def test_no_gold_writes_no_rows():
    task = next(x for x in t.all_tasks("retail") if not t.gold_writes(x, "retail"))
    assert instruction_labels("retail", task) == []


@pytest.mark.parametrize("domain,fetched", [
    ("airline", {"tool": 25, "both": 9}),
    ("retail", {"tool": 0, "both": 6}),
])
def test_tool_source_counts_match_method(domain, fetched, all_rows):
    """FP2 method: high-info effective-gold leaves whose tool value is fetched, not preloaded.
    (Labels do not depend on the writes passed; test_effective_gold_keeps_gold_index_and_labels.)"""
    rows = [r for r in all_rows[domain]
            if not r["low_info"] and r["tool"] not in excluded_tools(domain, r["task"])]
    got = {lab: sum(r["label"] == lab and r["tool_source"] == "fetched" for r in rows)
           for lab in ("tool", "both")}
    assert got == fetched
    assert all((r["tool_source"] is None) == (not r["in_tool"]) for r in rows)


def test_customer_index_on_initial_db():
    from harness.episode import _resolve_user_id
    from harness.evaluation.provenance import customer_index

    task = t.load_task("retail", "64")
    ix = customer_index("retail", task)
    env = t.fresh_environment("retail")
    db = env.tools.db
    user = db.users[_resolve_user_id(task, env)]
    assert ix.user_id == user.user_id
    variants = {v for o in user.orders for it in db.orders[o].items
                for v in db.products[it.product_id].variants}
    assert set(ix.records) == ({("order", o) for o in user.orders}
                               | {("payment_method", p) for p in user.payment_methods}
                               | {("item", v) for v in variants})
    for o in user.orders:
        assert ("order", o) in ix.records_with(o)
    other = next(o for o in db.orders if o not in user.orders)
    assert ("order", other) not in ix.records_with(other)
