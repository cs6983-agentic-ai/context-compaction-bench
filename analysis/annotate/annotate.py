"""Annotation tooling (spec §6.12; FP2 §2.5 "Label validation", §2.6, §2.7; ticket fp4-1ey.4).

Leaf sample   150 high-information gold-write leaves of the study tasks, stratified with fixed
              quotas (LEAF_QUOTAS) that oversample paraphrase / derived / user / both; seeded.
              annotators/sheet.csv is blind to every automatic label; key.csv holds them.
              Each item has a self-contained HTML packet (annotators/packets/<item>.html).
Agreement     Cohen's κ (analysis/study/stats.py) between the two annotators and between each
              annotator and the labeler, per category (one-vs-rest) and overall; a category
              whose annotator-labeler κ is < 0.8 (or undefined) is flagged "fully hand-label";
              adjudication.csv lists every disagreement.
Failures      40 failed episodes (success == 0 in eval/episodes.csv), 8 per policy, for the
              error taxonomy (FAILURE_CODES, a proposal: FP2 and the spec name no codes).
Spot-check    20 episodes (10 per domain) for simulator errors (FP2 §2.7).

Guidelines for annotators: analysis/annotate/GUIDELINES.md. No network, no LLM; τ² is imported
lazily (sampling, sheets and κ are pure).
"""
import csv
import html
import json
import os
import random
from collections import Counter
from pathlib import Path

SEED = 20261207                       # as analysis/study/stats.weights

# --------------------------------------------------------------------------- #
# Leaf sample
# --------------------------------------------------------------------------- #
LEAF_LABELS = ("user", "tool", "both", "derived")       # provenance.INSTRUCTION_LABELS
# Strata, mutually exclusive, first match wins; quotas sum to 150. Study population
# (high-information leaves, 129 tasks): paraphrase 16, derived 14, user 14, both 134,
# tool-fetched 25, tool-preload 855. The three small strata are taken whole; both is
# oversampled ~3x and tool-fetched ~5x relative to tool-preload.
LEAF_QUOTAS = {"paraphrase": 16, "derived": 14, "user": 14, "both": 46, "tool-fetched": 10,
               "tool-preload": 50}
LEAF_STRATA = tuple(LEAF_QUOTAS)
YES_NO = ("yes", "no")

LEAF_SHEET_COLUMNS = ["item_id", "domain", "task", "tool", "leaf", "value", "packet",
                      "label", "paraphrase", "gold_defect", "notes"]
LEAF_KEY_COLUMNS = ["item_id", "domain", "task", "gold_index", "tool", "leaf_index", "leaf",
                    "arg", "value", "stratum", "label", "user_exact", "user_fuzzy",
                    "in_tool_gold_reads", "in_tool", "tool_source", "low_info"]


def stratum(row: dict) -> str:
    """The leaf's sampling stratum (LEAF_STRATA order, first match)."""
    if row["user_fuzzy"]:
        return "paraphrase"
    if row["label"] in ("derived", "user", "both"):
        return row["label"]
    return "tool-fetched" if row["tool_source"] == "fetched" else "tool-preload"


def allocate(available: dict, quotas: dict) -> dict:
    """min(quota, available) per stratum; each unit of shortfall goes to the stratum with the
    most unsampled items left (ties: quota order). Never more than is available."""
    take = {k: min(q, available.get(k, 0)) for k, q in quotas.items()}
    short = sum(quotas.values()) - sum(take.values())
    for _ in range(short):
        left = {k: available.get(k, 0) - take[k] for k in quotas}
        best = max(quotas, key=lambda k: left[k])        # max keeps the first of equals
        if left[best] <= 0:
            break
        take[best] += 1
    return take


def _task_key(task) -> tuple:
    s = str(task)
    return (0, int(s), s) if s.isdigit() else (1, 0, s)


def leaf_sort_key(r: dict) -> tuple:
    return (r["domain"], _task_key(r["task"]), r["gold_index"], r["leaf_index"])


def stratified_sample(rows: list, key, quotas: dict, rng: random.Random) -> list:
    """Per stratum (quota order), rng.sample of allocate()'s count from the rows in their
    given order; then the whole sample is shuffled."""
    groups = {k: [r for r in rows if key(r) == k] for k in quotas}
    take = allocate({k: len(v) for k, v in groups.items()}, quotas)
    out = []
    for k in quotas:
        out += rng.sample(groups[k], take[k])
    rng.shuffle(out)
    return out


def sample_leaves(rows: list, quotas: dict = None, seed: int = SEED) -> list[dict]:
    """The blind leaf sample. rows: instruction_labels rows with a `domain` field. Low-
    information leaves are dropped. Returns copies with `stratum` and `item_id` (L001...,
    in shuffled order); deterministic in (rows as a set, quotas, seed)."""
    quotas = LEAF_QUOTAS if quotas is None else quotas
    pool = sorted((dict(r, stratum=stratum(r)) for r in rows if not r["low_info"]),
                  key=leaf_sort_key)
    out = stratified_sample(pool, lambda r: r["stratum"], quotas, random.Random(seed))
    width = max(3, len(str(len(out))))
    for i, r in enumerate(out, start=1):
        r["item_id"] = f"L{i:0{width}d}"
    return out


def _cell(v) -> str:
    if v is None:
        return ""
    if isinstance(v, (dict, list)):
        return json.dumps(v, sort_keys=True)
    return str(v)


def write_csv(path, columns: list, rows: list) -> None:
    """CSV with exactly `columns` (missing keys → ""), None → "", lists/dicts as JSON, LF."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(columns)
        for r in rows:
            w.writerow([_cell(r.get(c)) for c in columns])


def read_csv(path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _value_text(v) -> str:
    return v if isinstance(v, str) else json.dumps(v)


def write_leaf_sheets(sample: list, out) -> None:
    """out/annotators/sheet.csv (blind; label columns empty) and out/key.csv (labeler)."""
    out = Path(out)
    sheet = [{"item_id": r["item_id"], "domain": r["domain"], "task": r["task"],
              "tool": r["tool"], "leaf": r["leaf"], "value": _value_text(r["value"]),
              "packet": f"packets/{r['item_id']}.html"} for r in sample]
    write_csv(out / "annotators" / "sheet.csv", LEAF_SHEET_COLUMNS, sheet)
    key = [dict(r, value=_value_text(r["value"])) for r in sample]
    write_csv(out / "key.csv", LEAF_KEY_COLUMNS, key)
