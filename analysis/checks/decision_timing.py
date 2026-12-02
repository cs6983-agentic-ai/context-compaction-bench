"""Value-in-view and under-pressure shares by gold-write label (paper §Measures "Decision timing").

    uv run python -m analysis.checks.decision_timing --run results/<run> [--run ...]
                                                     [--keep-a2] [--exclusions FILE]
                                                     [--show EPISODE_ID ...] [--json OUT]

The diagnostics are read at the decision call: the call that issued the matched write or, for a
missing write, the episode's last call (PREREG §3; harness/evaluation/measures.py
decision_call). From <run>/eval/gold_writes.csv, compacting conditions only (policy L1-L4, i.e.
not L0), exclusions of the primary analysis applied (analysis/study/exclusions.json, rule A2
included; --keep-a2 keeps the A2 blocks), per label (correct, wrong-argument, missing):
  n                 gold writes
  in_view / n_view  value_in_context True among the gold writes where it is defined
  in_view_pct       100 * in_view / n_view;  not_in_view_pct = 100 - in_view_pct
  pressure_pct      100 * share with under_pressure True (all n)
--show prints, for each named episode, its gold writes (tool, label, agent call, decision call,
under_pressure, value_in_context) and its first compaction round (episodes.csv first_round_call).
Prints one JSON object; --json writes it too. Descriptive only: no analysis rule reads it.
"""

from __future__ import annotations

import argparse
import json
import sys

from analysis.checks import evalcsv

SHOW_GOLD = [
    "gold_index",
    "tool",
    "label",
    "agent_call_index",
    "decision_call",
    "under_pressure",
    "value_in_context",
]
SHOW_EPISODE = ["first_round_call", "n_model_calls", "termination", "accuracy"]


def _true(s):
    """Boolean column read from CSV (bool, or 'True'/'False' strings) == True."""
    return s.astype(str) == "True"


def by_label(gold) -> dict:
    """{label: counts} over the compacting conditions of a gold_writes table."""
    c = gold[gold["policy"] != "L0"]
    out = {}
    for label, g in c.groupby("label"):
        vc = g["value_in_context"].dropna()
        vc = vc[vc.astype(str) != ""]
        n_view, in_view = len(vc), int(_true(vc).sum())
        pct = round(100 * in_view / n_view, 2) if n_view else None
        out[label] = {
            "n": len(g),
            "in_view": in_view,
            "n_view": n_view,
            "in_view_pct": pct,
            "not_in_view_pct": None if pct is None else round(100 - pct, 2),
            "pressure_pct": round(100 * _true(g["under_pressure"]).mean(), 2),
        }
    return out


def _clean(v):
    """numpy scalar -> Python; NaN -> None (strict JSON)."""
    v = v.item() if hasattr(v, "item") else v
    return None if isinstance(v, float) and v != v else v


def show(gold, episodes, eid: str) -> dict:
    """The gold writes and timing columns of one episode."""
    g = gold[gold["episode_id"] == eid]
    e = episodes[episodes["episode_id"] == eid]
    if not len(e):
        raise SystemExit(f"error: episode {eid} not in the analysed episodes")
    row = e.iloc[0]
    return {
        "episode": {k: _clean(row[k]) for k in SHOW_EPISODE},
        "gold_writes": [{k: _clean(r[k]) for k in SHOW_GOLD} for _, r in g.iterrows()],
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    evalcsv.add_args(ap)
    ap.add_argument(
        "--show",
        action="append",
        default=[],
        metavar="EPISODE_ID",
        help="print this episode's gold writes and first compaction round",
    )
    ap.add_argument("--json", help="write the result here as well")
    a = ap.parse_args(argv)
    excl = evalcsv.exclusions(a.exclusions, a.keep_a2)
    gold, _ = evalcsv.read(a.run, "gold_writes", excl)
    out = {"runs": a.run, "keep_a2": a.keep_a2, "policies": "L1-L4", "by_label": by_label(gold)}
    if a.show:
        episodes, _ = evalcsv.read(a.run, "episodes", excl)
        out["show"] = {eid: show(gold, episodes, eid) for eid in a.show}
    print(json.dumps(out, indent=1, default=str))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1, default=str)
    return 0


if __name__ == "__main__":
    sys.exit(main())
