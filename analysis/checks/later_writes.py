"""Correct gold writes the agent later wrote again to the same record (paper §Measures "Later writes").

    uv run python -m analysis.checks.later_writes --run results/<run> [--run ...]
                                                  [--keep-a2] [--exclusions FILE] [--json OUT]

The matcher (harness/evaluation/matching.py) keeps the call with the fewest disagreeing leaves,
so a correct write that is later repeated, overwritten or cancelled stays correct and the later
call is labelled extra. This counts those cases from <run>/eval/gold_writes.csv and
agent_writes.csv, exclusions of the primary analysis applied (analysis/study/exclusions.json,
rule A2 included; --keep-a2 keeps the A2 blocks):
  a gold write labelled correct, issued at agent call c, counts if the same episode has a
  successful agent write (label matched or extra) labelled extra, at a call index > c, whose
  primary record (primary_value: order or reservation id) is the gold write's.
Prints n_writes, n_episodes and the episode ids as one JSON object; --json writes it too.
Descriptive only: no analysis rule reads it.
"""

from __future__ import annotations

import argparse
import json
import sys

from analysis.checks import evalcsv


def later_writes(gold, agent) -> dict:
    """{n_writes, n_episodes, episodes} for gold_writes / agent_writes tables (exclusions
    already applied)."""
    ok = agent[agent["label"].isin(["matched", "extra"])]
    correct = gold[gold["label"] == "correct"]
    n, eps = 0, set()
    for eid, calls in ok.groupby("episode_id"):
        for _, gw in correct[correct["episode_id"] == eid].iterrows():
            later = calls[(calls["call_index"] > gw["agent_call_index"])
                          & (calls["primary_value"] == gw["primary_value"])
                          & (calls["label"] == "extra")]
            if len(later):
                n += 1
                eps.add(eid)
    return {"n_writes": n, "n_episodes": len(eps), "episodes": sorted(eps)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    evalcsv.add_args(ap)
    ap.add_argument("--json", help="write the result here as well")
    a = ap.parse_args(argv)
    excl = evalcsv.exclusions(a.exclusions, a.keep_a2)
    gold, _ = evalcsv.read(a.run, "gold_writes", excl)
    agent, _ = evalcsv.read(a.run, "agent_writes", excl)
    out = {"runs": a.run, "keep_a2": a.keep_a2, **later_writes(gold, agent)}
    print(json.dumps(out, indent=1))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
