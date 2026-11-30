"""Full gold-write accuracy against τ²'s reward, per episode (paper §Measures "Accuracy and reward").

    uv run python -m analysis.checks.agreement --run results/<run> [--run ...]
                                               [--keep-a2] [--exclusions FILE] [--json OUT]

Reads <run>/eval/episodes.csv of every run folder and drops the episodes of the primary
analysis' exclusions (analysis/study/exclusions.json, rule A2 included; --keep-a2 keeps the A2
blocks). On the episodes left:
  n_episodes        episodes analysed (with the seeds-1+2 folders this is the interim count)
  agree_db          (accuracy == 1) == (db_reward == 1)
  agree_success     (accuracy == 1) == (success == 1)   (success adds airline's message checks)
Each db_reward disagreement gets one category, assigned in this order:
  acc_lt1_reward1   accuracy < 1 but db_reward 1 (a wrong argument τ² does not grade)
  step_cap          accuracy 1, reward 0, termination max_steps (τ² scores any non-stop end 0)
  extra_write       accuracy 1, reward 0, at least one extra write (extra_write == 1)
  item_order_bug    accuracy 1, reward 0, on retail 20/21/36/37/100 (the τ² item-order bug, D60;
                    analysis.study.sensitivity.TASKS)
  other             accuracy 1, reward 0, none of the above
step_cap_with_extra counts step-cap episodes that also made an extra write. The episode ids of
acc_lt1_reward1 and item_order_bug are listed. Prints one JSON object; --json writes it too.
Descriptive only: no analysis rule reads it.
"""

from __future__ import annotations

import argparse
import json
import sys

from analysis.checks import evalcsv
from analysis.study import sensitivity

CATEGORIES = ("acc_lt1_reward1", "step_cap", "extra_write", "item_order_bug", "other")
LISTED = ("acc_lt1_reward1", "item_order_bug")


def category(row) -> str:
    """The disagreement category of one episode whose full accuracy and db_reward disagree."""
    if not row["accuracy"] == 1.0:
        return "acc_lt1_reward1"
    if row["termination"] == "max_steps":
        return "step_cap"
    if row["extra_write"] == 1:
        return "extra_write"
    if row["domain"] == sensitivity.DOMAIN and str(row["task"]) in sensitivity.TASKS:
        return "item_order_bug"
    return "other"


def agreement(df) -> dict:
    """The counts above for an episodes table (exclusions already applied)."""
    n = len(df)
    acc1 = df["accuracy"] == 1.0
    agree_db = acc1 == (df["db_reward"] == 1.0)
    agree_success = acc1 == (df["success"] == 1.0)
    dis = df[~agree_db]
    cats = [category(r) for _, r in dis.iterrows()]
    counts = {c: cats.count(c) for c in CATEGORIES}
    step_extra = sum(c == "step_cap" and r["extra_write"] == 1
                     for c, (_, r) in zip(cats, dis.iterrows()))
    return {
        "n_episodes": n,
        "agree_db": int(agree_db.sum()),
        "agree_db_pct": round(100 * agree_db.sum() / n, 2) if n else None,
        "agree_success": int(agree_success.sum()),
        "agree_success_pct": round(100 * agree_success.sum() / n, 2) if n else None,
        "disagree_db": len(dis),
        "acc1_reward0": len(dis) - counts["acc_lt1_reward1"],
        "categories": counts,
        "step_cap_with_extra": int(step_extra),
        "episodes": {c: sorted(e for e, k in zip(dis["episode_id"], cats) if k == c)
                     for c in LISTED},
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    evalcsv.add_args(ap)
    ap.add_argument("--json", help="write the result here as well")
    a = ap.parse_args(argv)
    excl = evalcsv.exclusions(a.exclusions, a.keep_a2)
    df, dropped = evalcsv.read(a.run, "episodes", excl)
    out = {"runs": a.run, "keep_a2": a.keep_a2, "episodes_excluded": dropped, **agreement(df)}
    print(json.dumps(out, indent=1))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
