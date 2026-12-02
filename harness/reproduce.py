"""Reproduce committed numbers from pinned inputs (spec §8). P7 extends this to eval + analysis.

What can be reproduced before the sweep (P2):
  budgets  rebuild budgets/<model>.json from τ²'s reference trajectories with the pinned
           tokenizer: every task row and the step cap must equal the committed file
           (only the header's created_utc, git_sha and git_dirty may differ)
  replay   rerun the offline firing replay on the rebuilt budgets: the results (firing rate,
           request-before-first-fire, rounds) and the first-fire CSV must equal
           results/replay/<model>.json and .first_fire.csv (the header's git_sha may differ)

CLI (driven by `make reproduce`):
  python -m harness.reproduce budgets NEW.json COMMITTED.json
  python -m harness.reproduce replay NEW_STEM COMMITTED_STEM
Exit 0 when everything matches, 1 with the first differences.
"""

import argparse
import json
import pathlib

VOLATILE = {"created_utc", "git_sha", "git_dirty"}


def diff(a, b, path: str = "") -> list[str]:
    """JSON paths where `a` (new) and `b` (committed) differ."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b), key=str):
            if k not in a or k not in b:
                out.append(f"{path}/{k}: only in {'new' if k in a else 'committed'}")
            else:
                out += diff(a[k], b[k], f"{path}/{k}")
        return out
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in diff(x, y, f"{path}[{i}]")]
    return [] if a == b else [f"{path}: {a!r} != {b!r}"]


def _without(obj: dict, keys) -> dict:
    return {**obj, "header": {k: v for k, v in obj["header"].items() if k not in keys}}


def compare_budgets(new: dict, old: dict) -> list[str]:
    return diff(_without(new, VOLATILE), _without(old, VOLATILE))


def compare_replay(new: dict, old: dict) -> list[str]:
    return diff(_without(new, {"git_sha"}), _without(old, {"git_sha"}))


def _load(path) -> dict:
    return json.loads(pathlib.Path(path).read_text())


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Compare regenerated outputs with committed ones.")
    p.add_argument("kind", choices=["budgets", "replay"])
    p.add_argument("new")
    p.add_argument("committed")
    a = p.parse_args(argv)
    if a.kind == "budgets":
        new = _load(a.new)
        diffs = compare_budgets(new, _load(a.committed))
        what = (
            f"budgets: {sum(len(v) for v in new['tasks'].values())} tasks, "
            f"max_steps {new['header'].get('max_steps')}"
        )
    else:
        new = _load(a.new + ".json")
        diffs = compare_replay(new, _load(a.committed + ".json"))
        if (
            pathlib.Path(a.new + ".first_fire.csv").read_text()
            != pathlib.Path(a.committed + ".first_fire.csv").read_text()
        ):
            diffs.append("first_fire.csv differs")
        s = new["results"]["no_refetch"]["0.3"]["pooled"]
        what = (
            f"replay: firing {s['firing_rate']:.1%}, request before first fire (any) "
            f"{s['request_any_before_first_fire']:.1%}"
        )
    if diffs:
        print(f"NOT REPRODUCED ({a.kind}): {a.new} vs {a.committed}")
        for d in diffs[:20]:
            print("  " + d)
        return 1
    print(f"REPRODUCED {what} == {a.committed}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
