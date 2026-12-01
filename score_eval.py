"""Score saved run records: a per-condition summary from each run's eval CSVs. No model calls.

    python score_eval.py results/2026-11-24-pilot-qwen3.5-9b
    python score_eval.py results/2026-11-25-core-qwen3.5-9b-seed1-dtai \\
        --tasks-from results/2026-11-24-pilot-qwen3.5-9b
    python score_eval.py results/2026-11-24-pilot-qwen3.5-9b --out out/rescored   # re-grade traces
    python score_eval.py results/2026-11-25-core-qwen3.5-9b-seed1-dtai \\
        results/2026-11-25-core-qwen3.5-9b-seed2 results/2026-11-26-core-qwen3.5-9b-seed3-dtai \\
        --analysis --out out/final-check                                           # full analysis

(Not to be confused with harness/evaluation/run_eval.py, the grader that writes the eval CSVs;
the root run_eval.py runs episodes.)

Input: <run>/eval/episodes.csv (one row per graded episode, written by
`python -m harness.evaluation.run_eval`, i.e. `make eval`) and <run>/attempts.csv (wall time).
The committed eval/ CSVs are read, never written. When a run has no eval/episodes.csv, or --out
is given, the traces are graded again with harness.evaluation.run_eval into <out>/<run name>/eval
(default <out>: out/score_eval), never into results/.

Exclusions: the pre-registered ones in analysis/study/exclusions.json (PREREG §11, amendment A2),
applied the way `python -m analysis.study` applies them to the CSVs (primary analysis): every
episode of an excluded task or (task, seed) block is dropped in every condition.

Columns, per condition (L0, then each policy at each r) and over all episodes:
  episodes            graded episodes after exclusions
  by customer         episodes the simulated customer ended (termination user_stop), k/n
  success %           mean of the τ² task success (0/1)
  accuracy %          mean over episodes of correct ÷ expected (gold) writes
  missing %           missing ÷ gold writes, pooled over the condition's gold writes
  wrong-arg %         wrong-argument ÷ gold writes, pooled
  rounds              mean compaction rounds per episode
  time s              mean wall time per episode (attempts.csv, the attempt that finished)
  tokens k            mean agent_tokens per episode, thousands (agent + summarizer, prompt +
                      completion: harness/evaluation/measures.py already adds the summarizer in)
Percentages are rounded half-up to one decimal.

--analysis runs `python -m analysis.study` (the same as `make analysis`) on the given runs, with
its output in <out>/analysis (default out/score_eval/analysis).
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from analysis.study import exclusions as excl_mod

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
DEFAULT_OUT = Path("out/score_eval")


# --- loading -----------------------------------------------------------------------------------

def _inside_results(path: Path) -> bool:
    try:
        path.resolve().relative_to(RESULTS.resolve())
        return True
    except ValueError:
        return False


def regrade(run: Path, out: Path, exclusions: str | None = None) -> Path:
    """Grade the run's traces again with harness.evaluation.run_eval into <out>/<run name>/eval
    and mirror the rest of the run folder there (symlinks), so that the result is a run folder
    `python -m analysis.study` can read. Returns that folder."""
    from harness.config import quiet_logs
    from harness.evaluation import run_eval as grader   # needs the τ² clone (make setup)

    quiet_logs()   # τ² logs every tool call at DEBUG

    mirror = out / run.resolve().name
    if _inside_results(mirror):
        sys.exit(f"error: --out {out} is under results/ (frozen data); pick another folder")
    mirror.mkdir(parents=True, exist_ok=True)
    for entry in run.iterdir():
        if entry.name == "eval" or entry.name.startswith("analysis"):
            continue
        link = mirror / entry.name
        if not link.exists() and not link.is_symlink():
            link.symlink_to(entry.resolve())
    argv = ["--run", str(run), "--out", str(mirror / "eval")]
    if exclusions:
        argv += ["--exclusions", exclusions]
    if grader.main(argv) != 0:
        sys.exit(f"error: grading {run} failed")
    return mirror


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def wall_times(run: Path) -> dict[str, float]:
    """episode_id -> seconds of the attempt that finished it (status done; else the last one), from
    <run>/attempts.csv, else the per-job runs/*/attempts.csv."""
    paths = [run / "attempts.csv"] if (run / "attempts.csv").exists() else \
        sorted(run.glob("runs/*/attempts.csv"))       # not merged by make collect yet
    out: dict[str, float] = {}
    done: set[str] = set()
    for row in (row for p in paths for row in read_csv(p)):
        eid, secs = row["episode_id"], row.get("seconds", "")
        if secs == "" or eid in done:
            continue
        out[eid] = float(secs)
        if row.get("status") == "done":
            done.add(eid)
    return out


def task_set(run: Path) -> set[tuple[str, str]]:
    """(domain, task) of every episode in a run: its eval/episodes.csv, else its trace names."""
    csv_path = run / "eval" / "episodes.csv"
    if csv_path.exists():
        return {(r["domain"], r["task"]) for r in read_csv(csv_path)}
    from analysis.study.__main__ import _parse_eid   # the analysis's own episode-id parser

    keys = {_parse_eid(p.name.removesuffix(".trace.jsonl.gz"))
            for p in (run / "episodes").glob("*.trace.jsonl.gz")}
    return {(d, t) for d, t, _ in keys - {None}}


# --- summary -----------------------------------------------------------------------------------

def condition(row: dict) -> str:
    return "L0" if row["policy"] == "L0" else f"{row['policy']} r={float(row['r']):g}"


def _order(name: str):
    policy, _, r = name.partition(" r=")
    return (policy, float(r) if r else 0.0)


def _num(rows, key):
    return [float(r[key]) for r in rows if r.get(key, "") != ""]


def _mean(xs):
    return sum(xs) / len(xs) if xs else None


def half_up(x, places: int = 1) -> str:
    if x is None:
        return "-"
    q = Decimal(1).scaleb(-places)
    return str(Decimal(repr(x)).quantize(q, rounding=ROUND_HALF_UP))


def summarize(rows: list[dict], secs: dict[str, float]) -> dict:
    gold = sum(_num(rows, "n_gold_writes"))
    times = [secs[r["episode_id"]] for r in rows if r["episode_id"] in secs]
    tokens = _mean(_num(rows, "agent_tokens"))
    pct = lambda v: None if v is None else 100 * v
    return {
        "episodes": len(rows),
        "by_customer": sum(r["termination"] == "user_stop" for r in rows),
        "success": pct(_mean(_num(rows, "success"))),
        "accuracy": pct(_mean(_num(rows, "accuracy"))),
        "missing": 100 * sum(_num(rows, "n_missing")) / gold if gold else None,
        "wrong_arg": 100 * sum(_num(rows, "n_wrong_argument")) / gold if gold else None,
        "gold_writes": int(gold),
        "rounds": _mean(_num(rows, "rounds")),
        "time": _mean(times),
        "tokens_k": None if tokens is None else tokens / 1000,
    }


HEADER = (f"{'condition':<10}{'episodes':>9}{'by customer':>13}{'success %':>11}"
          f"{'accuracy %':>12}{'missing %':>11}{'wrong-arg %':>13}{'rounds':>8}{'time s':>8}"
          f"{'tokens k':>10}")


def format_row(name: str, s: dict) -> str:
    return (f"{name:<10}{s['episodes']:>9}{s['by_customer']:>8}/{s['episodes']:<4}"
            f"{half_up(s['success']):>11}{half_up(s['accuracy']):>12}{half_up(s['missing']):>11}"
            f"{half_up(s['wrong_arg']):>13}{half_up(s['rounds']):>8}{half_up(s['time']):>8}"
            f"{half_up(s['tokens_k']):>10}")


def table(rows: list[dict], secs: dict[str, float]) -> list[tuple[str, dict]]:
    groups: dict[str, list] = defaultdict(list)
    for r in rows:
        groups[condition(r)].append(r)
    out = [(name, summarize(groups[name], secs)) for name in sorted(groups, key=_order)]
    return out + [("All", summarize(rows, secs))]


def load_run(run: Path, out: Path | None, exclusions: str | None) -> tuple[Path, list[dict]]:
    """(folder whose eval/ was read, episode rows)."""
    if out is None and (run / "eval" / "episodes.csv").exists():
        return run, read_csv(run / "eval" / "episodes.csv")
    if not (run / "episodes").is_dir():
        sys.exit(f"error: {run} has neither eval/episodes.csv nor episodes/ to grade")
    folder = regrade(run, out or DEFAULT_OUT, exclusions)
    return folder, read_csv(folder / "eval" / "episodes.csv")


def load_exclusions(path: str | None):
    try:
        return excl_mod.load(path)
    except (OSError, ValueError) as e:      # missing file, bad JSON, invalid entry
        sys.exit(f"error: cannot read exclusions file {path or excl_mod.DEFAULT_PATH}: {e}")


def score(run: Path, out: Path | None = None, tasks_from: Path | None = None,
          exclusions: str | None = None, echo=print) -> tuple[Path, list[tuple[str, dict]]]:
    ex = load_exclusions(exclusions)
    if not run.is_dir():
        sys.exit(f"error: run folder {run} not found")
    keep = None
    if tasks_from is not None:
        if not tasks_from.is_dir():
            sys.exit(f"error: --tasks-from {tasks_from} is not a run folder")
        keep = task_set(tasks_from)
        if not keep:
            sys.exit(f"error: --tasks-from {tasks_from} has no episodes (no eval/episodes.csv "
                     f"rows and no episodes/*.trace.jsonl.gz)")
    folder, rows = load_run(run, out, exclusions)
    echo(f"{run}: {len(rows)} graded episodes in {folder / 'eval' / 'episodes.csv'}")
    if keep is not None:
        rows = [r for r in rows if (r["domain"], r["task"]) in keep]
        echo(f"  restricted to the {len(keep)} (domain, task) pairs of {tasks_from}: "
             f"{len(rows)} episodes")
    dropped: dict = defaultdict(int)
    kept = []
    for r in rows:
        e = ex.drops_episode(r["domain"], r["task"], r["seed"])
        if e is None:
            kept.append(r)
        else:
            dropped[(e["rule"], e["domain"], e["task"], r["seed"])] += 1
    blocks = ", ".join(f"{rule} {d} {t} seed {s}" for rule, d, t, s in sorted(dropped))
    echo(f"  exclusions ({ex.path}): {sum(dropped.values())} episodes excluded"
         + (f" ({blocks})" if blocks else ""))
    if not kept:
        sys.exit(f"error: no episodes of {run} are left to score")
    tasks = {(r["domain"], r["task"]) for r in kept}
    echo(f"  {len(kept)} episodes, {len(tasks)} task{'' if len(tasks) == 1 else 's'}")
    return folder, table(kept, wall_times(run))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs", nargs="+", type=Path, help="results/<run> folders")
    ap.add_argument("--out", type=Path, help="grade the traces again into <out>/<run name>/eval "
                    f"(also where --analysis writes; default {DEFAULT_OUT})")
    ap.add_argument("--tasks-from", type=Path, help="keep only the (domain, task) pairs of "
                    "this run, e.g. the 20-task pilot")
    ap.add_argument("--exclusions", help="exclusions file (default analysis/study/exclusions.json)")
    ap.add_argument("--analysis", action="store_true", help="also run python -m analysis.study "
                    "(make analysis) on the runs, into <out>/analysis")
    a = ap.parse_args(argv)
    if a.out is not None and _inside_results(a.out):
        sys.exit(f"error: --out {a.out} is under results/ (frozen data); pick another folder")

    folders = []
    for run in a.runs:
        folder, rows = score(run, a.out, a.tasks_from, a.exclusions)
        folders.append(folder)
        gold = {s["gold_writes"] for name, s in rows if name != "All"}
        if len(gold) == 1:
            print(f"  gold writes per condition: {gold.pop()}")
        print(HEADER)
        for name, s in rows:
            print(format_row(name, s))
        print()

    if a.analysis:
        from analysis.study.__main__ import main as analysis_main

        out = (a.out or DEFAULT_OUT) / "analysis"
        argv = [x for f in folders for x in ("--run", str(f))] + ["--out", str(out)]
        if a.exclusions:
            argv += ["--exclusions", a.exclusions]
        print("python -m analysis.study " + " ".join(argv), flush=True)
        return analysis_main(argv)
    return 0


if __name__ == "__main__":
    sys.exit(main())
