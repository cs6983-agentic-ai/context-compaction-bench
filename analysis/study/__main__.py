"""python -m analysis.study --run results/<run>: figures and tables from the eval CSVs.

Spec §5 (layer 3 reads only CSVs), §6.11 (MUST figures and tables), §7 (data flow).

Reads   <run>/eval/episodes.csv (required) and <run>/eval/leaves.csv (optional; F3 and A9 need it),
        the exclusions file (analysis/study/exclusions.py: episode-level entries are applied to
        the CSVs, gold_write entries must match <run>/eval/exclusions.json),
        and, with --verdicts, a verdict file for T9 instead of this run's hypotheses.json.
Writes  <out>/hypotheses.json (hypotheses.evaluate → hypotheses.to_json; only when episodes.csv
        has every hypotheses.Columns column), <out>/figures/F1_accuracy_vs_r, F3_provenance_crossover, F5_failure_types,
        F7_tokens_per_success (.png, .pdf, .csv) and <out>/tables/T1_contrasts, T9_verdicts
        (.csv, .tex, .md), the GEE robustness tables T10_gee, T10_gee_models, T11_gee_contrasts
        (analysis/study/gee.py; outcomes whose columns are absent are skipped), T12_length_cuts
        (agent replies cut at the completion cap per condition, D48) and
        <out>/numbers.tex (analysis/study/numbers.py); <out> defaults to <run>/analysis.
        Everything is regenerated on each run.
One bootstrap weight matrix (stats.weights, default 2000 replicates, seed 20261207) serves every
figure and table, so all numbers are paired.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from analysis.study import exclusions as ex
from analysis.study import figures as fg
from analysis.study import gee
from analysis.study import hypotheses as hy
from analysis.study import numbers as nb
from analysis.study import stats


def _args(argv):
    ap = argparse.ArgumentParser(prog="python -m analysis.study",
                                 description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True, type=Path, help="results/<run> (holds eval/*.csv)")
    ap.add_argument("--out", type=Path, help="output directory (default <run>/analysis)")
    ap.add_argument("--n-boot", type=int, default=stats.DEFAULT_N_BOOT)
    ap.add_argument("--seed", type=int, default=stats.DEFAULT_SEED, help="bootstrap seed")
    ap.add_argument("--exclusions", type=Path,
                    help="exclusions file (default analysis/study/exclusions.json; PREREG §11)")
    ap.add_argument("--verdicts", type=Path,
                    help="T9 input (default: the <out>/hypotheses.json this run writes)")
    return ap.parse_args(argv)


def _exclude(evdir: Path, path, episodes, leaves):
    """Apply the pre-registered exclusions (PREREG §11) to the CSVs: episode-level entries are
    re-applied (a no-op after run_eval), gold_write entries must match eval/exclusions.json.
    Returns (episodes, leaves, exclusion_numbers kwargs) and prints the counts."""
    excl = ex.load(path)
    rec_path = evdir / "exclusions.json"
    rec = json.loads(rec_path.read_text()) if rec_path.exists() else None
    try:
        ex.check_gold_writes(excl, rec)
    except ValueError as e:
        sys.exit(f"error: {e}")
    episodes, dropped = ex.filter_episodes(episodes, excl)
    if leaves is not None and dropped:
        leaves = leaves[~leaves["episode_id"].isin(dropped)]
    by_eval = (rec or {}).get("n_excluded_episodes", 0)
    gold = (rec or {}).get("n_excluded_gold_writes", 0)
    print(f"exclusions ({len(excl.entries)} entries in {excl.path}): "
          f"{by_eval + len(dropped)} episodes excluded ({by_eval} by run_eval, {len(dropped)} "
          f"here), {gold} gold writes removed")
    tasks = len({(e["domain"], e["task"]) for e in excl.entries if e["scope"] == "task"})
    return episodes, leaves, {"entries": len(excl.entries), "tasks": tasks,
                              "episodes": by_eval + len(dropped), "gold_writes": gold}


def main(argv=None) -> int:
    a = _args(argv)
    evdir = a.run / "eval"
    if not (evdir / "episodes.csv").exists():
        sys.exit(f"error: {evdir / 'episodes.csv'} not found (run the evaluator first)")
    out = a.out or a.run / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    figs, tabs = out / "figures", out / "tables"

    episodes = pd.read_csv(evdir / "episodes.csv", dtype={"task": str})
    leaves = pd.read_csv(evdir / "leaves.csv") if (evdir / "leaves.csv").exists() else None
    episodes, leaves, excluded = _exclude(evdir, a.exclusions, episodes, leaves)
    df = fg.prepare(episodes, leaves)
    W = stats.weights(stats.tasks_by_domain(df), n_boot=a.n_boot, seed=a.seed)
    print(f"{len(df)} episodes, {len(W.tasks)} tasks, {W.n_boot} bootstrap replicates "
          f"(seed {W.seed})")

    fg.fig_accuracy(df, W, figs)
    if leaves is not None:
        fg.fig_provenance(df, W, figs)
    else:
        print("skip F3: no eval/leaves.csv")
    fg.fig_failures(df, W, figs)
    fg.fig_tokens_per_success(df, W, figs)
    fg.table_contrasts(df, W, tabs)
    if fg.table_length_cuts(df, tabs) is None:
        print("skip T12: episodes.csv has no agent_length_cuts (evaluated before D48)")

    ev = nb.from_table(df, W)          # one Evaluation feeds hypotheses.json, T9, numbers.tex
    hpath = out / "hypotheses.json"
    if ev is not None:
        hpath.write_text(json.dumps(hy.to_json(ev, boot=(W.n_boot, W.seed)), indent=2,
                                    allow_nan=False) + "\n")
        print(hpath)
    elif hpath.exists():
        print(f"{hpath} is stale (no verdicts this run); T9 does not read it")
    vpath = a.verdicts or (hpath if ev is not None else None)
    if vpath is not None and vpath.exists():
        fg.table_verdicts(json.loads(vpath.read_text()), tabs)
    else:
        print(f"skip T9: no verdicts ({vpath or 'the episode table lacks hypothesis columns'})")
    gee.run(df, tabs)
    print(f"{nb.write_run_numbers(df, W, out / 'numbers.tex', ev=ev, exclusions=excluded)}")
    for d in (figs, tabs):
        print(f"{d}: {', '.join(sorted(p.name for p in d.iterdir()))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
