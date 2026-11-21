"""python -m analysis.study --run results/<run>: figures and tables from the eval CSVs.

Spec §5 (layer 3 reads only CSVs), §6.11 (MUST figures and tables), §7 (data flow).

Reads   <run>/eval/episodes.csv (required) and <run>/eval/leaves.csv (optional; F3 and A9 need it),
        plus a verdict file for T9 (default <out>/hypotheses.json, written by hypotheses.py).
Writes  <out>/figures/F1_accuracy_vs_r, F3_provenance_crossover, F5_failure_types,
        F7_tokens_per_success (.png, .pdf, .csv) and <out>/tables/T1_contrasts, T9_verdicts
        (.csv, .tex, .md), the GEE robustness tables T10_gee, T10_gee_models, T11_gee_contrasts
        (analysis/study/gee.py; outcomes whose columns are absent are skipped) and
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

from analysis.study import figures as fg
from analysis.study import gee
from analysis.study import numbers as nb
from analysis.study import stats


def _args(argv):
    ap = argparse.ArgumentParser(prog="python -m analysis.study",
                                 description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True, type=Path, help="results/<run> (holds eval/*.csv)")
    ap.add_argument("--out", type=Path, help="output directory (default <run>/analysis)")
    ap.add_argument("--n-boot", type=int, default=stats.DEFAULT_N_BOOT)
    ap.add_argument("--seed", type=int, default=stats.DEFAULT_SEED, help="bootstrap seed")
    ap.add_argument("--verdicts", type=Path, help="T9 input (default <out>/hypotheses.json)")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    a = _args(argv)
    ev = a.run / "eval"
    if not (ev / "episodes.csv").exists():
        sys.exit(f"error: {ev / 'episodes.csv'} not found (run the evaluator first)")
    out = a.out or a.run / "analysis"
    figs, tabs = out / "figures", out / "tables"

    episodes = pd.read_csv(ev / "episodes.csv", dtype={"task": str})
    leaves = pd.read_csv(ev / "leaves.csv") if (ev / "leaves.csv").exists() else None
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

    vpath = a.verdicts or out / "hypotheses.json"
    if vpath.exists():
        fg.table_verdicts(json.loads(vpath.read_text()), tabs)
    else:
        print(f"skip T9: no verdict file {vpath}")
    gee.run(df, tabs)
    print(f"{nb.write_run_numbers(df, W, out / 'numbers.tex')}")
    for d in (figs, tabs):
        print(f"{d}: {', '.join(sorted(p.name for p in d.iterdir()))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
