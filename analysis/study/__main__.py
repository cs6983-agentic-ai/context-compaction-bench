"""python -m analysis.study --run results/<run> [--run …]: figures, tables and report from the eval CSVs.

Spec §5 (layer 3 reads only CSVs), §6.11 (MUST figures and tables), §7 (data flow).

Reads   <run>/eval/episodes.csv (required) and <run>/eval/leaves.csv (optional; F3, P6 and A9
        need it) of every --run folder: seeds may sit in separate folders (one per sweep) and are
        merged; an episode id or (domain, task, seed, policy, r) cell found twice is an error,
        and leaves are used only when every folder has them. Several --run folders need --out.
        Also the exclusions file (analysis/study/exclusions.py: episode-level entries are applied
        to the CSVs, gold_write entries must match each <run>/eval/exclusions.json, block
        entries are passed to stats via W.excluded so they do not make a seed incomplete),
        and, with --verdicts, a verdict file for T9 and P5 instead of this run's hypotheses.json.
Writes  <out>/hypotheses.json (hypotheses.evaluate → hypotheses.to_json; only when episodes.csv
        has every hypotheses.Columns column), <out>/figures/F1_accuracy_vs_r, F3_provenance_crossover, F5_failure_types,
        F7_tokens_per_success and the presentation figures P1–P6 (analysis/study/present.py)
        (.png, .pdf, .csv), <out>/presentation.json (the facts behind P1–P6) and
        <out>/report.pdf (analysis/study/report.py; "interim" while --planned-seeds are
        pending), <out>/tables/T1_contrasts, T9_verdicts
        (.csv, .tex, .md), the GEE robustness tables T10_gee, T10_gee_models, T11_gee_contrasts
        (analysis/study/gee.py; outcomes whose columns are absent are skipped), T12_length_cuts
        (agent replies cut at the completion cap per condition, D48) and
        <out>/numbers.tex (analysis/study/numbers.py); <out> defaults to <run>/analysis.
        Everything is regenerated on each run.
One bootstrap weight matrix (stats.weights, default 2000 replicates, seed 20261207) serves every
figure and table, so all numbers are paired. Figures and contrasts use the seeds in which their
conditions are complete against the global task set (PREREG U15, review B2).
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
from analysis.study import present as pr
from analysis.study import report as rp
from analysis.study import stats


def _args(argv):
    ap = argparse.ArgumentParser(prog="python -m analysis.study",
                                 description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True, type=Path, action="append",
                    help="results/<run> (holds eval/*.csv); repeat to merge seeds from several "
                         "folders (then --out is required)")
    ap.add_argument("--out", type=Path, help="output directory (default <run>/analysis for one "
                                             "--run)")
    ap.add_argument("--n-boot", type=int, default=stats.DEFAULT_N_BOOT)
    ap.add_argument("--seed", type=int, default=stats.DEFAULT_SEED, help="bootstrap seed")
    ap.add_argument("--exclusions", type=Path,
                    help="exclusions file (default analysis/study/exclusions.json; PREREG §11)")
    ap.add_argument("--verdicts", type=Path,
                    help="T9 and P5 input (default: the <out>/hypotheses.json this run writes)")
    ap.add_argument("--planned-seeds", type=_seed_list, default=pr.PLANNED_SEEDS,
                    help="seeds the study plans, e.g. 1,2 (default); the report is 'interim' and "
                         "names the pending ones until all are analysed")
    return ap.parse_args(argv)


def _seed_list(text: str) -> tuple[int, ...]:
    try:
        return tuple(int(x) for x in text.split(",") if x.strip())
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected comma-separated seeds, got {text!r}")


CELL = ["domain", "task", "seed", "policy", "r"]


def _load(runs: list[Path]):
    """Episodes and leaves of every run folder, concatenated, and each folder's eval record.

    Seeds may be spread over folders (spec §7: one results/ folder per sweep); an episode id or
    a (domain, task, seed, policy, r) cell found twice is an error. leaves.csv is used only if
    every folder has one."""
    eps, lvs, recs = [], [], []
    for run in runs:
        evdir = run / "eval"
        if not (evdir / "episodes.csv").exists():
            sys.exit(f"error: {evdir / 'episodes.csv'} not found (run the evaluator first)")
        eps.append(pd.read_csv(evdir / "episodes.csv", dtype={"task": str}))
        lvs.append(pd.read_csv(evdir / "leaves.csv") if (evdir / "leaves.csv").exists() else None)
        rec_path = evdir / "exclusions.json"
        recs.append(json.loads(rec_path.read_text()) if rec_path.exists() else None)
    episodes = pd.concat(eps, ignore_index=True)
    twice = episodes["episode_id"][episodes["episode_id"].duplicated()]
    if len(twice):
        sys.exit(f"error: {len(twice)} episode ids are in more than one run folder "
                 f"(e.g. {twice.iloc[0]})")
    cells = episodes[CELL].astype(str)
    if cells.duplicated().any():
        first = cells[cells.duplicated()].iloc[0].tolist()
        sys.exit(f"error: condition cell {first} (domain, task, seed, policy, r) appears more "
                 f"than once across the run folders")
    leaves = None if any(lv is None for lv in lvs) else pd.concat(lvs, ignore_index=True)
    if len(runs) > 1:
        print(f"{len(runs)} run folders: seeds {sorted(episodes['seed'].unique().tolist())}")
    return episodes, leaves, recs


def _exclude(recs: list, path, episodes, leaves):
    """Apply the pre-registered exclusions (PREREG §11) to the CSVs: episode-level entries are
    re-applied (a no-op after run_eval), gold_write entries must match each run folder's
    eval/exclusions.json (`recs`). Returns (episodes, leaves, Exclusions, exclusion_numbers
    kwargs) and prints the counts."""
    excl = ex.load(path)
    try:
        for rec in recs:
            ex.check_gold_writes(excl, rec)
    except ValueError as e:
        sys.exit(f"error: {e}")
    episodes, dropped = ex.filter_episodes(episodes, excl)
    if leaves is not None and dropped:
        leaves = leaves[~leaves["episode_id"].isin(dropped)]
    by_eval = sum((rec or {}).get("n_excluded_episodes", 0) for rec in recs)
    gold = sum((rec or {}).get("n_excluded_gold_writes", 0) for rec in recs)
    print(f"exclusions ({len(excl.entries)} entries in {excl.path}): "
          f"{by_eval + len(dropped)} episodes excluded ({by_eval} by run_eval, {len(dropped)} "
          f"here), {gold} gold writes removed")
    tasks = len({(e["domain"], e["task"]) for e in excl.entries if e["scope"] == "task"})
    return episodes, leaves, excl, {"entries": len(excl.entries), "tasks": tasks,
                                    "episodes": by_eval + len(dropped), "gold_writes": gold}


def main(argv=None) -> int:
    a = _args(argv)
    if len(a.run) > 1 and a.out is None:
        sys.exit("error: several --run folders need --out (where the merged analysis goes)")
    episodes, leaves, recs = _load(a.run)
    out = a.out or a.run[0] / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    figs, tabs = out / "figures", out / "tables"

    episodes, leaves, excl, excluded = _exclude(recs, a.exclusions, episodes, leaves)
    df = fg.prepare(episodes, leaves)
    W = stats.weights(stats.tasks_by_domain(df), n_boot=a.n_boot, seed=a.seed,
                      excluded=excl.blocks())
    print(f"{len(df)} episodes, {len(W.tasks)} tasks, {W.n_boot} bootstrap replicates "
          f"(seed {W.seed})")

    fg.fig_accuracy(df, W, figs)
    if leaves is not None:
        fg.fig_provenance(df, W, figs)
    else:
        print("skip F3: no eval/leaves.csv")
    fg.fig_failures(df, W, figs)
    fg.fig_tokens_per_success(df, W, figs)
    t1 = fg.table_contrasts(df, W, tabs)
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
    verdicts = None
    if vpath is not None and vpath.exists():
        verdicts = json.loads(vpath.read_text())
        fg.table_verdicts(verdicts, tabs)
    else:
        print(f"skip T9, P5, P6: no verdicts "
              f"({vpath or 'the episode table lacks hypothesis columns'})")
    facts = pr.make_all(df, W, figs, t1=t1, verdicts=verdicts, planned=a.planned_seeds)
    (out / "presentation.json").write_text(json.dumps(facts, indent=2, allow_nan=False) + "\n")
    print(rp.build(out / "report.pdf", figs, facts))
    gee.run(df, tabs)
    print(f"{nb.write_run_numbers(df, W, out / 'numbers.tex', ev=ev, exclusions=excluded)}")
    for d in (figs, tabs):
        print(f"{d}: {', '.join(sorted(p.name for p in d.iterdir()))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
