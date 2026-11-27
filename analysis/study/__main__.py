"""python -m analysis.study --run results/<run> [--run …]: figures, tables and report from the eval CSVs.

Spec §5 (layer 3 reads only CSVs), §6.11 (MUST figures and tables), §7 (data flow).

Reads   <run>/eval/episodes.csv (required) and <run>/eval/leaves.csv (optional; F3, P6 and A9
        need it) of every --run folder: seeds may sit in separate folders (one per sweep) and are
        merged; an episode id or (domain, task, seed, policy, r) cell found twice is an error,
        and leaves are used only when every folder has them. Several --run folders need --out.
        Also the exclusions file (analysis/study/exclusions.py: episode-level entries are applied
        to the CSVs, gold_write entries must match each <run>/eval/exclusions.json, block
        entries are passed to stats via W.excluded so they do not make a seed incomplete),
        the study manifest named in each <run>/runs/*/run.json (or --manifest): its tasks minus
        whole-task exclusions are the global task set every seed must cover (review B2),
        and, with --verdicts, a verdict file for T9 and P5 instead of this run's hypotheses.json.
Seeds   A seed enters the analysis only if it is complete AS A WHOLE (amendment A2): every
        manifest task, minus excluded blocks, in every study condition. An incomplete seed (e.g.
        a partly run seed 3) is dropped from everything, and the output says so. Each contrast
        then uses the seeds in which its conditions are complete (PREREG U15).
Variants The PRIMARY analysis applies every exclusion, rule A2 (zero-call blocks) included.
        --keep-a2 runs the SENSITIVITY analysis with the A2 blocks kept; its default <out> is
        <run>/analysis-keepA2, its numbers.tex macros are prefixed KeepAtwo, its figure notes and
        report say "Sensitivity: A2 blocks kept", and <out>/scope.json records the variant.
Writes  <out>/hypotheses.json (hypotheses.evaluate → hypotheses.to_json; only when episodes.csv
        has every hypotheses.Columns column), <out>/figures/F1_accuracy_vs_r, F3_provenance_crossover, F5_failure_types,
        F7_tokens_per_success and the presentation figures P1–P6 (analysis/study/present.py)
        (.png, .pdf, .csv), <out>/presentation.json (the facts behind P1–P6) and
        <out>/report.pdf (analysis/study/report.py; "interim" while --planned-seeds are
        pending), <out>/tables/T1_contrasts, T9_verdicts
        (.csv, .tex, .md), the GEE robustness tables T10_gee, T10_gee_models, T11_gee_contrasts
        (analysis/study/gee.py; outcomes whose columns are absent are skipped), T12_length_cuts
        (agent replies cut at the completion cap per condition, D48) and
        <out>/numbers.tex (analysis/study/numbers.py), <out>/scope.json (variant, exclusions
        applied, seeds used and dropped, task set); <out> defaults to <run>/analysis.
        Everything is regenerated on each run.
Merging seeds: pass one --run per sweep folder, e.g. for seeds 1, 2 and 3
    python -m analysis.study --run results/<seed1> --run results/<seed2> --run results/<seed3> \
        --out results/<merged>/analysis            (make analysis RUN="a b c" ANALYSIS_OUT=...)
    and the same with --keep-a2 --out results/<merged>/analysis-keepA2 for the sensitivity run.
One bootstrap weight matrix (stats.weights, default 2000 replicates, seed 20261207) serves every
figure and table, so all numbers are paired. Figures and contrasts use the seeds in which their
conditions are complete against the global task set (PREREG U15, review B2).
"""

from __future__ import annotations

import argparse
import json
import re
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
                    help="seeds the study plans (default "
                         f"{','.join(map(str, pr.PLANNED_SEEDS))}); the report is 'interim' and "
                         "names the pending ones until all are analysed")
    ap.add_argument("--keep-a2", action="store_true",
                    help="sensitivity analysis: keep the blocks of exclusion rule A2 (zero-call "
                         "blocks); default <out> <run>/analysis-keepA2, macros prefixed KeepAtwo")
    ap.add_argument("--manifest", type=Path,
                    help="study manifest whose tasks every seed must cover (default: the one "
                         "named in each <run>/runs/*/run.json)")
    return ap.parse_args(argv)


PRIMARY, SENSITIVITY = "primary", "sensitivity"
SENSITIVITY_LABEL = "Sensitivity: A2 blocks kept"
SENSITIVITY_PREFIX = "KeepAtwo"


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


_EID = re.compile(r"^(?P<domain>[a-z]+)_(?P<task>.+)_L\d_r[0-9.]+_s(?P<seed>\d+)$")


def _exclude(recs: list, path, episodes, leaves, keep_a2: bool = False):
    """Apply the pre-registered exclusions (PREREG §11) to the CSVs: episode-level entries are
    re-applied (a no-op after run_eval, except rule A2, which only the analysis applies),
    gold_write entries must match each run folder's eval/exclusions.json (`recs`). keep_a2:
    the sensitivity analysis, A2 entries are not applied. Returns (episodes, leaves,
    Exclusions applied, exclusion_numbers kwargs, {rule: blocks}) and prints the counts."""
    full = ex.load(path)
    excl = full.without({"A2"}) if keep_a2 else full
    try:
        for rec in recs:
            ex.check_gold_writes(excl, rec)
    except ValueError as e:
        sys.exit(f"error: {e}")
    if keep_a2:     # CSVs from an evaluator that dropped A2 blocks cannot give the sensitivity
        a2_ids = [i for rec in recs for i in (rec or {}).get("excluded_episodes", [])
                  if (m := _EID.match(i)) and full.drops_episode(
                      m["domain"], m["task"], m["seed"]) and not excl.drops_episode(
                      m["domain"], m["task"], m["seed"])]
        if a2_ids:
            sys.exit(f"error: eval/ dropped {len(a2_ids)} episodes of A2 blocks (e.g. "
                     f"{a2_ids[0]}): run make eval again to evaluate them")
    rules = [None if (e := excl.drops_episode(d, t, s)) is None else e["rule"]
             for d, t, s in zip(episodes["domain"], episodes["task"], episodes["seed"])]
    a2_here = sum(r == "A2" for r in rules)
    episodes, dropped = ex.filter_episodes(episodes, excl)
    if leaves is not None and dropped:
        leaves = leaves[~leaves["episode_id"].isin(dropped)]
    by_eval = sum((rec or {}).get("n_excluded_episodes", 0) for rec in recs)
    gold = sum((rec or {}).get("n_excluded_gold_writes", 0) for rec in recs)
    blocks: dict = {}
    for e in excl.entries:
        if e["scope"] == "block":
            blocks[e["rule"]] = blocks.get(e["rule"], 0) + 1
    a2_kept = sum(e["rule"] == "A2" for e in full.entries) if keep_a2 else 0
    print(f"exclusions ({len(excl.entries)} entries applied from {excl.path}): "
          f"{by_eval + len(dropped)} episodes excluded ({by_eval} by run_eval, {len(dropped)} "
          f"here), {gold} gold writes removed; blocks by rule {blocks or 'none'}")
    print(f"rule A2: {blocks.get('A2', 0)} blocks, {a2_here} episodes excluded" if not keep_a2
          else f"rule A2: {a2_kept} blocks KEPT ({SENSITIVITY_LABEL.lower()})")
    tasks = len({(e["domain"], e["task"]) for e in excl.entries if e["scope"] == "task"})
    return episodes, leaves, excl, {
        "entries": len(excl.entries), "tasks": tasks, "blocks": len(excl.blocks()),
        "episodes": by_eval + len(dropped), "gold_writes": gold,
        "a2_blocks": blocks.get("A2", 0), "a2_episodes": a2_here,
        "variant": SENSITIVITY if keep_a2 else PRIMARY}, {"blocks": blocks, "a2_kept": a2_kept}


def _manifests(runs: list[Path], given: Path | None) -> list[Path]:
    """The study manifest(s): --manifest, else every manifest.path in <run>/runs/*/run.json
    (relative to the repo root)."""
    if given is not None:
        return [given]
    paths = []
    for run in runs:
        for rj in sorted(run.glob("runs/*/run.json")):
            mp = Path(json.loads(rj.read_text())["manifest"]["path"])
            mp = mp if mp.is_absolute() else ex.ROOT / mp
            if mp not in paths:
                paths.append(mp)
    return paths


def _study_design(runs: list[Path], given: Path | None, excl: ex.Exclusions):
    """(global task set, study conditions, source): the manifest's (domain, task) minus whole-task
    exclusions and its conditions (review B2); (None, None, note) when no manifest is found
    (the task set is then every task with an episode in any seed). Manifests of several
    folders must agree on tasks and conditions."""
    from harness import sweep    # τ² (task ids) is needed only here

    paths = _manifests(runs, given)
    if not paths:
        return None, None, "no manifest found: global task set = tasks with episodes in any seed"
    designs = set()
    for p in paths:
        m = sweep.load_manifest(p)
        conds = tuple(stats.Cond("L0") if pol == "L0" else stats.Cond(pol, r)
                      for pol, r in sweep.conditions(m))
        designs.add((frozenset((d, str(t)) for d, t in sweep.study_tasks(m)), conds))
    if len(designs) != 1:
        sys.exit(f"error: the run folders' manifests {[str(p) for p in paths]} differ in tasks "
                 f"or conditions")
    tasks, conds = designs.pop()
    whole = {(e["domain"], e["task"]) for e in excl.entries if e["scope"] == "task"}
    shown = ", ".join(str(p.relative_to(ex.ROOT)) if p.is_relative_to(ex.ROOT) else str(p)
                      for p in paths)
    return frozenset(tasks - whole), list(conds), f"manifest {shown}"


def _whole_seeds(df, leaves, expected, conds, excl):
    """Keep only the seeds complete as a whole (amendment A2); print and return the dropped."""
    if expected is not None:
        outside = set(zip(df["domain"], df["task"].astype(str))) - expected
        if outside:
            sys.exit(f"error: {len(outside)} (domain, task) with episodes are not in the study "
                     f"task set (e.g. {sorted(outside)[0]})")
    conds = conds or fg.conditions(df)
    keep, dropped = stats.whole_seeds(df, conds, excl.blocks(), expected)
    for s, gaps in dropped.items():
        print(f"seed {s} dropped as incomplete: {gaps} (domain, task, condition) cells missing "
              f"of the study design ({len(conds)} conditions)")
    if not keep:
        sys.exit("error: no seed is complete (every study task, minus excluded blocks, in every "
                 "condition)")
    if dropped:
        gone = df.loc[~df["seed"].isin(keep), "episode_id"]
        df = df[df["seed"].isin(keep)]
        if leaves is not None:
            leaves = leaves[~leaves["episode_id"].isin(gone)]
    return df, leaves, keep, dropped


def main(argv=None) -> int:
    a = _args(argv)
    if len(a.run) > 1 and a.out is None:
        sys.exit("error: several --run folders need --out (where the merged analysis goes)")
    variant = SENSITIVITY if a.keep_a2 else PRIMARY
    episodes, leaves, recs = _load(a.run)
    out = a.out or a.run[0] / ("analysis-keepA2" if a.keep_a2 else "analysis")
    scope_path = out / "scope.json"
    if scope_path.exists() and json.loads(scope_path.read_text()).get("variant") != variant:
        sys.exit(f"error: {out} holds the other analysis variant; pass another --out")
    out.mkdir(parents=True, exist_ok=True)
    figs, tabs = out / "figures", out / "tables"
    print(f"analysis variant: {variant}" + (f" ({SENSITIVITY_LABEL})" if a.keep_a2 else
                                            " (every exclusion applied, A2 included)"))

    episodes, leaves, excl, excluded, by_rule = _exclude(recs, a.exclusions, episodes, leaves,
                                                         keep_a2=a.keep_a2)
    expected, design_conds, task_source = _study_design(a.run, a.manifest, excl)
    print(f"global task set: {task_source}" + ("" if expected is None else
                                               f" ({len(expected)} tasks)"))
    df = fg.prepare(episodes, leaves)
    df, leaves, seeds, dropped = _whole_seeds(df, leaves, expected, design_conds, excl)
    W = stats.weights(stats.tasks_by_domain(df), n_boot=a.n_boot, seed=a.seed,
                      excluded=excl.blocks(), expected=expected)
    print(f"{len(df)} episodes, {len(W.tasks)} tasks, seeds {seeds}, {W.n_boot} bootstrap "
          f"replicates (seed {W.seed})")
    scope_path.write_text(json.dumps({
        "variant": variant, "label": SENSITIVITY_LABEL if a.keep_a2 else "Primary analysis",
        "a2": "kept" if a.keep_a2 else "applied", "runs": [str(r) for r in a.run],
        "exclusions": {"file": excl.path, "sha256": excl.sha256,
                       "entries_applied": len(excl.entries), "blocks_by_rule": by_rule["blocks"],
                       "a2_blocks_kept": by_rule["a2_kept"],
                       "episodes_excluded": excluded["episodes"],
                       "a2_episodes_excluded": excluded["a2_episodes"]},
        "task_set": task_source, "n_tasks_expected": None if expected is None else len(expected),
        "seeds_used": seeds, "seeds_dropped_incomplete": {str(s): g for s, g in dropped.items()},
        "planned_seeds": list(a.planned_seeds), "n_episodes": len(df)}, indent=2) + "\n")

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
    facts = pr.make_all(df, W, figs, t1=t1, verdicts=verdicts, planned=a.planned_seeds,
                        variant=SENSITIVITY_LABEL if a.keep_a2 else None)
    (out / "presentation.json").write_text(json.dumps(facts, indent=2, allow_nan=False) + "\n")
    print(rp.build(out / "report.pdf", figs, facts))
    gee.run(df, tabs)
    print(f"{nb.write_run_numbers(df, W, out / 'numbers.tex', ev=ev, exclusions=excluded,
                                  prefix=SENSITIVITY_PREFIX if a.keep_a2 else '')}")
    for d in (figs, tabs):
        print(f"{d}: {', '.join(sorted(p.name for p in d.iterdir()))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
