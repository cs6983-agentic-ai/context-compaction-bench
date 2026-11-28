"""python -m analysis.study --run results/<run> [--run …]: figures, tables and report from the eval CSVs.

Spec §5 (layer 3 reads only CSVs), §6.11 (MUST figures and tables), §7 (data flow).

Reads   <run>/eval/episodes.csv (required) and <run>/eval/leaves.csv (optional; F3, P6 and A9
        need it) of every --run folder: seeds may sit in separate folders (one per sweep) and are
        merged; an episode id or (domain, task, seed, policy, r) cell found twice is an error,
        and leaves.csv must be in every folder or in none. Several --run folders need --out.
        Also the exclusions file (analysis/study/exclusions.py: episode-level entries are applied
        to the CSVs, gold_write entries must match each <run>/eval/exclusions.json, block
        entries are passed to stats via W.excluded so they do not make a seed incomplete),
        the study manifest named in each <run>/runs/*/run.json (or --manifest): its tasks minus
        whole-task exclusions are the global task set every seed must cover (review B2) and the
        bootstrap clusters (PREREG §4.1: W is [2000, 129] for the core manifest). The manifest's
        sha256 must match the one run.json recorded, or differ only in its "seeds" from the
        manifest at the run's git commit (seed 3 was added by 7a71618 after seeds 1–2 ran).
        The agent model's name comes from run.json. With --verdicts, a verdict file for T9 and
        P5 instead of this run's hypotheses.json (refused if a scope.json beside it names the
        other variant); with --compare-with, the other variant's output folder.
Seeds   A seed enters the analysis only if it is complete AS A WHOLE (amendment A2): every
        manifest task, minus excluded blocks, in every study condition. An incomplete seed (e.g.
        a partly run seed 3) is excluded from everything, and the output says so. Each contrast
        then uses the seeds in which its conditions are complete (PREREG U15).
Variants The PRIMARY analysis applies every exclusion, rule A2 (zero-call blocks) included; its
        figures and report are labelled "Primary (A2 applied)". --keep-a2 runs the SENSITIVITY
        analysis with the A2 blocks kept (PREREG §8 item 8); its default <out> is
        <run>/analysis-keepA2, its numbers.tex macros are prefixed KeepAtwo, its figures and
        report say "Sensitivity: A2 blocks kept". <out>/scope.json records the variant.
        --compare-with <other out> (either variant, run second) diffs the two hypotheses.json:
        tables/T13_a2_sensitivity, macros CompareAtwoVerdictsDiffer / CompareAtwoVerdictChanges
        (prefixed Compare in either variant, so they never clash with KeepAtwo or primary names)
        and a report line stating every verdict that differs.
Writes  <out>/hypotheses.json (hypotheses.evaluate → hypotheses.to_json; only when episodes.csv
        has every hypotheses.Columns column), <out>/figures/F1_accuracy_vs_r, F3_provenance_crossover, F5_failure_types,
        F7_tokens_per_success and the presentation figures P1–P6 (analysis/study/present.py)
        (.png, .pdf, .csv), <out>/presentation.json (the facts behind P1–P6) and
        <out>/report.pdf (analysis/study/report.py; "interim" while --planned-seeds are
        pending), <out>/tables/T1_contrasts, T9_verdicts
        (.csv, .tex, .md), the PREREG §8 items 1, 2, 4, 5 tables T14_h2_sensitivity,
        T15_refetch_framing, T16_dependence_subset (analysis/study/secondary.py; no verdicts;
        skipped with a printed reason when their columns are absent), the post-hoc label
        sensitivity T23_label_sensitivity (analysis/study/label_sensitivity.py, D62; also reads
        eval/gold_writes.csv and agent_writes.csv, skipped when absent), the post-hoc H2
        instruction-label sensitivity T24 (analysis/study/h2_instruction.py), the GEE robustness tables T10_gee, T10_gee_models, T11_gee_contrasts
        and the PREREG §8.6 write-tool / provenance models T10c_gee, T10c_gee_models, T11c_gee_contrasts
        (analysis/study/gee.py; outcomes whose columns are absent are skipped), T12_length_cuts
        (agent replies cut at the completion cap per condition, D48) and
        <out>/numbers.tex (analysis/study/numbers.py), <out>/scope.json (variant, exclusions
        applied to the analysed seeds, seeds used and excluded, task set, code commit under "git"); <out> defaults to
        <run>/analysis. Everything is regenerated on each run.
        Also T22_cache_cost, <out>/cache_cost.json and its macros (analysis/study/cache_cost.py;
        fp4-35k.34): tokens per success with prefix-cache hits discounted, rebuilt from the
        run folders' traces (descriptive sensitivity, no verdict; ~10 s for two seeds, per-episode
        counts cached in <out>/cache/; --no-cache-cost skips it).
        Also T25_confusion_sensitivity and its macros (analysis/study/confusion_sens.py;
        fp4-35k.25): B3-B5 without leaf confusions on payment_id, payment_method_id and
        new_item_ids (post hoc, descriptive, no verdict; needs leaves.csv).
        Also T26_compaction_regime, <out>/regime.json and its macros (analysis/study/regime.py;
        fp4-35k.7, PREREG §5.4 overshoot counts): per-round overshoot, above-B, back-to-back,
        rule mix, stub and protected-unit counts from the traces (descriptive; per-episode
        counts cached in <out>/cache/; --no-regime skips it).
        Also T27_simulator_noise, T27_engine_settings, <out>/simulator_noise.json and their
        macros (analysis/study/simulator_noise.py; fp4-35k.33): blocks whose first
        user-simulator message differs between conditions, per seed, a cross-GPU check, and
        vLLM's resolved engine settings from <run>/logs (descriptive; --no-simulator-noise
        skips it).
        With --human-labels PATH (human_labels.csv from `python -m analysis.annotate kappa ...
        --adjudicated`): T28_annotation_sensitivity and the AnnotationKappa…/AnnotationSens…
        macros (analysis/study/annotation_sens.py; DEVIATIONS D59, no verdict). Without it
        nothing is written and those macros are \\NA.
Merging seeds: pass one --run per sweep folder (grade each with make eval first), e.g.
    python -m analysis.study --run results/<seed1> --run results/<seed2> --run results/<seed3> \\
        --out results/<merged>/analysis            (make analysis RUN="a b c" ANALYSIS_OUT=...)
    python -m analysis.study --run ... --keep-a2 --out results/<merged>/analysis-keepA2 \\
        --compare-with results/<merged>/analysis   (make analysis ... KEEP_A2=1 COMPARE_WITH=...)
    The A2 entries of a new seed come from python -m analysis.study.first_turn (make a2), which
    also records the seeds it scanned; every seed in the data must be among them (both variants).
One bootstrap weight matrix (stats.weights, default 2000 replicates, seed 20261207) serves every
figure and table, so all numbers are paired. Figures and contrasts use the seeds in which their
conditions are complete against the global task set (PREREG U15, review B2).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd

from analysis.study import annotation_sens as ann_sens
from analysis.study import assay
from analysis.study import cache_cost as cc
from analysis.study import compare as cmp
from analysis.study import domains as dm
from analysis.study import confusion_sens as conf_sens
from analysis.study import exclusions as ex
from analysis.study import figures as fg
from analysis.study import gee
from analysis.study import h2_instruction as h2i
from analysis.study import hypotheses as hy
from analysis.study import label_sensitivity as label_sens
from analysis.study import mc_error as mc
from analysis.study import numbers as nb
from analysis.study import present as pr
from analysis.study import regime as rg
from analysis.study import report as rp
from analysis.study import secondary as sec
from analysis.study import simulator_noise as sn
from analysis.study import sensitivity as success_sens
from analysis.study import stats

PRIMARY, SENSITIVITY = "primary", "sensitivity"
LABELS = {PRIMARY: "Primary (A2 applied)", SENSITIVITY: "Sensitivity: A2 blocks kept"}
SENSITIVITY_PREFIX = "KeepAtwo"
# Manifests that differ from the current file only in "seeds", accepted when the run's git
# commit is not available to check that (path, recorded sha256) -> why.
KNOWN_MANIFESTS = {
    ("manifests/core-qwen3.5-9b.json",
     "c3a2b215a251237734c7e79606555b81940da4fa636f7071c802906583156ef5"):
        "seeds [1, 2] at 5792e68; 7a71618 only adds seed 3",
}


def _args(argv):
    ap = argparse.ArgumentParser(prog="python -m analysis.study",
                                 description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True, type=Path, action="append",
                    help="results/<run> (holds eval/*.csv); repeat to merge seeds from several "
                         "folders (then --out is required)")
    ap.add_argument("--out", type=Path, help="output directory (default <run>/analysis, or "
                                             "<run>/analysis-keepA2 with --keep-a2, for one "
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
    ap.add_argument("--compare-with", type=Path,
                    help="output folder of the other variant (A2 applied / kept): state every "
                         "verdict that differs (PREREG §8 item 8)")
    ap.add_argument("--manifest", type=Path,
                    help="study manifest whose tasks every seed must cover (default: the one "
                         "named in each <run>/runs/*/run.json)")
    ap.add_argument("--no-mc-error", action="store_true",
                    help="skip the Monte Carlo error check of the Holm-deciding p (PREREG A4, "
                         "fp4-35k.9; on by default: 10 extra bootstrap evaluations)")
    ap.add_argument("--h2-strict-labels", type=Path,
                    help="strict L0 labels CSV for T24 (python -m analysis.study.h2_instruction; "
                         "fp4-35k.24, post hoc); without it T24's strict rows are not run")
    ap.add_argument("--human-labels", type=Path,
                    help="adjudicated leaf labels (human_labels.csv from analysis.annotate kappa "
                         "--adjudicated) for the D59 sensitivity T28; without it T28 is not run")
    ap.add_argument("--no-cache-cost", action="store_true",
                    help="skip the cache-aware cost sensitivity (T22, fp4-35k.34; on by default: "
                         "re-tokenizes every prompt from the traces, ~10 s, cached in <out>/cache)")
    ap.add_argument("--no-regime", action="store_true",
                    help="skip the compaction regime counts (T26, fp4-35k.7; on by default: "
                         "reads every trace, cached in <out>/cache)")
    ap.add_argument("--no-simulator-noise", action="store_true",
                    help="skip the simulator non-determinism counts and engine settings (T27, "
                         "fp4-35k.33; on by default: reads every sim's first user message)")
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
    a (domain, task, seed, policy, r) cell found twice is an error. leaves.csv must be in every
    folder or in none (a merge without some seed's leaves would silently drop F3, P6 and H2)."""
    eps, lvs, recs = [], [], []
    for run in runs:
        evdir = run / "eval"
        if not (evdir / "episodes.csv").exists():
            sys.exit(f"error: {evdir / 'episodes.csv'} not found (run the evaluator first)")
        eps.append(pd.read_csv(evdir / "episodes.csv", dtype={"task": str}))
        lvs.append(pd.read_csv(evdir / "leaves.csv") if (evdir / "leaves.csv").exists() else None)
        rec_path = evdir / "exclusions.json"
        recs.append(json.loads(rec_path.read_text()) if rec_path.exists() else None)
    missing = [str(r) for r, lv in zip(runs, lvs) if lv is None]
    if missing and len(missing) < len(runs):
        sys.exit(f"error: eval/leaves.csv is missing in {', '.join(missing)} but present in the "
                 f"other run folders: run make eval again there")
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
    leaves = None if missing else pd.concat(lvs, ignore_index=True)
    if len(runs) > 1:
        print(f"{len(runs)} run folders: seeds {sorted(episodes['seed'].unique().tolist())}")
    return episodes, leaves, recs


_EID = re.compile(r"^(?P<domain>[a-z]+)_(?P<task>.+)_L\d_r[0-9.]+_s(?P<seed>\d+)$")


def _parse_eid(eid: str):
    m = _EID.match(eid)
    return None if m is None else (m["domain"], m["task"], int(m["seed"]))


def _exclusions(recs: list, path, keep_a2: bool):
    """(file, entries applied) for this variant; checks gold_write entries against each eval
    record and, for the sensitivity, that no evaluator dropped an A2 block."""
    full = ex.load(path)
    excl = full.without({"A2"}) if keep_a2 else full
    try:
        for rec in recs:
            ex.check_gold_writes(excl, rec)
    except ValueError as e:
        sys.exit(f"error: {e}")
    if keep_a2:     # CSVs from an evaluator that dropped A2 blocks cannot give the sensitivity
        a2_ids = [i for rec in recs for i in (rec or {}).get("excluded_episodes", [])
                  if (k := _parse_eid(i)) and full.drops_episode(*k)
                  and not excl.drops_episode(*k)]
        if a2_ids:
            sys.exit(f"error: eval/ dropped {len(a2_ids)} episodes of A2 blocks (e.g. "
                     f"{a2_ids[0]}): run make eval again to evaluate them")
    return full, excl


def _check_a2_scanned(full, episodes, recs, runs) -> None:
    """Exit unless make a2 scanned every seed in the data (review 2026-11-27): an unscanned seed
    looks like one with no A2 block. Both variants need it: the sensitivity reports the A2
    blocks it keeps (T13, KeepAtwo macros), which an unscanned seed would understate."""
    counts = episodes["seed"].astype(int).value_counts().to_dict()
    for rec in recs:       # episodes run_eval dropped (other rules) were scanned as well
        for i in (rec or {}).get("excluded_episodes", []):
            if (k := _parse_eid(i)) is not None:
                counts[k[2]] = counts.get(k[2], 0) + 1
    try:
        ex.check_a2_scanned(full, counts, runs)
    except ValueError as e:
        sys.exit(f"error: {e}")


def _drop_excluded(excl, episodes, leaves):
    """Episode-level entries applied to the CSVs: (episodes, leaves, [(rule, seed)] dropped)."""
    hits = [excl.drops_episode(d, t, s)
            for d, t, s in zip(episodes["domain"], episodes["task"], episodes["seed"])]
    dropped = [(e["rule"], int(s)) for e, s in zip(hits, episodes["seed"]) if e is not None]
    episodes, ids = ex.filter_episodes(episodes, excl)
    if leaves is not None and ids:
        leaves = leaves[~leaves["episode_id"].isin(ids)]
    return episodes, leaves, dropped


def _exclusion_counts(full, excl, recs, dropped, seeds, keep_a2):
    """exclusion_numbers kwargs and the scope.json record, counting only what touches the
    analysed `seeds` (a block of a seed that is not analysed is not an exclusion of this
    analysis)."""
    seeds = set(seeds)
    blocks = [e for e in excl.entries if e["scope"] == "block" and e["seed"] in seeds]
    by_rule: dict = {}
    for e in blocks:
        by_rule[e["rule"]] = by_rule.get(e["rule"], 0) + 1
    applied = [e for e in excl.entries if e["scope"] != "block" or e["seed"] in seeds]
    by_eval = sum(1 for rec in recs for i in (rec or {}).get("excluded_episodes", [])
                  if (k := _parse_eid(i)) is None or k[2] in seeds)
    here = [(r, s) for r, s in dropped if s in seeds]
    a2_eps = sum(r == "A2" for r, _ in here)
    gold = sum((rec or {}).get("n_excluded_gold_writes", 0) for rec in recs)
    a2_kept = sum(e["rule"] == "A2" and e["seed"] in seeds for e in full.entries) if keep_a2 else 0
    tasks = len({(e["domain"], e["task"]) for e in excl.entries if e["scope"] == "task"})
    numbers = {"entries": len(applied), "tasks": tasks, "blocks": len(blocks),
               "episodes": by_eval + len(here), "gold_writes": gold,
               "a2_blocks": by_rule.get("A2", 0), "a2_episodes": a2_eps,
               "variant": SENSITIVITY if keep_a2 else PRIMARY}
    record = {"file": excl.path, "sha256": excl.sha256, "entries_applied": len(applied),
              "blocks_by_rule": by_rule, "a2_blocks_kept": a2_kept,
              "episodes_excluded": by_eval + len(here), "a2_episodes_excluded": a2_eps,
              "gold_writes_removed": gold}
    print(f"exclusions ({len(applied)} entries applied from {excl.path} to seeds "
          f"{sorted(seeds)}): {by_eval + len(here)} episodes excluded ({by_eval} by run_eval, "
          f"{len(here)} here), {gold} gold writes removed; blocks by rule {by_rule or 'none'}")
    print(f"rule A2: {by_rule.get('A2', 0)} blocks, {a2_eps} episodes excluded" if not keep_a2
          else f"rule A2: {a2_kept} blocks KEPT ({LABELS[SENSITIVITY].lower()})")
    return numbers, record


# --- run.json: manifest and model --------------------------------------------------------------

def _run_jsons(runs: list[Path]) -> list[tuple[Path, dict]]:
    return [(rj, json.loads(rj.read_text())) for run in runs
            for rj in sorted(run.glob("runs/*/run.json"))]


def _repo_path(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else ex.ROOT / p


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _git_show(commit: str, path: str) -> bytes | None:
    try:
        r = subprocess.run(["git", "-C", str(ex.ROOT), "show", f"{commit}:{path}"],
                           capture_output=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout if r.returncode == 0 else None


def check_manifest(rec: dict, path: Path, where: str) -> str:
    """Check the manifest a run recorded (run.json "manifest": path, sha256; "git": sha) against
    the file read now. Returns a note; exits on a mismatch other than an added seed."""
    want = (rec.get("manifest") or {}).get("sha256")
    data = path.read_bytes()
    if want is None:
        print(f"WARNING: {where} records no manifest sha256; {path} is used unchecked")
        return "unchecked"
    if _sha(data) == want:
        return "sha256 matches"
    rel = (rec.get("manifest") or {}).get("path", str(path))
    commit = (rec.get("git") or {}).get("sha")
    old = _git_show(commit, rel) if commit else None
    if old is not None and _sha(old) == want:
        a, b = json.loads(old), json.loads(data)
        same = {k: v for k, v in a.items() if k != "seeds"} == \
            {k: v for k, v in b.items() if k != "seeds"}
        if same and set(a["seeds"]) <= set(b["seeds"]):
            note = (f"{rel} differs from the run's ({commit[:7]}) only in seeds "
                    f"{a['seeds']} -> {b['seeds']}")
            print(f"manifest: {note}")
            return note
        sys.exit(f"error: {where}: manifest {rel} changed since the run (git {commit[:7]}) in "
                 f"more than its seeds")
    known = KNOWN_MANIFESTS.get((rel, want))
    if known:
        print(f"manifest: {rel} sha256 differs from {where}; accepted: {known}")
        return f"accepted: {known}"
    sys.exit(f"error: {where}: manifest {rel} sha256 {_sha(data)[:12]} differs from the "
             f"recorded {want[:12]} (git {str(commit)[:7]} not available to compare)")


def _study_design(runs: list[Path], given: Path | None, excl: ex.Exclusions):
    """(global task set, study conditions, source): the manifest's (domain, task) minus whole-task
    exclusions and its conditions (review B2); (None, None, note) when no manifest is found
    (the task set is then every task with an episode in any seed). Manifests of several
    folders must agree on tasks and conditions."""
    from harness import sweep    # τ² (task ids) is needed only here

    if given is not None:
        paths = [given]
        for rj, rec in _run_jsons(runs):
            check_manifest(rec, given, str(rj))
    else:
        paths = []
        for rj, rec in _run_jsons(runs):
            if not (rec.get("manifest") or {}).get("path"):
                print(f"WARNING: {rj} names no manifest")
                continue
            mp = _repo_path(rec["manifest"]["path"])
            check_manifest(rec, mp, str(rj))
            if mp not in paths:
                paths.append(mp)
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


def _model_name(runs: list[Path]) -> str | None:
    """The agent model's short name (hf_repo without the owner) from every run.json."""
    names = set()
    for _, rec in _run_jsons(runs):
        agent = (rec.get("models") or {}).get("agent") or {}
        name = agent.get("hf_repo") or agent.get("model")
        if name:
            names.add(name.rsplit("/", 1)[-1])
    if len(names) > 1:
        sys.exit(f"error: the run folders used different agent models {sorted(names)}")
    return names.pop() if names else None


# --- seeds -------------------------------------------------------------------------------------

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
        print(f"seed {s} excluded (incomplete): {gaps} (domain, task, condition) cells missing "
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


def _clusters(expected, df) -> dict:
    """Bootstrap clusters: the manifest's task set (PREREG §4.1's fixed W, the same for both
    variants), else the tasks in the data."""
    if expected is None:
        return stats.tasks_by_domain(df)
    out: dict = {}
    for d, t in expected:
        out.setdefault(d, []).append(t)
    return {d: sorted(ts) for d, ts in out.items()}


def _other_variant(path: Path, variant: str, what: str) -> dict | None:
    scope = path / "scope.json"
    if not scope.exists():
        return None
    doc = json.loads(scope.read_text())
    if doc.get("variant") != variant:
        sys.exit(f"error: {what} is from the {doc.get('variant')} analysis, this run is the "
                 f"{variant} one")
    return doc


def _same_design(other: dict, mine: dict, where: Path) -> None:
    """--compare-with: both variants must differ only in A2, i.e. share the run folders, the
    seeds used, the exclusions file and the bootstrap."""
    def runs(doc):
        return sorted(str(Path(r).resolve()) for r in doc.get("runs", []))
    checks = {"run folders": (runs(other), runs(mine)),
              "seeds used": (other.get("seeds_used"), mine["seeds_used"]),
              "exclusions sha256": ((other.get("exclusions") or {}).get("sha256"),
                                    mine["exclusions"]["sha256"]),
              "bootstrap (n_boot, seed)": (
                  [(other.get("bootstrap") or {}).get(k) for k in ("n_boot", "seed")],
                  [mine["bootstrap"][k] for k in ("n_boot", "seed")])}
    bad = [k for k, (x, y) in checks.items() if x != y]
    if bad:
        sys.exit(f"error: --compare-with {where} differs from this run in {', '.join(bad)}; "
                 f"the two variants must differ only in rule A2")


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
    if a.verdicts is not None:
        _other_variant(a.verdicts.parent, variant, f"--verdicts {a.verdicts}")
    other = None
    if a.compare_with is not None:
        other_scope = a.compare_with / "scope.json"
        if not (other_scope.exists() and (a.compare_with / "hypotheses.json").exists()):
            sys.exit(f"error: --compare-with {a.compare_with} has no scope.json and "
                     f"hypotheses.json (run that variant first)")
        other = json.loads(other_scope.read_text())
        if other.get("variant") == variant:
            sys.exit(f"error: --compare-with {a.compare_with} is the same ({variant}) variant")
    out.mkdir(parents=True, exist_ok=True)
    figs, tabs = out / "figures", out / "tables"
    print(f"analysis variant: {variant} ({LABELS[variant]})")

    full, excl = _exclusions(recs, a.exclusions, a.keep_a2)
    _check_a2_scanned(full, episodes, recs, a.run)
    expected, design_conds, task_source = _study_design(a.run, a.manifest, excl)
    print(f"global task set: {task_source}" + ("" if expected is None else
                                               f" ({len(expected)} tasks)"))
    model = _model_name(a.run)
    episodes, leaves, dropped_eps = _drop_excluded(excl, episodes, leaves)
    df = fg.prepare(episodes, leaves)
    df, leaves, seeds, dropped = _whole_seeds(df, leaves, expected, design_conds, excl)
    excluded, excl_record = _exclusion_counts(full, excl, recs, dropped_eps, seeds, a.keep_a2)
    W = stats.weights(_clusters(expected, df), n_boot=a.n_boot, seed=a.seed,
                      excluded=excl.blocks(), expected=expected)
    print(f"{len(df)} episodes, seeds {seeds}; bootstrap W [{W.n_boot}, {len(W.tasks)}] "
          f"(seed {W.seed})")
    scope = {
        "variant": variant, "label": LABELS[variant], "a2": "kept" if a.keep_a2 else "applied",
        "runs": [str(r) for r in a.run], "model": model, "exclusions": excl_record,
        "task_set": task_source, "n_tasks_expected": None if expected is None else len(expected),
        "bootstrap": {"n_boot": W.n_boot, "n_clusters": len(W.tasks), "seed": W.seed},
        "seeds_used": seeds, "seeds_excluded_incomplete": {str(s): g for s, g in dropped.items()},
        "planned_seeds": list(a.planned_seeds), "n_episodes": len(df)}
    from harness import gitstamp
    scope["git"] = gitstamp.stamp()     # code version (fp4-35k.4)
    if other is not None:
        _same_design(other, scope, a.compare_with)
    scope_path.write_text(json.dumps(scope, indent=2) + "\n")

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

    comparison, compare_macros = None, None
    if other is not None:
        if verdicts is None:
            sys.exit("error: --compare-with needs this run's verdicts")
        mine = cmp.side(variant, verdicts)
        theirs = cmp.side(other["variant"],
                          json.loads((a.compare_with / "hypotheses.json").read_text()))
        primary, sens = (mine, theirs) if variant == PRIMARY else (theirs, mine)
        comparison = cmp.compare(primary, sens)
        cmp.write_table(comparison, tabs)
        compare_macros = cmp.macros(comparison)
        print(f"A2 sensitivity: compared with {a.compare_with}; "
              f"{cmp.n_differ(comparison)} verdict(s) differ (tables/T13_a2_sensitivity)")

    # PREREG A4 Change 3 (fp4-35k.9): MC error of every Holm-deciding p (T17; descriptive only);
    # its macros go out with the comparison's, unprefixed, so they carry the prefix themselves
    mc_doc = None if a.no_mc_error else mc.run(df, W, ev)
    mc.write(mc_doc, out, tabs)
    compare_macros = nb.merge(compare_macros or {},
                              mc.macros(mc_doc, SENSITIVITY_PREFIX if a.keep_a2 else ""))

    # fp4-35k.34: cache-aware cost from the traces (T22; descriptive sensitivity, no verdict)
    cache_doc = None if a.no_cache_cost else cc.run(df, a.run, W, out / "cache")
    cc.write(cache_doc, out, tabs)
    compare_macros = nb.merge(compare_macros,
                              cc.macros(cache_doc, SENSITIVITY_PREFIX if a.keep_a2 else ""))
    scope["cache_cost"] = ("skipped" if cache_doc is None else
                           {"runtime_s": cache_doc["runtime_s"],
                            "validation": cache_doc["validation"]})

    # fp4-35k.7 (PREREG §5.4 overshoot counts): compaction regime from the traces (T26)
    regime_doc = None if a.no_regime else rg.run(df, leaves, a.run, W, out / "cache")
    rg.write(regime_doc, out, tabs)
    compare_macros = nb.merge(compare_macros,
                              rg.macros(regime_doc, SENSITIVITY_PREFIX if a.keep_a2 else ""))
    scope["regime"] = ("skipped" if regime_doc is None else
                       {"runtime_s": regime_doc["runtime_s"],
                        "validation": regime_doc["validation"]})

    # fp4-35k.33: simulator non-determinism and vLLM's resolved engine settings (T27)
    noise_doc = None if a.no_simulator_noise else sn.run(
        a.run, seeds, len(design_conds) if design_conds else None, expected)
    sn.write(noise_doc, out, tabs)
    compare_macros = nb.merge(compare_macros,
                              sn.macros(noise_doc, SENSITIVITY_PREFIX if a.keep_a2 else ""))
    scope["simulator_noise"] = sn.status(noise_doc)

    # PREREG §8 items 1, 2, 4, 5 (no verdicts): T14–T16, macros and a report page
    secondary = sec.run(df, leaves, W, tabs, label=LABELS[variant])
    scope["secondary"] = sec.status(secondary)
    # PREREG A4 Change 3 (fp4-35k.8): value not in view beside Π2, T18 (no verdict)
    not_in_view = assay.run(df, leaves, W, tabs, label=LABELS[variant])
    scope_path.write_text(json.dumps(scope, indent=2) + "\n")
    # PREREG A4 Change 3: success without retail 20, 21, 36, 37, 100 (τ² bug; no verdicts)
    succ = success_sens.run(df, W, ev, tabs, label=LABELS[variant])
    scope["success_sensitivity"] = success_sens.status(succ)
    scope_path.write_text(json.dumps(scope, indent=2) + "\n")
    # post hoc (D62, fp4-35k.26): labels without zero-charge payment_id / FlightInfo-dropped keys
    lab_sens = label_sens.run(df, leaves, W, ev, a.run, tabs, label=LABELS[variant])
    scope["label_sensitivity"] = label_sens.status(lab_sens)
    # fp4-35k.24 (post hoc; no verdict): H2 by the run-independent instruction label, T24
    h2_instr = h2i.run(df, leaves, W, tabs, label=LABELS[variant], strict_path=a.h2_strict_labels)
    scope["h2_instruction"] = h2i.status(h2_instr)
    # fp4-35k.25: H3b confusion without payment / new-variant leaves (T25; post hoc, no verdict)
    conf = conf_sens.run(df, leaves, W, ev, tabs, label=LABELS[variant])
    scope["confusion_sensitivity"] = conf_sens.status(conf)
    # D59 (fp4-35k.47): κ macros and the human-label sensitivity, T28 (no-op without the flag)
    ann = ann_sens.run(df, leaves, W, ev, tabs, a.human_labels, label=LABELS[variant])
    if a.human_labels is not None:
        scope["annotation_sensitivity"] = ann_sens.status(ann)
    scope_path.write_text(json.dumps(scope, indent=2) + "\n")

    facts = pr.make_all(df, W, figs, t1=t1, verdicts=verdicts, planned=a.planned_seeds,
                        variant=LABELS[variant], dropped=sorted(dropped))
    facts.update(model=model, excluded_blocks=excl_record["blocks_by_rule"],
                 a2_kept=excl_record["a2_blocks_kept"],
                 a2_compare=None if comparison is None else cmp.report_line(comparison),
                 secondary=sec.report_facts(secondary))
    assay.add_report_facts(facts, not_in_view)
    pr.add_framing(facts, secondary)    # PREREG §8.4 framing: report title, cover, findings
    (out / "presentation.json").write_text(json.dumps(facts, indent=2, allow_nan=False) + "\n")
    print(rp.build(out / "report.pdf", figs, facts))
    gee.run(df, tabs, leaves=leaves)    # + PREREG §8.6 models T10c/T11c (fp4-35k.29)
    # fp4-35k.6 (PREREG §4.4, §4.5, §5.4, §8 item 3; A4 change 3): T19, T20, F8 and macros
    by_domain = dm.run(df, W, figs, tabs, label=LABELS[variant])
    sec_macros = nb.merge(sec.macros(secondary), assay.macros(not_in_view), dm.macros(by_domain))
    sec_macros = nb.merge(sec_macros, label_sens.macros(lab_sens))    # prefixed with the results
    print(f"{nb.write_run_numbers(df, W, out / 'numbers.tex', ev=ev, exclusions=excluded,
                                  prefix=SENSITIVITY_PREFIX if a.keep_a2 else '',
                                  extra=nb.merge(compare_macros or {}, success_sens.macros(
                                      succ, SENSITIVITY_PREFIX if a.keep_a2 else ''),
                                      h2i.macros(h2_instr,
                                                 SENSITIVITY_PREFIX if a.keep_a2 else ''),
                                      conf_sens.macros(
                                          conf, SENSITIVITY_PREFIX if a.keep_a2 else ''),
                                      ann_sens.macros(
                                          ann, SENSITIVITY_PREFIX if a.keep_a2 else '')),
                                  secondary=sec_macros)}")
    for d in (figs, tabs):
        print(f"{d}: {', '.join(sorted(p.name for p in d.iterdir()))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
