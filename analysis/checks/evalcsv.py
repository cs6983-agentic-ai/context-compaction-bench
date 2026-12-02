"""Shared loader for the checks: one eval CSV of several run folders, exclusions applied.

    read(runs, "episodes")  ->  <run>/eval/episodes.csv of every run, concatenated, minus the
                                episodes analysis/study/exclusions.json removes

The exclusions are those of the primary analysis (python -m analysis.study): every
episode-level entry, rule A2 included (analysis.study.exclusions.filter_episodes); keep_a2=True
keeps the A2 blocks, as the --keep-a2 sensitivity does. Works for episodes.csv, gold_writes.csv,
agent_writes.csv and leaves.csv alike (every row carries domain, task, seed and episode_id).
"""

from __future__ import annotations

import argparse
import os

from analysis.study import exclusions as ex


def add_args(ap: argparse.ArgumentParser) -> None:
    """--run (repeatable), --exclusions and --keep-a2, as every check takes them."""
    ap.add_argument("--run", action="append", required=True, help="results/<run> folder")
    ap.add_argument(
        "--exclusions",
        default=None,
        help="exclusions file (default analysis/study/exclusions.json)",
    )
    ap.add_argument(
        "--keep-a2",
        action="store_true",
        help="keep the rule-A2 blocks (the A2 sensitivity) instead of dropping them",
    )


def exclusions(path=None, keep_a2: bool = False) -> ex.Exclusions:
    full = ex.load(path)
    return full.without(ex.ANALYSIS_ONLY) if keep_a2 else full


def read_all(runs, name: str):
    """<run>/eval/<name>.csv of every run, concatenated (task read as str); no exclusions."""
    import pandas as pd

    frames = []
    for run in runs:
        p = os.path.join(run, "eval", f"{name}.csv")
        if not os.path.exists(p):
            raise SystemExit(f"error: {p} not found (run make eval first)")
        frames.append(pd.read_csv(p, dtype={"task": str}))
    return pd.concat(frames, ignore_index=True)


def read(runs, name: str, excl: ex.Exclusions):
    """(rows kept, number of rows dropped) of <name>.csv over `runs` under `excl`."""
    df = read_all(runs, name)
    kept, _ = ex.filter_episodes(df, excl)
    return kept.reset_index(drop=True), len(df) - len(kept)
