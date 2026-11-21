"""Statistics core for the FP4 analysis: paired, task-clustered, domain-stratified bootstrap.

Implements spec §6.11 (bootstrap, contrasts, TOST, Holm) and the machinery of PREREG §4–§5.
Numeric defaults (2000 resamples, seed 20261207, alpha 0.05) follow the PREREG draft but are
parameters everywhere. No hypothesis verdicts live here (see hypotheses.py, once PREREG is approved).

Input: a tidy per-episode pandas DataFrame, one row per episode, read from the eval CSVs.
    domain   str     τ² domain ("airline", "retail")
    task     any     task id, unique within its domain; the cluster is (domain, task)
    seed     int     sweep seed
    policy   str     "L0" … "L4"
    r        float   kept fraction; NaN for L0 (no compaction)
    <outcome columns, numeric, no NaN>, e.g. accuracy (per-episode gold-write accuracy),
             success (0/1), tokens, n_missing, n_gold, wrong_rec, n_rec, confused (0/1) …
Episodes are paired by (domain, task, seed).

A condition is Cond(policy, r): r is a float, a tuple of floats (r-pooled: every episode of those
r, PREREG §4.4), or None (matches r = NaN, i.e. L0). Plain ("L2", 0.5) tuples and "L0" are accepted.

Estimator: a condition reduces to per-task sums num[t], den[t] (aligned with W's columns), so
    point = Σ num / Σ den          dist = (W @ num) / (W @ den)
Every episode of a task carries its task's weight. A mean is den = 1 per episode; a ratio of sums
(tokens per success, share missing, stratum error rate) uses a den column. x/0 = +inf for x > 0,
0/0 = NaN.

CIs are percentile intervals with numpy's default "linear" quantiles (inf-safe). p-values follow
PREREG §4.2 with B + 1 in the denominator. Best/worst selections are re-made inside every
replicate (select, gap). Validation errors raise PairingError.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

DEFAULT_N_BOOT = 2000
DEFAULT_SEED = 20261207
DEFAULT_ALPHA = 0.05


class PairingError(ValueError):
    """The data do not form complete, paired task blocks for the requested conditions."""


# --- weights -----------------------------------------------------------------------------------

@dataclass(frozen=True, eq=False)
class BootWeights:
    """Shared bootstrap weights: matrix[b, j] = times cluster tasks[j] is drawn in replicate b."""

    matrix: np.ndarray
    tasks: tuple[tuple[str, object], ...]
    seed: int
    n_boot: int
    index: dict = field(init=False, repr=False)

    def __post_init__(self):
        object.__setattr__(self, "index", {t: j for j, t in enumerate(self.tasks)})
        self.matrix.setflags(write=False)


def tasks_by_domain(df) -> dict[str, list]:
    """{domain: sorted unique task ids} from an episode table."""
    return {d: sorted(g["task"].unique()) for d, g in df.groupby("domain", sort=True)}


def weights(tasks_by_domain: Mapping[str, Sequence], n_boot: int = DEFAULT_N_BOOT,
            seed: int = DEFAULT_SEED) -> BootWeights:
    """Domain-stratified multinomial cluster weights, shape [n_boot, n_tasks].

    Domains are taken in sorted order and tasks in sorted order within each; one
    numpy.random.default_rng(seed) stream draws, per domain, n_d task indices with replacement
    for every replicate (rng.integers(0, n_d, size=(n_boot, n_d))), counted into columns.
    """
    if not tasks_by_domain:
        raise ValueError("no domains")
    rng = np.random.default_rng(seed)
    keys, blocks = [], []
    for dom in sorted(tasks_by_domain):
        tasks = sorted(tasks_by_domain[dom])
        n = len(tasks)
        if n == 0:
            raise ValueError(f"domain {dom!r} has no tasks")
        if len(set(tasks)) != n:
            raise ValueError(f"domain {dom!r} has duplicate tasks")
        draws = rng.integers(0, n, size=(n_boot, n))
        counts = np.zeros((n_boot, n), dtype=np.int64)
        np.add.at(counts, (np.arange(n_boot)[:, None], draws), 1)
        blocks.append(counts)
        keys.extend((dom, t) for t in tasks)
    return BootWeights(np.hstack(blocks), tuple(keys), seed, n_boot)
