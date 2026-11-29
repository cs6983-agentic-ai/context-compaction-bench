"""Statistics core for the FP4 analysis: paired, task-clustered, domain-stratified bootstrap.

Implements spec §6.11 (bootstrap, contrasts, TOST, Holm) and the machinery of PREREG §4–§5.
Numeric defaults (2000 resamples, seed 20261207, alpha 0.05) follow the approved PREREG.md
(§1, §4.1) but are parameters everywhere. No hypothesis verdicts live here (see hypotheses.py).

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

import weakref
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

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
    # (domain, task, seed) blocks removed by a PREREG §11 exclusion (U14, A2): complete_seeds
    # does not count them as missing. Not part of `key`: the replicates do not depend on it.
    excluded: frozenset = frozenset()
    # The global task set every seed must cover (review B2): the study manifest's (domain, task)
    # minus whole-task exclusions; None = every task with an episode in any seed. Not in `key`.
    expected: frozenset | None = None
    index: dict = field(init=False, repr=False)

    def __post_init__(self):
        object.__setattr__(self, "index", {t: j for j, t in enumerate(self.tasks)})
        self.matrix.setflags(write=False)

    @property
    def key(self) -> tuple:
        """Identity of the weights (same key ⇒ same matrix); Boots from different keys never mix."""
        return (self.seed, self.n_boot, self.tasks)

    def subset(self, domains) -> "BootWeights":
        """The columns of some domains only (per-domain reporting, PREREG §4.5).

        Because W is stratified, these columns are exactly that domain's own bootstrap.
        """
        domains = set(domains)
        cols = [j for j, (d, _) in enumerate(self.tasks) if d in domains]
        if not cols or domains - {d for d, _ in self.tasks}:
            raise ValueError(f"unknown domain(s) in {sorted(domains)}")
        return BootWeights(self.matrix[:, cols].copy(), tuple(self.tasks[j] for j in cols),
                           self.seed, self.n_boot, self.excluded,
                           None if self.expected is None else
                           frozenset(t for t in self.expected if t[0] in domains))


def tasks_by_domain(df) -> dict[str, list]:
    """{domain: sorted unique task ids} from an episode table."""
    return {d: sorted(g["task"].unique()) for d, g in df.groupby("domain", sort=True)}


def weights(tasks_by_domain: Mapping[str, Sequence], n_boot: int = DEFAULT_N_BOOT,
            seed: int = DEFAULT_SEED, excluded=(), expected=None) -> BootWeights:
    """Domain-stratified multinomial cluster weights, shape [n_boot, n_tasks].

    Domains are taken in sorted order and tasks in sorted order within each; one
    numpy.random.default_rng(seed) stream draws, per domain, n_d task indices with replacement
    for every replicate (rng.integers(0, n_d, size=(n_boot, n_d))), counted into columns.
    excluded, expected: carried for complete_seeds (see BootWeights); they do not change W.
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
    return BootWeights(np.hstack(blocks), tuple(keys), seed, n_boot, as_blocks(excluded),
                       as_tasks(expected))


def as_blocks(blocks) -> frozenset:
    """{(domain, task as str, seed as int)} from any iterable of (domain, task, seed)."""
    return frozenset((str(d), str(t), int(s)) for d, t, s in blocks)


def as_tasks(tasks) -> frozenset | None:
    """{(domain, task as str)} from an iterable of (domain, task); None stays None."""
    return None if tasks is None else frozenset((str(d), str(t)) for d, t in tasks)


# --- conditions and per-task sums ---------------------------------------------------------------

_REQUIRED = ("domain", "task", "seed", "policy", "r")


@dataclass(frozen=True)
class Cond:
    """A condition: policy at one r, at several r (r-pooled), or with r = NaN (r=None, L0)."""

    policy: str
    r: float | tuple[float, ...] | None = None

    def __post_init__(self):
        if isinstance(self.r, (list, tuple)):
            object.__setattr__(self, "r", tuple(float(x) for x in self.r))

    @property
    def rs(self) -> tuple:
        if self.r is None:
            return (None,)
        return self.r if isinstance(self.r, tuple) else (float(self.r),)


def as_cond(c) -> Cond:
    if isinstance(c, Cond):
        return c
    if isinstance(c, str):
        return Cond(c)
    pol, r = c
    if r is not None and not isinstance(r, (list, tuple)) and np.isnan(r):
        r = None
    return Cond(pol, r)


def _r_mask(col: np.ndarray, r) -> np.ndarray:
    if r is None:
        return np.isnan(col)
    return np.isclose(col, r, rtol=0.0, atol=1e-9)


def _cond_rows(df: pd.DataFrame, cond, cols=(), got=None) -> tuple[pd.DataFrame, frozenset]:
    """The condition's episodes and its (domain, task, seed) units, validated.

    got: this function's earlier (rows, units) for (df, cond) without cols, reused instead of
    selecting the rows again (cols are still checked)."""
    cond = as_cond(cond)
    absent = [c for c in (*_REQUIRED, *cols) if c not in df.columns]
    if absent:
        raise KeyError(f"missing columns {absent}")
    if got is not None:
        rows, units = got
        _check_nan(rows, cond, cols)
        return rows, units
    pol = df["policy"].to_numpy() == cond.policy
    rcol = df["r"].to_numpy(dtype=float)
    parts, units = [], None
    for r in cond.rs:
        part = df[pol & _r_mask(rcol, r)]
        if part.empty:
            raise PairingError(f"{cond}: no episodes at r={r}")
        keys = list(zip(part["domain"], part["task"], part["seed"]))
        u = frozenset(keys)
        if len(u) != len(keys):
            raise PairingError(f"{cond}: duplicate (domain, task, seed) at r={r}")
        if units is not None and u != units:
            raise PairingError(f"{cond}: r-components cover different (domain, task, seed)")
        units = u
        parts.append(part)
    rows = pd.concat(parts) if len(parts) > 1 else parts[0]
    _check_nan(rows, cond, cols)
    return rows, units


def _check_nan(rows, cond, cols) -> None:
    for c in cols:
        if rows[c].isna().any():
            raise PairingError(f"{cond}: NaN in column {c!r}")


def _task_sums(rows: pd.DataFrame, num: str, den: str | None, W: BootWeights):
    idx = []
    for k in zip(rows["domain"], rows["task"]):
        j = W.index.get(k)
        if j is None:
            raise PairingError(f"task {k} is not in the bootstrap weights")
        idx.append(j)
    idx = np.asarray(idx)
    n = len(W.tasks)
    present = np.bincount(idx, minlength=n) > 0
    if not present.all():
        # A cluster of W may hold no rows only when every block of it in these rows' seeds is
        # excluded (U14, A2), e.g. a task excluded in every seed while W keeps the manifest's
        # fixed task set (PREREG §4.1): it contributes 0 to the sums.
        seeds = {int(s) for s in rows["seed"].unique()}
        gone = [W.tasks[j] for j in np.flatnonzero(~present)
                if not seeds or not all((W.tasks[j][0], str(W.tasks[j][1]), s) in W.excluded
                                        for s in seeds)]
        if gone:
            raise PairingError(f"condition misses {len(gone)} task(s), e.g. {gone[:5]}")
    num_t = np.bincount(idx, weights=rows[num].to_numpy(dtype=float), minlength=n)
    den_w = None if den is None else rows[den].to_numpy(dtype=float)
    den_t = np.bincount(idx, weights=den_w, minlength=n).astype(float)
    return num_t, den_t


def _estimate(df, num, den, cond, W, got=None) -> tuple["Boot", frozenset]:
    cols = (num,) if den is None else (num, den)
    rows, units = _cond_rows(df, cond, cols, got)
    num_t, den_t = _task_sums(rows, num, den, W)
    with np.errstate(divide="ignore", invalid="ignore"):
        point = float(np.float64(num_t.sum()) / np.float64(den_t.sum()))
        dist = (W.matrix @ num_t) / (W.matrix @ den_t)
    return Boot(point, dist, W.key), units


def check_paired(df, conds) -> frozenset:
    """Raise PairingError unless every condition covers the same (domain, task, seed) units."""
    return _check_units(conds, [_cond_rows(df, c) for c in conds])


def _check_units(conds, got) -> frozenset:
    """check_paired on the conditions' _cond_rows results `got`."""
    sets = [u for _, u in got]
    for c, u in zip(conds[1:], sets[1:]):
        if u != sets[0]:
            raise PairingError(f"{as_cond(c)} and {as_cond(conds[0])} are not paired "
                               f"({len(u ^ sets[0])} unmatched (domain, task, seed))")
    return sets[0]


def complete_seeds(df, conds, excluded=(), expected=None) -> list:
    """Seeds in which every condition has every expected (domain, task) block.

    PREREG U15: each contrast uses every seed in which all of its conditions are complete.
    Expected blocks of a seed = the global task set `expected` (review B2: the study manifest's
    (domain, task) minus whole-task exclusions, e.g. W.expected; None = every (domain, task)
    with an episode in ANY seed of `df`), minus the (domain, task, seed) blocks in `excluded`
    (PREREG §11 U14 and A2 exclusions, e.g. W.excluded). So a seed that has not run a task, or
    has only some conditions of it, is incomplete, whatever the other seeds hold.
    """
    return [s for s, missing in _seed_gaps(df, conds, excluded, expected).items() if not missing]


def _seed_gaps(df, conds, excluded=(), expected=None) -> dict:
    """{seed: number of expected (domain, task, condition) cells it lacks (or has extra)}."""
    tasks = as_tasks(expected)
    if tasks is None:
        tasks = set(zip(df["domain"], df["task"].astype(str)))
    excluded = as_blocks(excluded)
    out = {}
    for seed in sorted(df["seed"].unique()):
        ref = {(d, t) for d, t in tasks if (d, t, int(seed)) not in excluded}
        gaps = 0
        for c in conds:
            got = _seed_units(df, seed, c)
            if got is None:               # no episodes, duplicates, unpaired r-components
                gaps += max(1, len(ref))
                continue
            gaps += len(got ^ ref)
        out[int(seed)] = gaps
    return out


# id(df) -> {seed: (df's rows of that seed, {Cond: _seed_units result})}; an entry is dropped
# when its df is collected, so a reused id never hits. shortcut: assumes a df's key columns are
# not edited in place after a complete_seeds/whole_seeds call; clear the entry if one ever is.
_SEED_UNITS: dict = {}


def _seed_units(df, seed, cond) -> set | None:
    """{(domain, task as str)} of cond's episodes in this seed, None on PairingError."""
    memo = _SEED_UNITS.get(id(df))
    if memo is None:
        memo = _SEED_UNITS[id(df)] = {}
        weakref.finalize(df, _SEED_UNITS.pop, id(df), None)
    if seed not in memo:
        memo[seed] = (df[df["seed"] == seed], {})
    sub, units = memo[seed]
    cond = as_cond(cond)
    if cond not in units:
        try:
            units[cond] = {(d, str(t)) for d, t, _ in _cond_rows(sub, cond)[1]}
        except PairingError:
            units[cond] = None
    return units[cond]


def whole_seeds(df, conds, excluded=(), expected=None) -> tuple[list, dict]:
    """Amendment A2's seed-level rule: (complete seeds, {incomplete seed: missing cells}).

    A seed enters the primary analysis only if it is complete AS A WHOLE: every expected
    (domain, task) block (see complete_seeds) in every one of `conds` (the study's
    conditions). A partly run seed is dropped from every contrast, not only from the
    contrasts that touch its missing cells."""
    gaps = _seed_gaps(df, conds, excluded, expected)
    return [s for s, g in gaps.items() if not g], {s: g for s, g in gaps.items() if g}


def boot_ratio(df, num: str, den: str, cond, W: BootWeights) -> "Boot":
    """Ratio of sums Σnum/Σden over the condition's episodes (e.g. tokens per success)."""
    return _estimate(df, num, den, cond, W)[0]


def boot_mean(df, outcome: str, cond, W: BootWeights) -> "Boot":
    """Mean of a per-episode outcome over the condition's episodes (task-weighted per replicate)."""
    return _estimate(df, outcome, None, cond, W)[0]


def contrast(df, outcome: str, a, b, W: BootWeights, den: str | None = None) -> "Boot":
    """Paired contrast A − B of a mean (den=None) or a ratio of sums (den=column)."""
    check_paired(df, [a, b])
    return _estimate(df, outcome, den, a, W)[0] - _estimate(df, outcome, den, b, W)[0]


# --- bootstrap results --------------------------------------------------------------------------

@dataclass(frozen=True, eq=False)
class Boot:
    """A statistic: full-sample point estimate and its replicate distribution under one W."""

    point: float
    dist: np.ndarray
    wkey: tuple = field(repr=False)

    def _other(self, o):
        if isinstance(o, Boot):
            if o.wkey != self.wkey:
                raise ValueError("Boots come from different bootstrap weights")
            return o.point, o.dist
        return float(o), float(o)

    def _op(self, o, f):
        p, d = self._other(o)
        with np.errstate(divide="ignore", invalid="ignore"):
            return Boot(float(f(np.float64(self.point), p)), f(self.dist, d), self.wkey)

    def __sub__(self, o): return self._op(o, np.subtract)
    def __add__(self, o): return self._op(o, np.add)
    def __truediv__(self, o): return self._op(o, np.true_divide)
    def __neg__(self): return Boot(-self.point, -self.dist, self.wkey)

    def __mul__(self, k):
        if isinstance(k, Boot):
            return self._op(k, np.multiply)
        return Boot(self.point * float(k), self.dist * float(k), self.wkey)

    __rmul__ = __mul__

    def ci(self, alpha: float = DEFAULT_ALPHA) -> tuple[float, float]:
        return percentile_ci(self.dist, alpha)

    def p_two_sided(self, null: float = 0.0) -> float:
        return p_two_sided(self.dist, null)

    def summary(self, alpha: float = DEFAULT_ALPHA, null: float = 0.0) -> dict:
        lo, hi = self.ci(alpha)
        return {"point": self.point, "ci_lo": lo, "ci_hi": hi,
                "p": self.p_two_sided(null), "n_boot": int(self.dist.size)}


# --- intervals and p-values ---------------------------------------------------------------------

def percentile_ci(dist, alpha: float = DEFAULT_ALPHA) -> tuple[float, float]:
    """Percentile CI (alpha/2, 1 − alpha/2), numpy "linear" quantiles, safe for ±inf.

    Equals numpy.quantile on finite data; where numpy would give inf − inf = NaN, returns the
    infinite neighbour. Any NaN in dist gives (NaN, NaN).
    """
    x = np.sort(np.asarray(dist, dtype=float))
    if x.size == 0 or np.isnan(x).any():
        return (float("nan"), float("nan"))
    out = []
    for q in (alpha / 2, 1 - alpha / 2):
        h = (x.size - 1) * q
        lo, hi = int(np.floor(h)), int(np.ceil(h))
        frac = h - lo
        if frac == 0 or x[lo] == x[hi]:
            out.append(float(x[lo]))
        else:
            out.append(float(x[lo] + frac * (x[hi] - x[lo])))
    return out[0], out[1]


def _nan_guard(dist) -> np.ndarray | None:
    d = np.asarray(dist, dtype=float)
    return None if np.isnan(d).any() else d


def p_two_sided(dist, null: float = 0.0) -> float:
    """min(1, 2·min((1+#{δ* ≤ null})/(B+1), (1+#{δ* ≥ null})/(B+1))) (PREREG §4.2)."""
    d = _nan_guard(dist)
    if d is None:
        return float("nan")
    b1 = d.size + 1
    return float(min(1.0, 2 * min((1 + (d <= null).sum()) / b1, (1 + (d >= null).sum()) / b1)))


def p_margin_upper(dist, m: float) -> float:
    """One-sided p for H0: δ ≥ m (claim δ < m): (1+#{δ* ≥ m})/(B+1)."""
    d = _nan_guard(dist)
    return float("nan") if d is None else float((1 + (d >= m).sum()) / (d.size + 1))


def p_margin_lower(dist, m: float) -> float:
    """One-sided p for H0: δ ≤ m (claim δ > m): (1+#{δ* ≤ m})/(B+1)."""
    d = _nan_guard(dist)
    return float("nan") if d is None else float((1 + (d <= m).sum()) / (d.size + 1))


def tost_p(dist, margin: float) -> float:
    """Bootstrap TOST p for equivalence within ±margin: max(p(H0: δ ≥ +m), p(H0: δ ≤ −m))."""
    if not margin > 0:
        raise ValueError("margin must be > 0")
    return max(p_margin_upper(dist, margin), p_margin_lower(dist, -margin))


# --- selection inside replicates ----------------------------------------------------------------

def boot_means(df, outcome: str, conds, W: BootWeights, den: str | None = None) -> list[Boot]:
    """One Boot per condition (mean, or ratio of sums with den), after checking they are paired."""
    conds = list(conds)
    got = [_cond_rows(df, c) for c in conds]    # selected once: pairing check and estimates
    _check_units(conds, got)
    return [_estimate(df, outcome, den, c, W, g)[0] for c, g in zip(conds, got)]


@dataclass(frozen=True, eq=False)
class Selection:
    """Which candidate was selected: on the full sample, and separately in each replicate."""

    how: str
    point_index: int
    index: np.ndarray


def _stack(boots: Sequence[Boot]) -> tuple[np.ndarray, np.ndarray]:
    if not boots:
        raise ValueError("no candidates")
    for b in boots[1:]:
        if b.wkey != boots[0].wkey:
            raise ValueError("Boots come from different bootstrap weights")
    return np.array([b.point for b in boots]), np.vstack([b.dist for b in boots])


def select(boots: Sequence[Boot], how: str = "max") -> tuple[Boot, Selection]:
    """Best (how="max") or worst ("min") candidate, re-selected inside every replicate.

    The point estimate uses the full-sample argmax/argmin; replicate b uses the argmax/argmin of
    the replicate-b values. Ties go to the earliest candidate. The Selection lets take() read a
    second statistic from the same selected candidate (e.g. TPS of the best-accuracy policy).
    """
    if how not in ("max", "min"):
        raise ValueError("how must be 'max' or 'min'")
    pts, dists = _stack(boots)
    arg = np.argmax if how == "max" else np.argmin
    sel = Selection(how, int(arg(pts)), arg(dists, axis=0))
    return take(boots, sel), sel


def take(boots: Sequence[Boot], sel: Selection) -> Boot:
    """The statistic of the candidate chosen by sel, replicate by replicate."""
    pts, dists = _stack(boots)
    dist = dists[sel.index, np.arange(dists.shape[1])]
    return Boot(float(pts[sel.point_index]), dist, boots[0].wkey)


def gap(boots: Sequence[Boot]) -> Boot:
    """max − min across candidates, re-selected per replicate (always ≥ 0)."""
    return select(boots, "max")[0] - select(boots, "min")[0]


def range_test_p(boots: Sequence[Boot]) -> float:
    """p for H0 "all candidates equal" against the observed max − min (PREREG §5.1).

    Each candidate's replicates are centred on its full-sample value, the centred max − min is
    taken per replicate, and p = (1 + #{centred gap ≥ observed gap}) / (B + 1).
    """
    pts, dists = _stack(boots)
    if np.isnan(dists).any():
        return float("nan")
    centred = dists - pts[:, None]
    g0 = centred.max(axis=0) - centred.min(axis=0)
    observed = pts.max() - pts.min()
    return float((1 + (g0 >= observed).sum()) / (g0.size + 1))


# --- multiplicity -------------------------------------------------------------------------------

def holm(pvals) -> np.ndarray:
    """Holm step-down adjusted p-values, in input order (as statsmodels multipletests "holm").

    adj_(i) = max_{j ≤ i} min(1, (m − j + 1) · p_(j)) over the ascending order p_(1) ≤ … ≤ p_(m).
    Apply once per family: the family-A contrasts, the RQ3 family and the margin tests separately.
    """
    p = np.asarray(pvals, dtype=float)
    if p.ndim != 1 or p.size == 0 or np.isnan(p).any() or (p < 0).any() or (p > 1).any():
        raise ValueError("pvals must be a non-empty 1-D sequence of values in [0, 1]")
    m = p.size
    order = np.argsort(p, kind="stable")
    adj_sorted = np.maximum.accumulate(np.minimum(1.0, (m - np.arange(m)) * p[order]))
    adj = np.empty(m)
    adj[order] = adj_sorted
    return adj


def holm_reject(pvals, alpha: float = DEFAULT_ALPHA) -> np.ndarray:
    """Holm rejections at family-wise level alpha (adjusted p ≤ alpha, as statsmodels)."""
    return holm(pvals) <= alpha


# --- agreement ----------------------------------------------------------------------------------

def cohen_kappa(matrix) -> float:
    """Cohen's κ from a K×K contingency matrix (rows: rater 1, columns: rater 2, cells: counts).

    κ = (p_o − p_e) / (1 − p_e); NaN when p_e = 1 (both raters use one and the same category).
    Per-category κ (spec §6.12) = this on the 2×2 one-vs-rest matrix.
    """
    m = np.asarray(matrix, dtype=float)
    if m.ndim != 2 or m.shape[0] != m.shape[1] or (m < 0).any() or m.sum() == 0:
        raise ValueError("matrix must be a square, non-negative count matrix with a positive total")
    n = m.sum()
    po = np.trace(m) / n
    pe = float(m.sum(axis=1) @ m.sum(axis=0)) / n**2
    if np.isclose(pe, 1.0):
        return float("nan")
    return float((po - pe) / (1 - pe))


def confusion_matrix(a, b, labels=None) -> np.ndarray:
    """Counts of (a[i], b[i]) pairs; rows follow a, columns b, both in `labels` order (default sorted)."""
    a, b = list(a), list(b)
    if len(a) != len(b):
        raise ValueError("label sequences differ in length")
    labels = sorted(set(a) | set(b)) if labels is None else list(labels)
    pos = {lab: i for i, lab in enumerate(labels)}
    unknown = (set(a) | set(b)) - set(pos)
    if unknown:
        raise ValueError(f"labels not listed: {sorted(map(str, unknown))}")
    m = np.zeros((len(labels), len(labels)), dtype=np.int64)
    np.add.at(m, ([pos[x] for x in a], [pos[y] for y in b]), 1)
    return m
