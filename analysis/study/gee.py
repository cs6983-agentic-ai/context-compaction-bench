"""GEE robustness models of the per-episode outcomes (spec §6.11 SHOULD, PREREG §8.6).

A cluster-robust check next to the primary bootstrap; it never changes a verdict. Specification
(plan P6e, decisions 1–9; PREREG names GEE but does not specify it):

    family / link      binomial / logit. An outcome of k events in n trials per episode (gold
                       writes correct, gold writes missing) is expanded to n Bernoulli rows, k of
                       them 1 — the binomial likelihood. Binary outcomes (task success, any
                       confusion) are one row per episode.
    clusters           task, keyed by (domain, task): every condition and seed of a task.
    working corr.      exchangeable (default) or independence; inference always uses the robust
                       sandwich covariance, so the working correlation affects efficiency only.
    fixed effects      condition (L0, and each policy × r cell: policy × r saturated), L0 the
                       reference; domain (airline the reference) when both are present; optional
                       extra covariates (numeric as is, other columns dummy-coded).

Outputs: GEEFit.table, one row per coefficient with its odds ratio, robust 95% Wald CI and p, and
the naive GLM SE (independent rows, model-based) beside the robust SE; GEEFit.info (model facts);
gee_contrasts(fit), the T1 contrasts that have a GEE analogue; gee_tables / run write
T10_gee and T11_gee_contrasts (.csv, .tex, .md). Columns are read through hypotheses.Columns.
Rows are sorted before fitting, so a fit does not depend on the input row order.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

from analysis.study.hypotheses import Columns

REFERENCE = "L0"
SINGLE = ("L1", "L2", "L3")
HYBRID = "L4"
COMPACTING = SINGLE + (HYBRID,)
CLUSTER = ("domain", "task")
TABLE_COLUMNS = ["outcome", "term", "kind", "policy", "r", "coef", "se", "se_naive", "z", "p",
                 "odds_ratio", "ci_lo", "ci_hi"]


class GEEDegenerateError(ValueError):
    """The data cannot identify the model (an all-event or no-event cell, a constant outcome,
    fewer than two clusters)."""


# --- outcomes ----------------------------------------------------------------------------------

@dataclass(frozen=True)
class Outcome:
    """events: column of events per episode (a share of `trials` when share=True); trials: column
    of trials per episode, or None for a 0/1 outcome."""

    name: str
    label: str
    events: str
    trials: str | None = None
    share: bool = False


OUTCOME_NAMES = ("accuracy", "missing", "success", "confused")


def outcome_spec(name: str, cols: Columns = Columns()) -> Outcome:
    """The Outcome for one of OUTCOME_NAMES, with column names taken from `cols`."""
    specs = {
        "accuracy": Outcome("accuracy", "gold write correct", cols.accuracy, cols.n_gold, True),
        "missing": Outcome("missing", "gold write missing", cols.n_missing, cols.n_gold),
        "success": Outcome("success", "task success", cols.success),
        "confused": Outcome("confused", "any same-customer confusion", cols.confused),
    }
    if name not in specs:
        raise ValueError(f"unknown outcome {name!r}; expected one of {OUTCOME_NAMES}")
    return specs[name]


def outcome_columns(name: str, cols: Columns = Columns()) -> list[str]:
    o = outcome_spec(name, cols)
    return [c for c in (o.events, o.trials) if c is not None]


# --- data --------------------------------------------------------------------------------------

def cond_label(policy: str, r) -> str:
    """'L0' for the reference, else '<policy>@<r>' (e.g. 'L2@0.5')."""
    return policy if policy == REFERENCE or r is None or pd.isna(r) else f"{policy}@{float(r):g}"


def _events_trials(df: pd.DataFrame, o: Outcome) -> tuple[np.ndarray, np.ndarray]:
    need = [c for c in (o.events, o.trials) if c is not None]
    absent = [c for c in need if c not in df.columns]
    if absent:
        raise KeyError(f"outcome {o.name!r} needs columns {absent}")
    if o.trials is None:
        n = np.ones(len(df), dtype=np.int64)
        k = df[o.events].to_numpy(dtype=float)
    else:
        n_f = df[o.trials].to_numpy(dtype=float)
        if (n_f <= 0).any() or not np.allclose(n_f, np.round(n_f)):
            raise ValueError(f"{o.trials}: trials must be positive whole numbers")
        n = np.round(n_f).astype(np.int64)
        k = df[o.events].to_numpy(dtype=float) * (n if o.share else 1)
    if not np.allclose(k, np.round(k), atol=1e-6):
        raise ValueError(f"{o.events}: events per episode must be a whole number"
                         + (f" of {o.trials}" if o.share else ""))
    k = np.round(k).astype(np.int64)
    if (k < 0).any() or (k > n).any():
        raise ValueError(f"{o.events}: events must lie in [0, trials]")
    return k, n


def _dummies(values: pd.Series, levels: list, prefix: str) -> pd.DataFrame:
    return pd.DataFrame({f"{prefix}[{lv}]": (values == lv).astype(float).to_numpy()
                         for lv in levels}, index=values.index)


def _condition_order(labels) -> list[str]:
    def key(lab):
        if lab == REFERENCE:
            return (0, "", 0.0)
        p, r = lab.split("@")
        return (1, p, float(r))
    return sorted(set(labels), key=key)


@dataclass(frozen=True)
class Design:
    """Expanded rows: y (0/1), X (with 'Intercept'), groups (cluster codes), plus bookkeeping."""

    y: np.ndarray
    X: pd.DataFrame
    groups: np.ndarray
    episodes: pd.DataFrame          # sorted episodes with `condition`, `_k`, `_n`
    conditions: list[str]
    domain_reference: str | None


def design(df: pd.DataFrame, outcome: Outcome, covariates=(), reference: str = REFERENCE
           ) -> Design:
    """Sort episodes, expand events/trials to Bernoulli rows and build the design matrix."""
    for c in ("domain", "task", "seed", "policy", "r"):
        if c not in df.columns:
            raise KeyError(f"episode table lacks column {c!r}")
    absent = [c for c in covariates if c not in df.columns]
    if absent:
        raise KeyError(f"covariates {absent} not in the episode table")
    ep = df.copy()
    ep["task"] = ep["task"].astype(str)
    ep["condition"] = [cond_label(p, r) for p, r in zip(ep["policy"], ep["r"])]
    sort = ["domain", "task", "seed", "condition"] + (["episode_id"] if "episode_id" in ep else [])
    ep = ep.sort_values(sort, kind="mergesort").reset_index(drop=True)
    k, n = _events_trials(ep, outcome)
    ep["_k"], ep["_n"] = k, n
    conds = _condition_order(ep["condition"])
    if reference not in conds:
        raise ValueError(f"reference condition {reference!r} is absent from the data")
    _check_identifiable(ep, outcome)

    blocks = [pd.DataFrame({"Intercept": np.ones(len(ep))}),
              _dummies(ep["condition"], [c for c in conds if c != reference], "condition")]
    domains = sorted(ep["domain"].unique())
    dom_ref = domains[0] if len(domains) > 1 else None
    if dom_ref is not None:
        blocks.append(_dummies(ep["domain"], domains[1:], "domain"))
    for cov in covariates:
        s = ep[cov]
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            blocks.append(pd.DataFrame({cov: s.astype(float).to_numpy()}))
        else:
            lv = sorted(s.astype(str).unique())
            blocks.append(_dummies(s.astype(str), lv[1:], cov))
    X_ep = pd.concat(blocks, axis=1)

    rep = np.repeat(np.arange(len(ep)), n)
    pos = np.arange(len(rep)) - np.repeat(np.cumsum(n) - n, n)
    y = (pos < k[rep]).astype(float)
    X = X_ep.iloc[rep].reset_index(drop=True)
    keys = ep["domain"].astype(str) + "\x1f" + ep["task"]
    groups = pd.factorize(keys, sort=True)[0][rep]
    return Design(y, X, groups, ep, conds, dom_ref)


def _check_identifiable(ep: pd.DataFrame, o: Outcome):
    k, n = ep["_k"].sum(), ep["_n"].sum()
    if k == 0 or k == n:
        raise GEEDegenerateError(f"outcome {o.name!r} is constant ({k} of {n} events): "
                                 "nothing to model")
    n_clusters = ep.groupby(list(CLUSTER)).ngroups
    if n_clusters < 2:
        raise GEEDegenerateError(f"outcome {o.name!r}: {n_clusters} task cluster; "
                                 "a cluster-robust covariance needs at least 2")
    unit = "gold writes" if o.trials is not None else "episodes"
    for col, what in (("condition", "condition"), ("domain", "domain")):
        g = ep.groupby(col, sort=True)[["_k", "_n"]].sum()
        for lv, (kk, nn) in g.iterrows():
            if kk in (0, nn):
                kind = "all events" if kk == nn else "no events"
                raise GEEDegenerateError(
                    f"outcome {o.name!r}: {what} {lv} has {kk} of {nn} {unit} with the event "
                    f"({kind}; an all-correct or all-wrong cell): its odds ratio is infinite and "
                    "the model is not identified. Drop or merge the cell, or report the "
                    "bootstrap only.")


# --- fit ---------------------------------------------------------------------------------------

@dataclass(frozen=True, eq=False)
class GEEFit:
    """table: one row per coefficient (TABLE_COLUMNS). params / cov: robust estimates (named by
    term), for contrasts. info: model facts (family, link, clusters, convergence, ...)."""

    outcome: str
    table: pd.DataFrame
    params: pd.Series
    cov: pd.DataFrame
    info: dict = field(default_factory=dict)


def _structure(name: str):
    import statsmodels.api as sm
    structures = {"exchangeable": sm.cov_struct.Exchangeable,
                  "independence": sm.cov_struct.Independence}
    if name not in structures:
        raise ValueError(f"cov_struct must be one of {sorted(structures)}")
    return structures[name]()


def fit_gee(df: pd.DataFrame, outcome: str, *, cols: Columns = Columns(),
            cov_struct: str = "exchangeable", covariates=(), reference: str = REFERENCE,
            alpha: float = 0.05, maxiter: int = 100) -> GEEFit:
    """Binomial-logit GEE of `outcome` (one of OUTCOME_NAMES) on condition (+ domain), clustered
    by task. Raises GEEDegenerateError when the data cannot identify the model."""
    import statsmodels
    import statsmodels.api as sm
    from statsmodels.tools.sm_exceptions import ConvergenceWarning

    o = outcome_spec(outcome, cols)
    d = design(df, o, covariates=list(covariates), reference=reference)
    model = sm.GEE(d.y, d.X, groups=d.groups, family=sm.families.Binomial(),
                   cov_struct=_structure(cov_struct))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = model.fit(maxiter=maxiter, cov_type="robust")
        naive = sm.GLM(d.y, d.X, family=sm.families.Binomial()).fit()
    msgs = sorted({str(w.message) for w in caught})
    converged = bool(getattr(res, "converged", True)) and not any(
        issubclass(w.category, ConvergenceWarning) for w in caught)

    names = list(d.X.columns)
    params = pd.Series(np.asarray(res.params, dtype=float), index=names)
    cov = pd.DataFrame(np.asarray(res.cov_params(), dtype=float), index=names, columns=names)
    se = np.sqrt(np.diag(cov.to_numpy()))
    se_naive = np.asarray(naive.bse, dtype=float)
    z = params.to_numpy() / se
    q = sps.norm.ppf(1 - alpha / 2)
    rows = []
    for j, term in enumerate(names):
        kind, policy, r = _term_kind(term)
        b = params.iloc[j]
        rows.append({"outcome": o.name, "term": term, "kind": kind, "policy": policy, "r": r,
                     "coef": b, "se": se[j], "se_naive": se_naive[j], "z": z[j],
                     "p": float(2 * sps.norm.sf(abs(z[j]))), "odds_ratio": float(np.exp(b)),
                     "ci_lo": float(np.exp(b - q * se[j])), "ci_hi": float(np.exp(b + q * se[j]))})
    table = pd.DataFrame(rows, columns=TABLE_COLUMNS)

    sizes = np.bincount(d.groups)
    dep = getattr(model.cov_struct, "dep_params", None)
    info = {
        "outcome": o.name, "label": o.label, "events": o.events, "trials": o.trials,
        "family": "binomial", "link": "logit", "cov_struct": cov_struct, "cov_type": "robust",
        "clusters": "task (domain, task)", "n_clusters": int(len(sizes)),
        "cluster_size_min": int(sizes.min()), "cluster_size_max": int(sizes.max()),
        "n_obs": int(len(d.y)), "n_episodes": int(len(d.episodes)),
        "n_events": int(d.y.sum()), "reference": reference,
        "domain_reference": d.domain_reference, "conditions": d.conditions,
        "covariates": list(covariates),
        "dep_param": float(dep) if np.ndim(dep) == 0 and dep is not None else None,
        "converged": converged, "warnings": msgs, "alpha": alpha,
        "statsmodels": statsmodels.__version__,
    }
    return GEEFit(o.name, table, params, cov, info)


def _term_kind(term: str):
    if term == "Intercept":
        return "intercept", "", np.nan
    if term.startswith("condition["):
        lab = term[len("condition["):-1]
        p, r = lab.split("@")
        return "condition", p, float(r)
    if term.startswith("domain["):
        return "domain", "", np.nan
    return "covariate", "", np.nan
