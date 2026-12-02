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

PREREG §8.6 models (fp4-35k.29, DEVIATIONS D64), from leaves.csv, written beside T10/T11 as
T10c_gee, T10c_gee_models and T11c_gee_contrasts (T10/T11 are unchanged):

    accuracy_tool      fit_write_tool: gold write correct ~ condition + write tool, one row per
                       effective gold write (FP2 §2.6's first model). The tool, keyed
                       '<domain>:<tool>', nests domain, so there is no domain term.
    leaf_error         fit_provenance: high-information leaf wrong (primary scoring) ~ condition
                       × provenance (L0-run label) + write tool + tokens since visible (L0 run,
                       per 1k), on the H2 leaves (FP2 §2.6's second model); gee_contrasts gives
                       e_rec, e_dia and the A9 interaction I on the log-odds scale.

If the exchangeable working correlation does not converge for one of these, the fit falls back to
independence and T10c_gee_models says so (_estimate86).

Estimand: accuracy (T10) and accuracy_tool weigh every gold write equally on the log-odds scale
(write-weighted); the primary accuracy is the mean over episodes of the per-episode share
(PREREG §3). GEE odds ratios are therefore not on the scale of the T1 contrasts.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats as sps

from analysis.study import figures as fg
from analysis.study.hypotheses import Columns

REFERENCE = "L0"
SINGLE = ("L1", "L2", "L3")
HYBRID = "L4"
COMPACTING = SINGLE + (HYBRID,)
CLUSTER = ("domain", "task")
TABLE_COLUMNS = [
    "outcome",
    "term",
    "kind",
    "policy",
    "r",
    "coef",
    "se",
    "se_naive",
    "z",
    "p",
    "odds_ratio",
    "ci_lo",
    "ci_hi",
]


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
        raise ValueError(
            f"{o.events}: events per episode must be a whole number"
            + (f" of {o.trials}" if o.share else "")
        )
    k = np.round(k).astype(np.int64)
    if (k < 0).any() or (k > n).any():
        raise ValueError(f"{o.events}: events must lie in [0, trials]")
    return k, n


def _dummies(values: pd.Series, levels: list, prefix: str) -> pd.DataFrame:
    return pd.DataFrame(
        {f"{prefix}[{lv}]": (values == lv).astype(float).to_numpy() for lv in levels},
        index=values.index,
    )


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
    episodes: pd.DataFrame  # sorted episodes with `condition`, `_k`, `_n`
    conditions: list[str]
    domain_reference: str | None


def design(df: pd.DataFrame, outcome: Outcome, covariates=(), reference: str = REFERENCE) -> Design:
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

    blocks = [
        pd.DataFrame({"Intercept": np.ones(len(ep))}),
        _dummies(ep["condition"], [c for c in conds if c != reference], "condition"),
    ]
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
        raise GEEDegenerateError(
            f"outcome {o.name!r} is constant ({k} of {n} events): nothing to model"
        )
    n_clusters = ep.groupby(list(CLUSTER)).ngroups
    if n_clusters < 2:
        raise GEEDegenerateError(
            f"outcome {o.name!r}: {n_clusters} task cluster; "
            "a cluster-robust covariance needs at least 2"
        )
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
                    "bootstrap only."
                )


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

    structures = {
        "exchangeable": sm.cov_struct.Exchangeable,
        "independence": sm.cov_struct.Independence,
    }
    if name not in structures:
        raise ValueError(f"cov_struct must be one of {sorted(structures)}")
    return structures[name]()


def _estimate(
    y, X: pd.DataFrame, groups, outcome: str, cov_struct: str, alpha: float, maxiter: int
):
    """Fit the binomial-logit GEE (robust covariance) and the naive GLM of y on X by groups.

    Returns (table, params, cov, facts): the TABLE_COLUMNS coefficient table, the robust estimates
    and covariance (named by term), and the model facts shared by every fit."""
    import statsmodels
    import statsmodels.api as sm
    from statsmodels.tools.sm_exceptions import ConvergenceWarning

    model = sm.GEE(
        y, X, groups=groups, family=sm.families.Binomial(), cov_struct=_structure(cov_struct)
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = model.fit(maxiter=maxiter, cov_type="robust")
        naive = sm.GLM(y, X, family=sm.families.Binomial()).fit()
    msgs = sorted({str(w.message) for w in caught})
    converged = bool(getattr(res, "converged", True)) and not any(
        issubclass(w.category, ConvergenceWarning) for w in caught
    )

    names = list(X.columns)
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
        rows.append(
            {
                "outcome": outcome,
                "term": term,
                "kind": kind,
                "policy": policy,
                "r": r,
                "coef": b,
                "se": se[j],
                "se_naive": se_naive[j],
                "z": z[j],
                "p": float(2 * sps.norm.sf(abs(z[j]))),
                "odds_ratio": float(np.exp(b)),
                "ci_lo": float(np.exp(b - q * se[j])),
                "ci_hi": float(np.exp(b + q * se[j])),
            }
        )
    table = pd.DataFrame(rows, columns=TABLE_COLUMNS)

    sizes = np.bincount(groups)
    dep = getattr(model.cov_struct, "dep_params", None)
    facts = {
        "family": "binomial",
        "link": "logit",
        "cov_struct": cov_struct,
        "cov_type": "robust",
        "clusters": "task (domain, task)",
        "n_clusters": int(len(sizes)),
        "cluster_size_min": int(sizes.min()),
        "cluster_size_max": int(sizes.max()),
        "n_obs": int(len(y)),
        "n_events": int(np.sum(y)),
        "dep_param": float(dep) if np.ndim(dep) == 0 and dep is not None else None,
        "converged": converged,
        "warnings": msgs,
        "alpha": alpha,
        "statsmodels": statsmodels.__version__,
    }
    return table, params, cov, facts


def fit_gee(
    df: pd.DataFrame,
    outcome: str,
    *,
    cols: Columns = Columns(),
    cov_struct: str = "exchangeable",
    covariates=(),
    reference: str = REFERENCE,
    alpha: float = 0.05,
    maxiter: int = 100,
) -> GEEFit:
    """Binomial-logit GEE of `outcome` (one of OUTCOME_NAMES) on condition (+ domain), clustered
    by task. Raises GEEDegenerateError when the data cannot identify the model."""
    o = outcome_spec(outcome, cols)
    d = design(df, o, covariates=list(covariates), reference=reference)
    table, params, cov, f = _estimate(d.y, d.X, d.groups, o.name, cov_struct, alpha, maxiter)
    info = {
        "outcome": o.name,
        "label": o.label,
        "events": o.events,
        "trials": o.trials,
        "family": f["family"],
        "link": f["link"],
        "cov_struct": cov_struct,
        "cov_type": f["cov_type"],
        "clusters": f["clusters"],
        "n_clusters": f["n_clusters"],
        "cluster_size_min": f["cluster_size_min"],
        "cluster_size_max": f["cluster_size_max"],
        "n_obs": f["n_obs"],
        "n_episodes": int(len(d.episodes)),
        "n_events": f["n_events"],
        "reference": reference,
        "domain_reference": d.domain_reference,
        "conditions": d.conditions,
        "covariates": list(covariates),
        "dep_param": f["dep_param"],
        "converged": f["converged"],
        "warnings": f["warnings"],
        "alpha": alpha,
        "statsmodels": f["statsmodels"],
    }
    return GEEFit(o.name, table, params, cov, info)


def _term_kind(term: str):
    if term == "Intercept":
        return "intercept", "", np.nan
    if term.startswith("condition[") and term.endswith(f":{DIALOGUE_TERM}"):
        p, r = term[len("condition[") : -len(f"]:{DIALOGUE_TERM}")].split("@")
        return "condition:provenance", p, float(r)
    if term.startswith("tool["):
        return "tool", "", np.nan
    if term == DIALOGUE_TERM:
        return "provenance", "", np.nan
    if term.startswith("condition["):
        lab = term[len("condition[") : -1]
        p, r = lab.split("@")
        return "condition", p, float(r)
    if term.startswith("domain["):
        return "domain", "", np.nan
    return "covariate", "", np.nan


# --- PREREG §8.6 models: write tool; provenance (fp4-35k.29, D64) -----------------------------

DIALOGUE = "dialogue"
RECORD_ONLY = "record-only"
DIALOGUE_TERM = f"provenance[{DIALOGUE}]"
TOKENS_TERM = "tokens_since_visible_k"
NEVER_VISIBLE_TERM = "never_visible_l0"
IDENTITY = ("episode_id", "domain", "task", "seed", "policy", "r")
WRITE_TOOL = "accuracy_tool"
LEAF_ERROR = "leaf_error"
SECTION86 = (WRITE_TOOL, LEAF_ERROR)
FORMULAS = {
    WRITE_TOOL: "gold write correct ~ condition (policy x r, L0 ref.) + write tool",
    LEAF_ERROR: "leaf wrong ~ condition x provenance (L0-run label) + write tool "
    "+ tokens since visible (L0 run, per 1k)",
}


def _identity(df: pd.DataFrame) -> pd.DataFrame:
    for c in IDENTITY:
        if c not in df.columns:
            raise KeyError(f"episode table lacks column {c!r}")
    ep = df[list(IDENTITY)].copy()
    ep["task"] = ep["task"].astype(str)
    ep["condition"] = [cond_label(p, r) for p, r in zip(ep["policy"], ep["r"])]
    return ep


def _need(leaves: pd.DataFrame, columns, what: str):
    absent = [c for c in columns if c not in leaves.columns]
    if absent:
        raise KeyError(f"leaves.csv lacks {', '.join(absent)} (needed by the {what})")


def _sorted(rows: pd.DataFrame, extra) -> pd.DataFrame:
    keys = ["domain", "task", "seed", "condition", "episode_id"] + list(extra)
    return rows.sort_values(keys, kind="mergesort").reset_index(drop=True)


def write_rows(df: pd.DataFrame, leaves: pd.DataFrame, cols: Columns = Columns()) -> pd.DataFrame:
    """One row per effective gold write of the episodes in `df`: identity, condition, tool and
    correct (0/1), taken from leaves.csv (every gold write has at least one leaf).

    Checked against the episode table: each episode's writes must number n_gold_writes and its
    correct writes accuracy × n_gold_writes (= n_correct); a mismatch raises ValueError."""
    _need(leaves, ("episode_id", "gold_index", "tool", "write_label"), "write-tool model")
    ep = _identity(df)
    lv = leaves[leaves["episode_id"].isin(set(ep["episode_id"]))]
    w = lv[["episode_id", "gold_index", "tool", "write_label"]].drop_duplicates()
    if w.duplicated(["episode_id", "gold_index"]).any():
        raise ValueError("leaves.csv gives one gold write two tools or labels")
    w = w.merge(ep, on="episode_id", how="inner", validate="many_to_one")
    w["correct"] = (w["write_label"] == "correct").astype(int)
    n = w.groupby("episode_id").size().reindex(ep["episode_id"]).fillna(0).to_numpy()
    n_gold = df[cols.n_gold].to_numpy(dtype=float)
    if bad := int((n != n_gold).sum()):
        raise ValueError(
            f"{bad} episodes: the gold writes in leaves.csv do not match {cols.n_gold}"
        )
    k = w.groupby("episode_id")["correct"].sum().reindex(ep["episode_id"]).fillna(0).to_numpy()
    want = np.round(df[cols.accuracy].to_numpy(dtype=float) * n_gold)
    if bad := int((k != want).sum()):
        raise ValueError(
            f"{bad} episodes: the correct gold writes in leaves.csv do not match "
            f"{cols.accuracy} x {cols.n_gold} (n_correct)"
        )
    return _sorted(w, ["gold_index"])


def leaf_rows(df: pd.DataFrame, leaves: pd.DataFrame) -> pd.DataFrame:
    """The H2 leaves (PREREG §3) of the episodes in `df`: high-information leaves whose L0-run
    provenance label is dialogue or record-only (derived and low-information leaves dropped),
    with wrong (primary scoring: a missing write's leaves are wrong), tokens since visible in
    the L0 run (per 1k; 0 when never visible) and never_visible (that value was empty)."""
    _need(
        leaves,
        (
            "episode_id",
            "gold_index",
            "leaf_index",
            "tool",
            "right_primary",
            "low_info",
            "provenance_l0",
            "tokens_since_visible_l0",
        ),
        "provenance model",
    )
    ep = _identity(df)
    lv = leaves[leaves["episode_id"].isin(set(ep["episode_id"]))]
    lv = lv[~fg._as_bool(lv["low_info"]) & lv["provenance_l0"].isin([DIALOGUE, RECORD_ONLY])]
    out = lv[
        [
            "episode_id",
            "gold_index",
            "leaf_index",
            "tool",
            "provenance_l0",
            "right_primary",
            "tokens_since_visible_l0",
        ]
    ].merge(ep, on="episode_id", how="inner", validate="many_to_one")
    out["provenance"] = out.pop("provenance_l0")
    out["wrong"] = (~fg._as_bool(out.pop("right_primary"))).astype(int)
    tok = pd.to_numeric(out.pop("tokens_since_visible_l0"), errors="coerce").to_numpy(dtype=float)
    out["never_visible"] = np.isnan(tok).astype(int)
    out["tokens_k"] = np.where(np.isnan(tok), 0.0, tok) / 1000
    return _sorted(out, ["gold_index", "leaf_index"])


def _groups(rows: pd.DataFrame) -> np.ndarray:
    return pd.factorize(rows["domain"].astype(str) + "\x1f" + rows["task"], sort=True)[0]


def _check_cells(rows: pd.DataFrame, y: str, by, unit: str, name: str):
    k, n = int(rows[y].sum()), len(rows)
    if k in (0, n):
        raise GEEDegenerateError(
            f"outcome {name!r} is constant ({k} of {n} events): nothing to model"
        )
    n_clusters = rows.groupby(list(CLUSTER)).ngroups
    if n_clusters < 2:
        raise GEEDegenerateError(
            f"outcome {name!r}: {n_clusters} task cluster; "
            "a cluster-robust covariance needs at least 2"
        )
    for cols in by:
        g = rows.groupby(list(cols), sort=True)[y].agg(["sum", "size"])
        for lv, (kk, nn) in g.iterrows():
            if kk in (0, nn):
                kind = "all events" if kk == nn else "no events"
                raise GEEDegenerateError(
                    f"outcome {name!r}: {'/'.join(cols)} {lv} has {kk} of {nn} {unit} with the "
                    f"event ({kind}): its odds ratio is infinite and the model is not identified"
                )


def _tool_block(rows: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Write-tool dummies, keyed '<domain>:<tool>' (tools nest domain, so no domain term); the
    first in sort order is the reference."""
    key = rows["domain"].astype(str) + ":" + rows["tool"].astype(str)
    levels = sorted(key.unique())
    return _dummies(key, levels[1:], "tool"), levels[0]


def _estimate86(y, X, groups, name, cov_struct, alpha, maxiter):
    """_estimate, falling back to the independence working correlation when the requested one
    does not converge or gives non-finite estimates (for these leaf- and write-level designs,
    statsmodels' undamped Fisher scoring under an exchangeable structure can diverge). The robust
    sandwich SEs are valid under any working correlation; only efficiency changes. Returns
    (table, params, cov, facts, note); raises GEEDegenerateError if no fit converges."""
    table, params, cov, facts = _estimate(y, X, groups, name, cov_struct, alpha, maxiter)
    ok = (
        facts["converged"]
        and np.isfinite(params.to_numpy()).all()
        and np.isfinite(cov.to_numpy()).all()
    )
    if ok:
        return table, params, cov, facts, ""
    if cov_struct == "independence":
        raise GEEDegenerateError(
            f"outcome {name!r}: the independence GEE did not converge "
            f"({' | '.join(facts['warnings']) or 'iteration limit'})"
        )
    why = " | ".join(facts["warnings"]) or "iteration limit"
    table, params, cov, facts = _estimate(y, X, groups, name, "independence", alpha, maxiter)
    if not (facts["converged"] and np.isfinite(params.to_numpy()).all()):
        raise GEEDegenerateError(
            f"outcome {name!r}: neither the {cov_struct} nor the independence GEE converged"
        )
    note = (
        f"{cov_struct} working correlation did not converge ({why}); fitted with "
        "independence (robust SEs valid under any working correlation)"
    )
    return table, params, cov, facts, note


def _section86_info(name, rows, facts, conds, reference, tool_ref, covariates, alpha, **extra):
    return {
        "outcome": name,
        "label": {
            WRITE_TOOL: "gold write correct (write tool)",
            LEAF_ERROR: "high-information leaf wrong",
        }[name],
        "formula": FORMULAS[name],
        **facts,
        "n_episodes": int(rows["episode_id"].nunique()),
        "reference": reference,
        "domain_reference": None,
        "tool_reference": tool_ref,
        "conditions": conds,
        "covariates": covariates,
        "alpha": alpha,
        **extra,
    }


def fit_write_tool(
    df: pd.DataFrame,
    leaves: pd.DataFrame,
    *,
    cols: Columns = Columns(),
    cov_struct: str = "exchangeable",
    reference: str = REFERENCE,
    alpha: float = 0.05,
    maxiter: int = 100,
) -> GEEFit:
    """PREREG §8.6 / FP2 §2.6 'gold write correct ~ policy × r + write tool' as a binomial-logit
    GEE (one row per effective gold write, clusters = task, robust SEs). Condition is policy × r
    saturated (L0 reference); the write tool replaces the domain term, which it nests."""
    rows = write_rows(df, leaves, cols)
    conds = _condition_order(rows["condition"])
    if reference not in conds:
        raise ValueError(f"reference condition {reference!r} is absent from the data")
    _check_cells(rows, "correct", (("condition",), ("domain", "tool")), "gold writes", WRITE_TOOL)
    tools, tool_ref = _tool_block(rows)
    X = pd.concat(
        [
            pd.DataFrame({"Intercept": np.ones(len(rows))}),
            _dummies(rows["condition"], [c for c in conds if c != reference], "condition"),
            tools,
        ],
        axis=1,
    )
    y = rows["correct"].to_numpy(dtype=float)
    table, params, cov, facts, note = _estimate86(
        y, X, _groups(rows), WRITE_TOOL, cov_struct, alpha, maxiter
    )
    info = _section86_info(
        WRITE_TOOL,
        rows,
        facts,
        conds,
        reference,
        tool_ref,
        ["write tool"],
        alpha,
        n_never_visible=None,
        cov_struct_requested=cov_struct,
        note=note,
    )
    return GEEFit(WRITE_TOOL, table, params, cov, info)


def fit_provenance(
    df: pd.DataFrame,
    leaves: pd.DataFrame,
    *,
    cols: Columns = Columns(),
    cov_struct: str = "exchangeable",
    reference: str = REFERENCE,
    alpha: float = 0.05,
    maxiter: int = 100,
) -> GEEFit:
    """PREREG §8.6 / FP2 §2.6 provenance model, 'argument-level error ~ policy × provenance × r
    + write tool + tokens since visible', as a binomial-logit GEE on the H2 leaves (leaf_rows;
    clusters = task, robust SEs). Condition × provenance is saturated (L0, record-only the
    references); tokens since visible enter linearly per 1k tokens, with a never-visible
    indicator only when some leaf has no L0 value. gee_contrasts gives e_rec, e_dia and the
    A9 interaction I on the log-odds scale. If the requested working correlation does not
    converge, the fit falls back to independence and info['note'] says so (_estimate86)."""
    del cols
    rows = leaf_rows(df, leaves)
    conds = _condition_order(rows["condition"])
    if reference not in conds:
        raise ValueError(f"reference condition {reference!r} is absent from the data")
    if set(rows["provenance"]) != {DIALOGUE, RECORD_ONLY}:
        raise GEEDegenerateError(
            f"outcome {LEAF_ERROR!r}: needs leaves of both provenance "
            f"strata, has {sorted(set(rows['provenance']))}"
        )
    _check_cells(
        rows, "wrong", (("condition", "provenance"), ("domain", "tool")), "leaves", LEAF_ERROR
    )
    others = [c for c in conds if c != reference]
    cond = _dummies(rows["condition"], others, "condition")
    dia = (rows["provenance"] == DIALOGUE).astype(float).to_numpy()
    inter = pd.DataFrame({f"{c}:{DIALOGUE_TERM}": cond[c].to_numpy() * dia for c in cond})
    tools, tool_ref = _tool_block(rows)
    blocks = [
        pd.DataFrame({"Intercept": np.ones(len(rows))}),
        cond,
        pd.DataFrame({DIALOGUE_TERM: dia}),
        inter,
        tools,
        pd.DataFrame({TOKENS_TERM: rows["tokens_k"].to_numpy(dtype=float)}),
    ]
    covariates = ["write tool", "tokens since visible (L0, 1k)"]
    n_never = int(rows["never_visible"].sum())
    if n_never:
        blocks.append(
            pd.DataFrame({NEVER_VISIBLE_TERM: rows["never_visible"].astype(float).to_numpy()})
        )
        covariates.append("never visible (L0)")
    X = pd.concat(blocks, axis=1)
    y = rows["wrong"].to_numpy(dtype=float)
    table, params, cov, facts, note = _estimate86(
        y, X, _groups(rows), LEAF_ERROR, cov_struct, alpha, maxiter
    )
    info = _section86_info(
        LEAF_ERROR,
        rows,
        facts,
        conds,
        reference,
        tool_ref,
        covariates,
        alpha,
        n_never_visible=n_never,
        cov_struct_requested=cov_struct,
        note=note,
    )
    return GEEFit(LEAF_ERROR, table, params, cov, info)


# --- contrasts ---------------------------------------------------------------------------------

CONTRAST_COLUMNS = [
    "outcome",
    "family",
    "id",
    "contrast",
    "r",
    "test",
    "log_or",
    "se",
    "odds_ratio",
    "ci_lo",
    "ci_hi",
    "stat",
    "df",
    "p",
    "note",
]
_IN_SAMPLE = (
    "best chosen in-sample by the pooled point estimate (no re-selection as in the "
    "bootstrap), so p is optimistic"
)


def _rs(fit: GEEFit) -> list[float]:
    return sorted({float(c.split("@")[1]) for c in fit.info["conditions"] if "@" in c})


def _vec(fit: GEEFit, weights: dict) -> np.ndarray | None:
    """Coefficient vector of Σ w·(log-odds of condition vs L0); None if a cell is absent."""
    L = pd.Series(0.0, index=fit.params.index)
    for (p, r), w in weights.items():
        lab = cond_label(p, r)
        if lab == fit.info["reference"]:
            continue
        term = f"condition[{lab}]"
        if term not in L.index:
            return None
        L[term] += w
    return L.to_numpy()


def _pooled(policy: str, rs) -> dict:
    return {(policy, r): 1 / len(rs) for r in rs}


def _minus(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, w in b.items():
        out[k] = out.get(k, 0.0) - w
    return out


def _or_row(fit, L, alpha):
    b, V = fit.params.to_numpy(), fit.cov.to_numpy()
    est, se = float(L @ b), float(np.sqrt(L @ V @ L))
    z = est / se
    q = sps.norm.ppf(1 - alpha / 2)
    return {
        "test": "Wald z, robust",
        "log_or": est,
        "se": se,
        "odds_ratio": float(np.exp(est)),
        "ci_lo": float(np.exp(est - q * se)),
        "ci_hi": float(np.exp(est + q * se)),
        "stat": z,
        "df": 1,
        "p": float(2 * sps.norm.sf(abs(z))),
    }


def _wald_row(fit, Ls):
    """Robust Wald χ² of L·β = 0 for the rows of Ls."""
    L = np.vstack(Ls)
    b, V = fit.params.to_numpy(), fit.cov.to_numpy()
    d = L @ b
    stat = float(d @ np.linalg.solve(L @ V @ L.T, d))
    df = int(np.linalg.matrix_rank(L))
    return {
        "test": f"Wald chi2 ({df} df), robust",
        "stat": stat,
        "df": df,
        "p": float(sps.chi2.sf(stat, df)),
    }


_A9_NOTE = (
    "log-odds of leaf error, conditional on write tool and tokens since visible; "
    "the bootstrap A9 is a difference of stratum error rates (ratios of sums)"
)


def _vec_terms(fit: GEEFit, weights: dict) -> np.ndarray | None:
    """Coefficient vector of Σ w·β[term]; None if a term is absent."""
    if any(t not in fit.params.index for t in weights):
        return None
    L = pd.Series(0.0, index=fit.params.index)
    for t, w in weights.items():
        L[t] += w
    return L.to_numpy()


def _a9_weights(fit: GEEFit, rs) -> list:
    """(id, label, {term: weight}) of e_rec, e_dia and I (PREREG §7.3) on the log-odds scale of
    the provenance model, r-pooled as the equal-weight mean over r (§4.4):
    e_rec = mean_r[β(L2@r) − β(L3@r)] (record-only, the reference stratum),
    e_dia = mean_r[(β + δ)(L3@r) − (β + δ)(L2@r)] (δ: the condition × dialogue term),
    I = (e_rec + e_dia) / 2 = −½ mean_r[δ(L2@r) − δ(L3@r)]."""
    if not rs:
        return [
            ("e_rec", "L2 vs L3, record-only", None),
            ("e_dia", "L3 vs L2, dialogue", None),
            ("A9", "I = (e_rec + e_dia)/2", None),
        ]
    n = len(rs)

    def c(p, r):
        return f"condition[{cond_label(p, r)}]"

    def d(p, r):
        return f"{c(p, r)}:{DIALOGUE_TERM}"

    e_rec, e_dia = {}, {}
    for r in rs:
        for t, w in ((c("L2", r), 1), (c("L3", r), -1)):
            e_rec[t] = e_rec.get(t, 0.0) + w / n
        for t, w in ((c("L3", r), 1), (d("L3", r), 1), (c("L2", r), -1), (d("L2", r), -1)):
            e_dia[t] = e_dia.get(t, 0.0) + w / n
    i = {t: 0.0 for t in set(e_rec) | set(e_dia)}
    for part in (e_rec, e_dia):
        for t, w in part.items():
            i[t] += w / 2
    return [
        ("e_rec", "L2 vs L3, record-only", e_rec),
        ("e_dia", "L3 vs L2, dialogue", e_dia),
        ("A9", "I = (e_rec + e_dia)/2", {t: w for t, w in sorted(i.items()) if w != 0}),
    ]


def gee_contrasts(fit: GEEFit, alpha: float = 0.05) -> pd.DataFrame:
    """The T1 contrasts (PREREG §5) with a GEE analogue, on the log-odds scale of `fit`.

    accuracy: A1–A3 OR(L3 vs L2) at the low / middle / high r; A4–A6 robust Wald χ² of "L1–L4
    equal at r" (the null of the bootstrap range test); A8 L4 vs the best single policy, r-pooled
    (also for the write-tool model, accuracy_tool). missing: B1 L1 vs L2, B2 L3 vs L2. confused:
    B3 L3 vs L1, B4 L3 vs L2, B5 L3 vs L4. leaf_error (the provenance model): e_rec, e_dia and
    the A9 interaction I (_a9_weights). r-pooled = equal-weight mean of the per-r log-odds
    (PREREG §4.4). A7 and E1–E2 have no analogue here. p-values are unadjusted (robustness only; no verdicts). A contrast whose cells
    are absent is "not run".
    """
    rs = _rs(fit)
    rows = []

    def add(family, cid, label, r, row=None, note=""):
        base = dict.fromkeys(CONTRAST_COLUMNS, np.nan)
        base.update(
            outcome=fit.outcome, family=family, id=cid, contrast=label, r=r, test="", note=note
        )
        if row is None:
            base["note"] = "not run"
        else:
            base.update(row)
        rows.append(base)

    if fit.outcome in ("accuracy", WRITE_TOOL) and rs:
        lo, mid, hi = rs[0], rs[len(rs) // 2], rs[-1]
        for cid, r in (("A1", lo), ("A2", mid), ("A3", hi)):
            L = _vec(fit, {("L3", r): 1.0, ("L2", r): -1.0})
            add("A", cid, "L3 vs L2", f"{r:g}", None if L is None else _or_row(fit, L, alpha))
        for cid, r in (("A4", lo), ("A5", mid), ("A6", hi)):
            Ls = [_vec(fit, {(p, r): 1.0, (COMPACTING[0], r): -1.0}) for p in COMPACTING[1:]]
            add(
                "A",
                cid,
                "L1-L4 equal",
                f"{r:g}",
                None if any(x is None for x in Ls) else _wald_row(fit, Ls),
            )
        pooled = {p: _vec(fit, _pooled(p, rs)) for p in COMPACTING}
        if any(v is None for v in pooled.values()):
            add("A", "A8", "L4 vs best single", "pooled")
        else:
            b = fit.params.to_numpy()
            best = max(SINGLE, key=lambda p: float(pooled[p] @ b))
            add(
                "A",
                "A8",
                f"L4 vs best single ({best})",
                "pooled",
                _or_row(fit, pooled[HYBRID] - pooled[best], alpha),
                note=_IN_SAMPLE,
            )
    if fit.outcome == LEAF_ERROR:
        for cid, label, w in _a9_weights(fit, rs):
            L = None if w is None else _vec_terms(fit, w)
            add(
                "H2" if cid != "A9" else "A",
                cid,
                label,
                "pooled",
                None if L is None else _or_row(fit, L, alpha),
                note=_A9_NOTE,
            )
    specs = {
        "missing": (("B1", "L1", "L2"), ("B2", "L3", "L2")),
        "confused": (("B3", "L3", "L1"), ("B4", "L3", "L2"), ("B5", "L3", "L4")),
    }
    for cid, a, b in specs.get(fit.outcome, ()):
        L = _vec(fit, _minus(_pooled(a, rs), _pooled(b, rs))) if rs else None
        add("RQ3", cid, f"{a} vs {b}", "pooled", None if L is None else _or_row(fit, L, alpha))
    return pd.DataFrame(rows, columns=CONTRAST_COLUMNS)


# --- tables ------------------------------------------------------------------------------------

MODEL_COLUMNS = [
    "outcome",
    "label",
    "family",
    "link",
    "cov_struct",
    "cov_type",
    "clusters",
    "n_clusters",
    "cluster_size_min",
    "cluster_size_max",
    "n_obs",
    "n_episodes",
    "n_events",
    "dep_param",
    "converged",
    "reference",
    "domain_reference",
    "covariates",
    "statsmodels",
    "warnings",
    "note",
]
SPEC = (
    "Binomial-logit GEE, clusters = task, exchangeable working correlation, robust "
    "(sandwich) SEs and 95% Wald CIs; fixed effects condition (L0 reference) and domain "
    "(airline reference). Robustness check only; p unadjusted; no verdicts (PREREG §8.6)."
)


def _g(x, nd=3) -> str:
    return "" if pd.isna(x) else f"{x:.{nd}g}"


_p = fg._p


def _int(x) -> str:
    return "" if pd.isna(x) else str(int(x))


def _ci(lo, hi) -> str:
    return "" if pd.isna(lo) else f"[{_g(lo)}, {_g(hi)}]"


def model_rows(fits: dict, skipped: dict | None = None) -> pd.DataFrame:
    """One row of model facts per fitted outcome, and a 'not fitted' row per skipped one."""
    rows = []
    for f in fits.values():
        info = dict(
            f.info,
            covariates=",".join(f.info["covariates"]),
            warnings=" | ".join(f.info["warnings"]),
            note="",
        )
        rows.append({c: info.get(c) for c in MODEL_COLUMNS})
    for name, why in (skipped or {}).items():
        rows.append({"outcome": name, "note": f"not fitted: {why}"})
    return pd.DataFrame(rows, columns=MODEL_COLUMNS)


def gee_tables(fits: dict, out_dir, skipped: dict | None = None) -> dict[str, pd.DataFrame]:
    """Write T10_gee (coefficients), T10_gee_models (model facts) and T11_gee_contrasts, each as
    .csv (raw numbers) + .tex + .md (formatted), with figures.write_table."""
    from analysis.study.figures import write_table

    fits = dict(fits)
    coef = (
        pd.concat([f.table for f in fits.values()], ignore_index=True)
        if fits
        else pd.DataFrame(columns=TABLE_COLUMNS)
    )
    shown = pd.DataFrame(
        {
            "Outcome": coef["outcome"],
            "Term": coef["term"],
            "Odds ratio": coef["odds_ratio"].map(_g),
            "95% CI": [_ci(a, b) for a, b in zip(coef["ci_lo"], coef["ci_hi"])],
            "p": coef["p"].map(_p),
            "SE (robust)": coef["se"].map(_g),
            "SE (naive GLM)": coef["se_naive"].map(_g),
        }
    )
    write_table(
        coef,
        out_dir,
        "T10_gee",
        display=shown,
        caption=SPEC + " Odds ratios vs the reference; naive GLM SEs treat rows as independent.",
    )

    models = model_rows(fits, skipped)
    write_table(
        models,
        out_dir,
        "T10_gee_models",
        display=pd.DataFrame(
            {
                "Outcome": models["outcome"],
                "Clusters": models["n_clusters"].map(_int),
                "Rows": models["n_obs"].map(_int),
                "Episodes": models["n_episodes"].map(_int),
                "Working corr.": models["cov_struct"].fillna(""),
                "Corr. parameter": models["dep_param"].map(_g),
                "Converged": models["converged"].fillna(""),
                "Note": models["note"],
            }
        ),
        caption="GEE models (T10): " + SPEC,
    )

    con = (
        pd.concat([gee_contrasts(f) for f in fits.values()], ignore_index=True)
        if fits
        else pd.DataFrame(columns=CONTRAST_COLUMNS)
    )
    write_table(
        con,
        out_dir,
        "T11_gee_contrasts",
        display=pd.DataFrame(
            {
                "ID": con["id"],
                "Outcome": con["outcome"],
                "Contrast": con["contrast"],
                "r": con["r"],
                "Odds ratio": con["odds_ratio"].map(_g),
                "95% CI": [
                    _ci(a, b) if pd.notna(a) else n
                    for a, b, n in zip(con["ci_lo"], con["ci_hi"], con["note"])
                ],
                "Statistic": [
                    f"{_g(s)} ({t})" if pd.notna(s) else ""
                    for s, t in zip(con["stat"], con["test"])
                ],
                "p": con["p"].map(_p),
            }
        ),
        caption="GEE analogues of the planned contrasts (T1 IDs). " + SPEC + " A8 picks the "
        "best single policy in-sample, so its p is optimistic.",
    )
    return {"T10_gee": coef, "T10_gee_models": models, "T11_gee_contrasts": con}


MODEL86_COLUMNS = [
    "outcome",
    "label",
    "formula",
    "family",
    "link",
    "cov_struct_requested",
    "cov_struct",
    "cov_type",
    "clusters",
    "n_clusters",
    "cluster_size_min",
    "cluster_size_max",
    "n_obs",
    "n_episodes",
    "n_events",
    "dep_param",
    "converged",
    "reference",
    "tool_reference",
    "covariates",
    "n_never_visible",
    "statsmodels",
    "warnings",
    "note",
]
SPEC86 = (
    "PREREG §8.6 robustness models (FP2 §2.6 with GEE in place of random task intercepts; "
    "D34, D64): binomial-logit GEE, clusters = task, exchangeable working correlation "
    "(independence where exchangeable does not converge; see T10c_gee_models), robust "
    "(sandwich) SEs and 95% Wald CIs. accuracy_tool: one row per effective gold "
    "write, condition (L0 reference) + write tool (nests domain). leaf_error: one row per "
    "high-information leaf in the H2 strata (L0-run label; derived and low-information "
    "leaves dropped; a missing write's leaves are wrong), condition x provenance "
    "(record-only reference) + write tool + tokens since visible in the L0 run (per 1k). "
    "Robustness check only; p unadjusted; no verdicts (PREREG §8.6)."
)


def section86_tables(fits: dict, out_dir, skipped: dict | None = None) -> dict[str, pd.DataFrame]:
    """Write T10c_gee (coefficients), T10c_gee_models (model facts, formula) and
    T11c_gee_contrasts (A1–A6, A8 of the write-tool model; e_rec, e_dia, A9 of the provenance
    model) for the PREREG §8.6 models, beside (not inside) T10/T11."""
    from analysis.study.figures import write_table

    fits = {k: fits[k] for k in SECTION86 if k in fits}
    coef = (
        pd.concat([f.table for f in fits.values()], ignore_index=True)
        if fits
        else pd.DataFrame(columns=TABLE_COLUMNS)
    )
    write_table(
        coef,
        out_dir,
        "T10c_gee",
        display=pd.DataFrame(
            {
                "Model": coef["outcome"],
                "Term": coef["term"],
                "Odds ratio": coef["odds_ratio"].map(_g),
                "95% CI": [_ci(a, b) for a, b in zip(coef["ci_lo"], coef["ci_hi"])],
                "p": coef["p"].map(_p),
                "SE (robust)": coef["se"].map(_g),
                "SE (naive GLM)": coef["se_naive"].map(_g),
            }
        ),
        caption=SPEC86 + " Odds ratios vs the reference levels.",
    )

    rows = []
    for f in fits.values():
        info = dict(
            f.info,
            covariates=", ".join(f.info["covariates"]),
            warnings=" | ".join(f.info["warnings"]),
        )
        rows.append({c: info.get(c) for c in MODEL86_COLUMNS})
    for name in SECTION86:
        if name in (skipped or {}):
            rows.append(
                {"outcome": name, "formula": FORMULAS[name], "note": f"not fitted: {skipped[name]}"}
            )
    models = pd.DataFrame(rows, columns=MODEL86_COLUMNS)
    write_table(
        models,
        out_dir,
        "T10c_gee_models",
        display=pd.DataFrame(
            {
                "Model": models["outcome"],
                "Formula": models["formula"].fillna(""),
                "Clusters": models["n_clusters"].map(_int),
                "Rows": models["n_obs"].map(_int),
                "Episodes": models["n_episodes"].map(_int),
                "Working corr.": models["cov_struct"].astype(object).fillna(""),
                "Corr. parameter": models["dep_param"].map(_g),
                "Converged": models["converged"].astype(object).fillna(""),
                "Note": models["note"],
            }
        ),
        caption="GEE models (T10c): " + SPEC86,
    )

    con = (
        pd.concat([gee_contrasts(f) for f in fits.values()], ignore_index=True)
        if fits
        else pd.DataFrame(columns=CONTRAST_COLUMNS)
    )
    write_table(
        con,
        out_dir,
        "T11c_gee_contrasts",
        display=pd.DataFrame(
            {
                "ID": con["id"],
                "Model": con["outcome"],
                "Contrast": con["contrast"],
                "r": con["r"],
                "Odds ratio": con["odds_ratio"].map(_g),
                "95% CI": [
                    _ci(a, b) if pd.notna(a) else n
                    for a, b, n in zip(con["ci_lo"], con["ci_hi"], con["note"])
                ],
                "Statistic": [
                    f"{_g(s)} ({t})" if pd.notna(s) else ""
                    for s, t in zip(con["stat"], con["test"])
                ],
                "p": con["p"].map(_p),
            }
        ),
        caption="GEE analogues of the planned contrasts for the PREREG §8.6 models (T1 IDs; "
        "e_rec, e_dia and A9 = I as in PREREG §7.3, on the log-odds of leaf error, "
        "conditional on write tool and tokens since visible). " + SPEC86 + " A8 picks "
        "the best single policy in-sample, so its p is optimistic.",
    )
    return {"T10c_gee": coef, "T10c_gee_models": models, "T11c_gee_contrasts": con}


def run(
    df: pd.DataFrame,
    out_dir,
    outcomes=OUTCOME_NAMES,
    cols: Columns = Columns(),
    leaves: pd.DataFrame | None = None,
    **kw,
) -> dict[str, GEEFit]:
    """Fit every outcome whose columns the table has, write the tables, return the fits.

    An outcome whose columns are absent or whose data cannot identify the model is skipped with a
    printed reason (and a 'not fitted' row in T10_gee_models); the CLI never fails on GEE.
    Given `leaves` (leaves.csv of the same episodes), the PREREG §8.6 write-tool and provenance
    models are fitted too (T10c_gee, T10c_gee_models, T11c_gee_contrasts); T10/T11 do not
    change. Without leaves, T10c_gee_models records them as not fitted.
    """
    import numpy.linalg as la

    fits, skipped = {}, {}
    for name in outcomes:
        absent = [c for c in outcome_columns(name, cols) if c not in df.columns]
        if absent:
            skipped[name] = f"episode table lacks {', '.join(absent)}"
        else:
            try:
                fits[name] = fit_gee(df, name, cols=cols, **kw)
            except (GEEDegenerateError, la.LinAlgError) as e:
                skipped[name] = str(e)
        if name in skipped:
            print(f"skip GEE {name}: {skipped[name]}")
    gee_tables(fits, out_dir, skipped)

    fits86, skipped86 = {}, {}
    for name, fit in ((WRITE_TOOL, fit_write_tool), (LEAF_ERROR, fit_provenance)):
        if leaves is None:
            skipped86[name] = "no leaves.csv for these episodes"
        else:
            try:
                fits86[name] = fit(df, leaves, cols=cols, **kw)
            except (GEEDegenerateError, la.LinAlgError, KeyError) as e:
                skipped86[name] = str(e)
        if name in skipped86:
            print(f"skip GEE {name}: {skipped86[name]}")
    section86_tables(fits86, out_dir, skipped86)
    return {**fits, **fits86}
