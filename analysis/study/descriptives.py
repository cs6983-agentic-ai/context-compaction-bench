"""T20: the PREREG §5.4 descriptives per condition and per domain (fp4-35k.6; no verdicts).

PREREG §5.4 lists, outside every Holm family and with unadjusted CIs: TPS of every condition,
extra writes, auth compliance, re-lookups, re-asks, rounds, summary length, stub inserts (D10)
and overshoot counts. This module reports each from the episodes.csv columns
(docs/evaluation-csv.md), beside accuracy, success and the missing / wrong-argument shares, for
L0, every (policy, r), every policy r-pooled, and L1–L4 pooled ("L1-L4"), in all tasks and in each
domain. Every number is a stats.py estimate on the shared W (paired, task-clustered, stratified;
a domain uses W.subset, its own bootstrap), on the seeds in which every condition is complete
(figures.figure_frame): a mean per episode (den None) or a ratio of sums (den a column).

    metric                 numerator / denominator                       unit
    accuracy               accuracy (per-episode mean)                   %
    success                success                                       %
    tps                    agent_tokens / success                        tokens
    missing_share          n_missing / n_gold_writes                     %
    wrong_share            n_wrong_argument / n_gold_writes              %
    wrong_given_matched    n_wrong_argument / n_matched                  % (fp4-35k.37)
    extra_writes           n_extra_writes per episode                    count
    extra_write_rate       extra_write (episodes with >= 1 extra write)  %
    auth_compliance        auth_compliant = True / auth_compliant known  % (episodes with a write)
    relookups              n_relookups per episode                       count
    relookups_prev_hidden  n_relookups_prev_hidden per episode           count
    reasks                 n_reasks per episode                          count
    rounds                 rounds per episode (rounds that compacted)    count
    noop_rounds            noop_rounds per episode                       count
    stub_calls             stub_calls per episode (D10 stub inserts)     count
    summary_tokens         summarizer_completion_tokens / summarizer_calls   tokens (proxy)

A mean per episode is episode-weighted (each episode weight 1); a ratio of sums over gold writes is
write-weighted (an episode counts once per write). wrong_given_matched divides by the matched
writes, n_matched = n_gold_writes − n_missing (derived): a missing write cannot be wrong, so the
wrong-argument share of gold writes can fall just because more writes went missing (review R4-11).

Not computable from the CSVs (NOT_COMPUTABLE): overshoot counts. Summary length is a proxy: the
trace's `summary_tokens` is not exported, so completion tokens per summarizer request stand in
(failed requests count in the denominator). A metric whose columns are absent is skipped and named.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from analysis.study import figures as fg
from analysis.study import stats

C = stats.Cond
POOLED = "pooled"
COMPACTED = "L1-L4"

# key: (numerator, denominator or None = mean per episode, display label, unit)
METRICS = {
    "accuracy": ("accuracy", None, "Accuracy (%)", "pct"),
    "success": ("success", None, "Success (%)", "pct"),
    "tps": ("agent_tokens", "success", "Tokens per success", "kilo"),
    "missing_share": ("n_missing", "n_gold_writes", "Missing (% of gold writes)", "pct"),
    "wrong_share": (
        "n_wrong_argument",
        "n_gold_writes",
        "Wrong argument (% of gold writes)",
        "pct",
    ),
    "wrong_given_matched": (
        "n_wrong_argument",
        "n_matched",
        "Wrong argument (% of matched writes)",
        "pct",
    ),
    "extra_writes": ("n_extra_writes", None, "Extra writes per episode", "num"),
    "extra_write_rate": ("extra_write", None, "Episodes with an extra write (%)", "pct"),
    "auth_compliance": (
        "auth_ok",
        "auth_known",
        "Auth compliant (% of episodes with a write)",
        "pct",
    ),
    "relookups": ("n_relookups", None, "Re-lookups per episode", "num"),
    "relookups_prev_hidden": (
        "n_relookups_prev_hidden",
        None,
        "Re-lookups of a hidden result per episode",
        "num",
    ),
    "reasks": ("n_reasks", None, "Re-asks per episode", "num"),
    "rounds": ("rounds", None, "Compaction rounds per episode", "num"),
    "noop_rounds": ("noop_rounds", None, "No-op rounds per episode", "num"),
    "stub_calls": ("stub_calls", None, "Calls with the user-query stub per episode", "num"),
    "summary_tokens": (
        "summarizer_completion_tokens",
        "summarizer_calls",
        "Summary tokens per summarizer request (proxy)",
        "num",
    ),
}
# the source columns of the derived auth_ok / auth_known / n_matched
_SOURCE = {
    "auth_ok": ("auth_compliant",),
    "auth_known": ("auth_compliant",),
    "n_matched": ("n_gold_writes", "n_missing"),
}
NOT_COMPUTABLE = {
    "overshoot": "rounds that ended above r·B: the compaction event's `overshoot` flag is in the "
    "traces only; harness/evaluation does not export it to episodes.csv and the "
    "analysis reads only the CSVs (spec §5); see fp4-35k.7",
}
PROXY = {
    "summary_tokens": "summary length: summarizer completion tokens per request (the "
    "trace's summary_tokens is not exported)"
}
T20_COLUMNS = [
    "scope",
    "policy",
    "r",
    "metric",
    "unit",
    "point",
    "ci_lo",
    "ci_hi",
    "n_episodes",
    "seeds",
]


def _truthy(s: pd.Series) -> pd.Series:
    """auth_compliant as read from the CSV: True / False / "True" / "False" / 1 / 0 / empty."""
    m = s.map(
        lambda v: None
        if v is None or (isinstance(v, float) and np.isnan(v))
        else str(v).strip().lower() in ("true", "1", "1.0")
    )
    return m


def derive(df: pd.DataFrame) -> pd.DataFrame:
    """Add auth_ok / auth_known (0/1) from auth_compliant and n_matched = n_gold_writes −
    n_missing (the writes the agent made), when their columns are present."""
    if {"n_gold_writes", "n_missing"} <= set(df.columns):
        df = df.assign(n_matched=df["n_gold_writes"] - df["n_missing"])
    if "auth_compliant" not in df.columns:
        return df
    t = _truthy(df["auth_compliant"])
    return df.assign(auth_known=t.notna().astype(int), auth_ok=t.fillna(False).astype(int))


def available(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """(metrics whose columns are present, metrics skipped)."""
    ok, skipped = [], []
    for k, (num, den, *_) in METRICS.items():
        cols = [s for c in (num, den) if c is not None for s in _SOURCE.get(c, (c,))]
        (ok if all(c in df.columns for c in cols) else skipped).append(k)
    return ok, skipped


def pooled(df, num: str, den: str | None, conds, W: stats.BootWeights) -> stats.Boot:
    """A mean (den None) or a ratio of sums over the episodes of several paired conditions
    (e.g. L1–L4 at r, or r-pooled). Each condition covers the same (domain, task, seed) units
    (stats.check_paired), so summing per-condition means gives the sums: the arithmetic of Π2 in
    hypotheses.evaluate, term by term."""
    n = stats.boot_means(df, num, conds, W)
    tot_n = n[0]
    for x in n[1:]:
        tot_n = tot_n + x
    if den is None:
        return tot_n * (1.0 / len(conds))
    d = stats.boot_means(df, den, conds, W)
    tot_d = d[0]
    for x in d[1:]:
        tot_d = tot_d + x
    return tot_n / tot_d


def _conds(rs):
    """(policy label, r label, [conditions]) in table order."""
    out = [("L0", "", [C("L0")])]
    if not rs:
        return out
    for p in fg.POLICIES:
        out += [(p, f"{r:g}", [C(p, r)]) for r in rs]
        out.append((p, POOLED, [C(p, rs)]))
    out.append((COMPACTED, POOLED, [C(p, rs) for p in fg.POLICIES]))
    return out


def _estimate(d, metric, conds, W) -> stats.Boot:
    num, den, *_ = METRICS[metric]
    if len(conds) > 1:
        return pooled(d, num, den, conds, W)
    if den is None:
        return stats.boot_mean(d, num, conds[0], W)
    return stats.boot_ratio(d, num, den, conds[0], W)


def descriptive_table(
    df: pd.DataFrame, W: stats.BootWeights, alpha: float = stats.DEFAULT_ALPHA
) -> tuple[pd.DataFrame, list[str]]:
    """(T20 long table, metrics skipped for absent columns)."""
    frame = derive(fg.figure_frame(df, W.excluded, W.expected))
    metrics, skipped = available(frame)
    seeds = ",".join(str(s) for s in sorted(frame["seed"].unique()))
    rs = fg.r_values(frame)
    rows = []
    for scope in fg._scopes(frame):
        d, Ws = fg._scope(frame, W, scope)
        for pol, rlab, conds in _conds(rs):
            try:
                stats.check_paired(d, conds)
            except stats.PairingError:
                continue
            n_eps = sum(len(stats._cond_rows(d, c)[0]) for c in conds)
            for m in metrics:
                b = _estimate(d, m, conds, Ws)
                lo, hi = b.ci(alpha)
                rows.append(
                    {
                        "scope": scope,
                        "policy": pol,
                        "r": rlab,
                        "metric": m,
                        "unit": METRICS[m][3],
                        "point": b.point,
                        "ci_lo": lo,
                        "ci_hi": hi,
                        "n_episodes": n_eps,
                        "seeds": seeds,
                    }
                )
    return pd.DataFrame(rows, columns=T20_COLUMNS), skipped


def _fmt(unit, x) -> str:
    if pd.isna(x):
        return ""
    if np.isinf(x):
        return "inf" if x > 0 else "-inf"
    if unit == "pct":
        s = f"{x * 100:.1f}"
    elif unit == "kilo":
        s = f"{x / 1e3:.1f}k"
    else:
        s = f"{x:.2f}"
    return s[1:] if s.startswith("-") and not s.strip("-0.k") else s  # no "-0.0"


def _cell(unit, pt, lo, hi) -> str:
    if pd.isna(pt):
        return ""
    return f"{_fmt(unit, pt)} [{_fmt(unit, lo)}, {_fmt(unit, hi)}]"


def table_descriptives(df, W, out_dir, label: str = "") -> tuple[pd.DataFrame, list[str]]:
    """T20: write T20_descriptives.{csv,tex,md}: the long table as CSV, one row per (scope,
    condition) with "point [95% CI]" per metric in the tex/md view."""
    t, skipped = descriptive_table(df, W)
    keys = ["scope", "policy", "r"]
    order = t[keys].drop_duplicates()
    shown = order.rename(columns={"scope": "Scope", "policy": "Policy", "r": "r"}).reset_index(
        drop=True
    )
    idx = t.set_index(keys + ["metric"])
    for m in [k for k in METRICS if k in set(t["metric"])]:
        shown[METRICS[m][2]] = [
            _cell(METRICS[m][3], *idx.loc[tuple(k) + (m,), ["point", "ci_lo", "ci_hi"]])
            for k in order.itertuples(index=False)
        ]
    notes = [f"{k}: not computable ({v})" for k, v in NOT_COMPUTABLE.items()]
    notes += [f"{k} is a proxy ({v})" for k, v in PROXY.items() if k in set(t["metric"])]
    notes += [f"skipped (columns absent): {', '.join(skipped)}"] if skipped else []
    caption = (
        f"{label + '. ' if label else ''}Descriptive (PREREG §5.4; no Holm family, no "
        f"verdict): per condition and domain, point [unadjusted 95% CI], paired "
        f"task-clustered bootstrap. L1-L4 pools every compacting condition. "
        f"Shares in %, counts per episode, tokens per success in thousands. "
        f"Weighting: a mean per episode (accuracy, success, counts) is "
        f"{fg.EPISODE_W}; a share of gold writes is {fg.WRITE_W} (sums over writes). "
        f"Wrong argument (% of matched writes) = wrong-argument ÷ (gold − missing) "
        f"writes: a missing write cannot be wrong, so the share of gold writes also "
        f"falls when more go missing. " + " ".join(n + "." for n in notes)
    )
    fg.write_table(t, out_dir, "T20_descriptives", caption=caption, display=shown)
    return t, skipped
