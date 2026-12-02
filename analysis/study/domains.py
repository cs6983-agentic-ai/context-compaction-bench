"""Airline and retail reported separately, and every r-pooled contrast at each r (fp4-35k.6).

PREREG §4.4 (each r-pooled contrast also at each r), §4.5 and §8 item 3 (every contrast per
domain), and amendment A4 change 3 ("a table of T1 and Π2 per domain and per r"). Pooled effects
average two regimes (airline and retail differ several-fold in the accuracy drop), so these are
the main display of the drop. Everything here is descriptive: unadjusted p, no Holm family, no
verdict, and hypotheses.json is untouched.

T19_domain_r   one row per (scope, id, r); scope = all | airline | retail (a domain uses
               W.subset, which is exactly its own stratum of the shared W).
  - T1's rows (figures.contrast_table, the same code path as T1) per scope; then, per r, T1's
    r-pooled rows (A8, A9, E2, B1–B5) recomputed on L0 + that r (contrast_table on the filtered
    table: its "pooled" over one r is that r), labelled with the r. T1's own per-r rows (A1–A7,
    E1) appear once, under their T1 r.
  - family "cost": rho = TPS(L2)/TPS(L3) at each r (hypotheses.json has r = 0.5), rho4 =
    TPS(L4)/TPS(best single, re-selected per replicate) and kappa = TPS(L4)/TPS(L2), r-pooled and
    at each r. Family "precondition": pi1 = Acc(L0) − Acc(L1 at r = 0.3), pi2 = under-pressure
    share over L1–L4 (Σ n_pressure ÷ Σ n_gold_writes), r-pooled and at each r. The arithmetic is
    hypotheses.evaluate's (same calls, same order): the r-pooled values of a scope equal
    evaluate() on that scope's rows.
  - family "vs L0" (exploratory, PREREG §12): D1 = Acc(L0) − mean accuracy over L1–L4 (the
    accuracy drop), D2 / D3 = share missing / wrong-argument over pooled L1–L4 episodes − L0's,
    D4–D7 = TPS(Lk) − TPS(L0), D8 = wrong-argument given matched (Σ wrong-argument ÷ Σ
    non-missing gold writes) over pooled L1–L4 − L0's (fp4-35k.37); r-pooled and at each r.
  Each row uses the seeds in which all of its conditions are complete (PREREG U15).
F8_accuracy_drop_by_domain   change in accuracy vs L0 per policy (r-pooled) and for the mean of
               L1–L4 (= −D1), one panel per scope sharing the x axis; dot = estimate, thick bar =
               middle 50%, thin = 95% (paired bootstrap); open markers: each seed's mean change.
drops          D1 per scope on all analysed seeds and on each seed alone (the per-seed macros).
T20            descriptives.py (PREREG §5.4).
macros()       the numbers.tex macros the paper quotes (paper/fp4/main.tex); names do
               not depend on the data, values are \\NA when not available. No TPS macros: the
               cost table (T22) emits \\TPS* and \\TPSDiff*; TPS is in T19 (D4-D7) and T20.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from analysis.study import descriptives as ds  # noqa: E402
from analysis.study import figures as fg  # noqa: E402
from analysis.study import hypotheses as hy  # noqa: E402
from analysis.study import numbers as nb  # noqa: E402
from analysis.study import stats  # noqa: E402

C = stats.Cond
R = hy.DEFAULT_RULES
POOLED = "pooled"
T19_COLUMNS = [
    "scope",
    "family",
    "id",
    "contrast",
    "metric",
    "r",
    "unit",
    "test",
    "point",
    "ci_lo",
    "ci_hi",
    "p",
    "p_tost",
    "seeds",
    "note",
]
SEED_MACROS = (1, 2, 3)  # planned seeds (present.PLANNED_SEEDS): fixed macro names


# --- T19 ---------------------------------------------------------------------------------------


def _seeded(d, W, conds):
    return hy._seeded(d, W, conds)


def _row(
    scope,
    family,
    cid,
    label,
    metric,
    r,
    unit,
    test,
    boot=None,
    used=(),
    p=np.nan,
    note="",
    alpha=stats.DEFAULT_ALPHA,
):
    row = dict(
        zip(
            T19_COLUMNS,
            (scope, family, cid, label, metric, r, unit, test) + (np.nan,) * 5 + ("", note),
        )
    )
    if boot is not None:
        lo, hi = boot.ci(alpha)
        row.update(point=boot.point, ci_lo=lo, ci_hi=hi, p=p, seeds=",".join(str(s) for s in used))
    elif not note:
        row["note"] = "not run"
    return row


def _t1_rows(d, Ws, scope, rs) -> pd.DataFrame:
    """T1 on the scope, then T1's r-pooled rows at each r (contrast_table on L0 + that r)."""
    parts = [fg.contrast_table(d, Ws)]
    for r in rs:
        at = d[(d["policy"] == "L0") | np.isclose(d["r"], r)]
        t = fg.contrast_table(at, Ws)
        parts.append(t[t["r"] == POOLED].assign(r=f"{r:g}"))
    t = pd.concat(parts, ignore_index=True).drop(columns="p_holm")
    t["unit"] = "pp"
    return t.assign(scope=scope)[T19_COLUMNS]


def _ratio_rows(d, Ws, scope, rs) -> list[dict]:
    """cost (rho, rho4, kappa) and precondition (pi1, pi2) rows, as hypotheses.evaluate."""
    rows = []
    acc, tok, suc = "accuracy", "agent_tokens", "success"

    def tps(sub, c):
        return stats.boot_ratio(sub, tok, suc, c, Ws)

    for r in rs:  # rho at every r (evaluate: at h1a_r)
        sub, used = _seeded(d, Ws, [C("L3", r), C("L2", r)])
        b = None if sub is None else tps(sub, C("L2", r)) / tps(sub, C("L3", r))
        rows.append(
            _row(
                scope,
                "cost",
                "rho",
                "TPS(L2) / TPS(L3)",
                "tokens per success",
                f"{r:g}",
                "ratio",
                "CI only",
                b,
                used,
            )
        )
    for rr, lab in [(rs, POOLED)] + [(r, f"{r:g}") for r in rs]:
        sub, used = _seeded(d, Ws, [C(p, rr) for p in R.compacting_policies])
        b4 = bk = None
        if sub is not None:
            singles = [C(p, rr) for p in R.single_policies]
            _, sel = stats.select(stats.boot_means(sub, acc, [*singles, C("L4", rr)], Ws)[:-1])
            t4 = tps(sub, C("L4", rr))
            b4 = t4 / stats.take([tps(sub, c) for c in singles], sel)
            bk = t4 / tps(sub, C("L2", rr))
        rows.append(
            _row(
                scope,
                "cost",
                "rho4",
                "TPS(L4) / TPS(best single of L1-L3)",
                "tokens per success",
                lab,
                "ratio",
                "CI only",
                b4,
                used,
            )
        )
        rows.append(
            _row(
                scope,
                "cost",
                "kappa",
                "TPS(L4) / TPS(L2)",
                "tokens per success",
                lab,
                "ratio",
                "CI only",
                bk,
                used,
            )
        )
    sub, used = _seeded(d, Ws, [C("L0"), C("L1", R.pi1_r)])
    b = None if sub is None else stats.contrast(sub, acc, C("L0"), C("L1", R.pi1_r), Ws)
    rows.append(
        _row(
            scope,
            "precondition",
            "pi1",
            "L0 - L1",
            "accuracy",
            f"{R.pi1_r:g}",
            "pp",
            "CI only",
            b,
            used,
        )
    )
    for rr, lab in [(rs, POOLED)] + [(r, f"{r:g}") for r in rs]:
        label = "under-pressure share, L1-L4"
        if "n_pressure" not in d.columns:
            rows.append(
                _row(
                    scope,
                    "precondition",
                    "pi2",
                    label,
                    "share of gold-write decisions",
                    lab,
                    "%",
                    "point",
                    note="needs episodes.csv n_pressure",
                )
            )
            continue
        conds = [C(p, rr) for p in R.compacting_policies]
        sub, used = _seeded(d, Ws, conds)
        b = None if sub is None else ds.pooled(sub, "n_pressure", "n_gold_writes", conds, Ws)
        rows.append(
            _row(
                scope,
                "precondition",
                "pi2",
                label,
                "share of gold-write decisions",
                lab,
                "%",
                "point",
                b,
                used,
            )
        )
    return rows


def _drop(sub, W, rr) -> stats.Boot:
    """D1 = Acc(L0) − mean over L1–L4 of the policy's accuracy at rr (equal episode counts, so
    the mean over every L1–L4 episode)."""
    if isinstance(rr, tuple) and not rr:
        raise stats.PairingError("no compacting condition")
    m = stats.boot_means(sub, "accuracy", [C("L0")] + [C(p, rr) for p in fg.POLICIES], W)
    return m[0] - ds.pooled(sub, "accuracy", None, [C(p, rr) for p in fg.POLICIES], W)


def _vs_l0_rows(d, Ws, scope, rs) -> list[dict]:
    rows = []
    for rr, lab in [(rs, POOLED)] + [(r, f"{r:g}") for r in rs]:
        comp = [C(p, rr) for p in fg.POLICIES]
        sub, used = _seeded(d, Ws, [C("L0")] + comp)
        b = None if sub is None else _drop(sub, Ws, rr)
        rows.append(
            _row(
                scope,
                "vs L0",
                "D1",
                "L0 - mean(L1-L4)",
                "accuracy",
                lab,
                "pp",
                "two-sided",
                b,
                used,
                np.nan if b is None else b.p_two_sided(),
            )
        )
        for cid, num, metric in (
            ("D2", "n_missing", "share missing"),
            ("D3", "n_wrong_argument", "share wrong-argument"),
        ):
            b = (
                None
                if sub is None
                else (
                    ds.pooled(sub, num, "n_gold_writes", comp, Ws)
                    - stats.boot_ratio(sub, num, "n_gold_writes", C("L0"), Ws)
                )
            )
            rows.append(
                _row(
                    scope,
                    "vs L0",
                    cid,
                    "L1-L4 - L0",
                    metric,
                    lab,
                    "pp",
                    "two-sided",
                    b,
                    used,
                    np.nan if b is None else b.p_two_sided(),
                )
            )
        for k, p in enumerate(fg.POLICIES, start=4):
            s2, u2 = _seeded(d, Ws, [C(p, rr), C("L0")])
            b = (
                None
                if s2 is None
                else stats.contrast(s2, "agent_tokens", C(p, rr), C("L0"), Ws, den="success")
            )
            rows.append(
                _row(
                    scope,
                    "vs L0",
                    f"D{k}",
                    f"{p} - L0",
                    "tokens per success",
                    lab,
                    "tokens",
                    "two-sided",
                    b,
                    u2,
                    np.nan if b is None else b.p_two_sided(),
                )
            )
        # D8: a missing write cannot be wrong, so D3 also falls when more writes go missing; the
        # share of matched (non-missing) writes does not (fp4-35k.37, review R4-11)
        b = (
            None
            if sub is None
            else (
                ds.pooled(sub, "n_wrong_argument", "n_matched", comp, Ws)
                - stats.boot_ratio(sub, "n_wrong_argument", "n_matched", C("L0"), Ws)
            )
        )
        rows.append(
            _row(
                scope,
                "vs L0",
                "D8",
                "L1-L4 - L0",
                "wrong-argument given matched",
                lab,
                "pp",
                "two-sided",
                b,
                used,
                np.nan if b is None else b.p_two_sided(),
            )
        )
    return rows


def contrast_rows(df: pd.DataFrame, W: stats.BootWeights) -> pd.DataFrame:
    """T19 numbers (see the module docstring)."""
    parts = []
    for scope in fg._scopes(df):
        d, Ws = fg._scope(df, W, scope)
        rs = fg.r_values(d)
        if not rs:  # no compacting condition: nothing to contrast
            continue
        parts.append(_t1_rows(d, Ws, scope, rs))
        extra = _ratio_rows(d, Ws, scope, rs) + _vs_l0_rows(ds.derive(d), Ws, scope, rs)
        parts.append(pd.DataFrame(extra, columns=T19_COLUMNS))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=T19_COLUMNS)


def _shown_value(unit, x) -> str:
    """Table view of a T19 value; a value that rounds to zero has no minus sign."""
    if pd.isna(x):
        return ""
    if np.isinf(x):
        return "inf" if x > 0 else "-inf"
    if unit in ("pp", "%"):
        s = f"{x * 100:.1f}"
    elif unit == "tokens":
        s = f"{x / 1e3:.1f}k"
    else:
        s = f"{x:.2f}"
    return s[1:] if s.startswith("-") and not s.strip("-0.k") else s


_p = fg._p


def table_domain_r(df, W, out_dir, label: str = "") -> pd.DataFrame:
    """T19: write T19_domain_r.{csv,tex,md}."""
    t = contrast_rows(df, W)
    shown = pd.DataFrame(
        {
            "Scope": t["scope"],
            "ID": t["id"],
            "Contrast": t["contrast"],
            "Metric": t["metric"],
            "r": t["r"],
            "Unit": t["unit"],
            "Estimate": [_shown_value(u, x) for u, x in zip(t["unit"], t["point"])],
            "95% CI": [
                f"[{_shown_value(u, a)}, {_shown_value(u, b)}]" if pd.notna(a) else n
                for u, a, b, n in zip(t["unit"], t["ci_lo"], t["ci_hi"], t["note"])
            ],
            "p (unadjusted)": t["p"].map(_p),
            "Seeds": t["seeds"],
        }
    )
    caption = (
        f"{label + '. ' if label else ''}T1 per domain and per r, with the cost ratios, "
        f"Pi1/Pi2 and the changes vs L0 (PREREG §4.4, §4.5, §8 item 3; amendment A4). "
        f"Descriptive: unadjusted p, no Holm family, no verdict (verdicts: T1, T9). "
        f"r = pooled: T1's r-pooled contrast; r = 0.3/0.5/0.7 on that r alone. Paired "
        f"task-clustered bootstrap; a domain uses its own stratum of the shared weights. "
        f"Units: pp, ratio, % (Pi2), tokens per success in thousands. Weighting: "
        f"accuracy (T1 family A, E; D1) is the mean of per-episode accuracy "
        f"({fg.EPISODE_W}); share missing (B1-B2, D2), share wrong-argument (D3) and "
        f"Pi2 are sums over gold writes ({fg.WRITE_W}); D8 = wrong-argument ÷ matched "
        f"(non-missing) writes, also {fg.WRITE_W}; A9 is over leaves "
        f"({fg.LEAF_W})."
    )
    fg.write_table(t, out_dir, "T19_domain_r", caption=caption, display=shown)
    return t


# --- per-seed drops and F8 ---------------------------------------------------------------------


def drops_by_seed(df, W) -> pd.DataFrame:
    """D1 (r-pooled) per scope on all analysed seeds ("1,2") and on each seed alone (one seed:
    one row, labelled with that seed)."""
    frame = fg.figure_frame(df, W.excluded, W.expected)
    rs = fg.r_values(frame)
    seeds = sorted(int(s) for s in frame["seed"].unique())
    rows = []
    for scope in fg._scopes(frame):
        d, Ws = fg._scope(frame, W, scope)
        each = [(str(s), [s]) for s in seeds] if len(seeds) > 1 else []
        for label, sel in [(",".join(map(str, seeds)), seeds)] + each:
            try:
                b = _drop(d[d["seed"].isin(sel)], Ws, rs)
            except stats.PairingError:  # a policy absent (cut cell): no drop
                continue
            lo, hi = b.ci()
            rows.append({"scope": scope, "seed": label, "point": b.point, "lo": lo, "hi": hi})
    return pd.DataFrame(rows, columns=["scope", "seed", "point", "lo", "hi"])


F8 = "F8_accuracy_drop_by_domain"
_ROWS = ("mean", *fg.POLICIES)
_ROW_LABEL = {"mean": "Mean of L1–L4", **{p: fg.SHORT[p] for p in fg.POLICIES}}


def drop_figure_data(df, W) -> tuple[pd.DataFrame, dict]:
    """F8 rows (scope, row, point, lo, hi, lo50, hi50: change vs L0, r-pooled) and {scope: L0
    accuracy}. A policy with no episodes is left out, and the mean row needs all four."""
    frame = fg.figure_frame(df, W.excluded, W.expected)
    rs = fg.r_values(frame)
    rows, l0 = [], {}
    for scope in fg._scopes(frame):
        d, Ws = fg._scope(frame, W, scope)
        try:
            l0[scope] = stats.boot_mean(d, "accuracy", C("L0"), Ws).point
        except stats.PairingError:
            continue
        boots = {}
        for key in _ROWS if rs else ():
            try:
                boots[key] = (
                    -_drop(d, Ws, rs)
                    if key == "mean"
                    else stats.contrast(d, "accuracy", C(key, rs), C("L0"), Ws)
                )
            except stats.PairingError:  # an absent policy (cut cell)
                pass
        for key, b in boots.items():
            lo, hi = b.ci()
            lo50, hi50 = b.ci(0.5)
            rows.append(
                {
                    "scope": scope,
                    "row": key,
                    "point": b.point,
                    "lo": lo,
                    "hi": hi,
                    "lo50": lo50,
                    "hi50": hi50,
                    "n_tasks": d[["domain", "task"]].drop_duplicates().shape[0],
                }
            )
    return pd.DataFrame(
        rows, columns=["scope", "row", "point", "lo", "hi", "lo50", "hi50", "n_tasks"]
    ), l0


def fig_accuracy_drop(df, W, out_dir) -> pd.DataFrame:
    """F8: change in accuracy vs full history by domain (exploratory, PREREG §12)."""
    est, l0 = drop_figure_data(df, W)
    if est.empty:
        print("skip F8: no compacting policy paired with L0")
        return est
    seeds = drops_by_seed(df, W)
    seeds = (
        seeds[~seeds["seed"].astype(str).str.contains(",")]
        if seeds["seed"].nunique() > 1
        else seeds.iloc[0:0]
    )
    scopes = list(dict.fromkeys(est["scope"]))
    matplotlib.rcParams.update(fg.RC)
    fig = Figure(figsize=(min(7.0, 2.35 * len(scopes) + 0.9), 2.5), layout="constrained")
    axes = fig.subplots(1, len(scopes), sharex=True, sharey=True, squeeze=False)[0]
    vals = est[["lo", "hi"]].to_numpy().ravel() * 100
    vals = np.append(vals[np.isfinite(vals)], 0.0)
    lo, hi = vals.min() - 3, vals.max() + 3
    ypos = {k: i for i, k in enumerate(reversed(_ROWS))}
    for ax, scope in zip(axes, scopes):
        part = est[est["scope"] == scope].set_index("row")
        ax.axvline(0, color=fg.L0_COLOR, lw=1.0, ls=(0, (6, 2)), zorder=1)
        for key in [k for k in _ROWS if k in part.index]:
            row, y = part.loc[key], ypos[key]
            color = fg.INK if key == "mean" else fg.COLORS[key]
            marker = "o" if key == "mean" else fg.MARKERS[key]
            ax.plot(
                [row["lo"] * 100, row["hi"] * 100],
                [y, y],
                color=color,
                lw=1.0,
                solid_capstyle="butt",
                zorder=2,
            )
            ax.plot(
                [row["lo50"] * 100, row["hi50"] * 100],
                [y, y],
                color=color,
                lw=4.0,
                alpha=0.55,
                solid_capstyle="butt",
                zorder=2,
            )
            ax.plot(
                row["point"] * 100,
                y,
                marker,
                color=color,
                ms=6 if key == "mean" else 5,
                mec="white",
                mew=0.6,
                zorder=3,
            )
        for k, (_, s) in enumerate(seeds[seeds["scope"] == scope].iterrows()):
            ax.plot(
                -s["point"] * 100,
                ypos["mean"] + 0.28,
                ["o", "s", "D"][k % 3],
                mfc="white",
                mec=fg.MUTED,
                ms=3.5,
                mew=0.8,
                ls="none",
                zorder=3,
                label=f"seed {s['seed']} alone",
            )
        n = int(part["n_tasks"].iloc[0])
        ax.set_title(
            f"{fg.SCOPE_TITLE.get(scope, scope)} ({n} tasks)\nfull history {l0[scope] * 100:.1f}%"
        )
        ax.grid(axis="x", color="#e4e3df", lw=0.6)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(list(ypos.values()), [_ROW_LABEL[k] for k in ypos])
    axes[0].set_ylim(-0.6, len(_ROWS) - 0.4)
    axes[0].set_xlim(lo, hi)
    fig.supxlabel(
        f"Change in gold-write accuracy ({fg.EPISODE_W}: mean over episodes) vs full "
        "history (dashed line), pp, pooled over r\ndot = estimate, thick bar = middle 50%, thin line = 95% (paired bootstrap "
        "over tasks); exploratory",
        fontsize=fg.RC["axes.labelsize"],
    )
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles,
            labels,
            loc="outside upper center",
            ncol=len(handles),
            frameon=False,
            fontsize=7,
        )
    fg.save_figure(fig, out_dir, F8)
    est.to_csv(Path(out_dir) / f"{F8}.csv", index=False)
    return est


# --- macros ------------------------------------------------------------------------------------

SEC = "Per domain and per r, PREREG 5.4 descriptives (fp4-35k.6; descriptive, no verdicts)"


def kilo(x) -> str:
    """Tokens in thousands, 1 decimal, e.g. 212.6k (\\NA if missing, \\infty if infinite)."""
    if nb._missing(x):
        return nb.NA
    x = float(x)
    if np.isinf(x):
        return nb._signed(x, str)
    return nb._signed(x, lambda v: f"{v / 1e3:.1f}") + "k"


num2 = nb.dec2  # a per-episode count, 2 decimals


DOMAINS = ("airline", "retail")
# per-domain macros of T19 rows: id -> its main r label (T1's / hypotheses.json's)
DOMAIN_KEYS = {
    "A2": "0.5",
    "A7": "0.3 vs 0.7",
    "A8": POOLED,
    "A9": POOLED,
    "B1": POOLED,
    "B2": POOLED,
    "B3": POOLED,
    "B4": POOLED,
    "B5": POOLED,
    "E1": "0.5",
    "E2": POOLED,
    "rho": "0.5",
    "rho4": POOLED,
    "kappa": POOLED,
    "pi1": "0.3",
    "pi2": POOLED,
}
PER_R_KEYS = ("pi2", "rho4", "kappa")
_FMT = {"pp": nb.pct, "%": nb.pct, "ratio": nb.ratio, "tokens": kilo}


def _unit_of(cid):
    return {"rho": "ratio", "rho4": "ratio", "kappa": "ratio", "pi2": "%"}.get(
        cid, "tokens" if cid in ("D4", "D5", "D6", "D7") else "pp"
    )


def macros(res: dict | None) -> dict:
    """numbers.tex macros (fixed names; \\NA without a result). res: run()'s return value."""
    out: dict = {}

    def add(name, value, doc):
        nb._add(out, name, value, doc, SEC)

    t19 = None if res is None else res["t19"].set_index(["scope", "id", "r"])
    t20 = None if res is None else res["t20"].set_index(["scope", "policy", "r", "metric"])
    drops = None if res is None else res["drops"].set_index(["scope", "seed"])

    def row17(scope, cid, r):
        if t19 is None or (scope, cid, r) not in t19.index:
            return None
        return t19.loc[(scope, cid, r)]

    def val(row, k):
        return None if row is None else row[k]

    def contrast(name, scope, cid, r, doc, bare=False):
        """<name>Point (or <name> when bare) and <name>CI of a T19 row."""
        row, f = row17(scope, cid, r), _FMT[_unit_of(cid)]
        add(name if bare else name + "Point", f(val(row, "point")), doc)
        add(
            name + "CI",
            nb.NA if row is None else nb.ci(row["ci_lo"], row["ci_hi"], f),
            doc + ", 95% CI",
        )

    def level(name, scope, pol, r, metric, fmt, doc):
        k = (scope, pol, r, metric)
        v = None if t20 is None or k not in t20.index else t20.loc[k, "point"]
        add(name, fmt(v), doc)

    add(
        "NEpisodesAnalysed",
        nb.NA if res is None else nb.count(res["n_episodes"]),
        "episodes analysed (after exclusions, complete seeds)",
    )
    add(
        "NTasksAnalysed",
        nb.NA if res is None else nb.count(res["n_tasks"]),
        "(domain, task) with episodes in the analysis",
    )
    # levels (T20), r-pooled, all tasks and per domain
    for scope, suf in (("all", ""), ("airline", "Airline"), ("retail", "Retail")):
        for p in ("L0", *fg.POLICIES):
            r = "" if p == "L0" else ds.POOLED
            level(
                nb.macro_name("Acc", p, suf),
                scope,
                p,
                r,
                "accuracy",
                nb.pct,
                f"accuracy {p}, r-pooled, {scope}, %",
            )
        level(
            nb.macro_name("Success", "L0", suf),
            scope,
            "L0",
            "",
            "success",
            nb.pct,
            f"task success L0, {scope}, %",
        )
        level(
            nb.macro_name("Success", "Compacted", suf),
            scope,
            ds.COMPACTED,
            ds.POOLED,
            "success",
            nb.pct,
            f"task success over L1-L4 and r, {scope}, %",
        )
        level(
            nb.macro_name("Relookups", "L0", suf),
            scope,
            "L0",
            "",
            "relookups",
            num2,
            f"re-lookups per episode L0, {scope}",
        )
        level(
            nb.macro_name("Relookups", "Compacted", suf),
            scope,
            ds.COMPACTED,
            ds.POOLED,
            "relookups",
            num2,
            f"re-lookups per episode over L1-L4 and r, {scope}",
        )
    # accuracy drop D1 (vs L0), per scope, per seed, per r
    for scope, suf in (("all", "All"), ("airline", "Airline"), ("retail", "Retail")):
        contrast(
            nb.macro_name("AccDrop", suf),
            scope,
            "D1",
            POOLED,
            f"Acc(L0) - mean accuracy over L1-L4 and r, {scope}, pp",
            bare=True,
        )
        for s in SEED_MACROS:
            v = (
                None
                if drops is None or (scope, str(s)) not in drops.index
                else drops.loc[(scope, str(s)), "point"]
            )
            add(
                nb.macro_name("AccDrop", suf, "Seed", s),
                nb.pct(v),
                f"accuracy drop, {scope}, seed {s} alone, pp",
            )
        for r in R.rs:
            contrast(
                nb.macro_name("AccDrop", suf, "r", r),
                scope,
                "D1",
                f"{r:g}",
                f"accuracy drop at r = {r:g}, {scope}, pp",
                bare=True,
            )
    # failure types vs L0 (fp4-35k.35's numbers, per domain)
    for cid, stem, what in (
        ("D2", "MissingDiff", "missing"),
        ("D3", "WrongDiff", "wrong-argument"),
    ):
        contrast(stem, "all", cid, POOLED, f"share {what} over L1-L4 minus L0, pp")
        for scope, suf in (("airline", "Airline"), ("retail", "Retail")):
            contrast(
                stem + suf,
                scope,
                cid,
                POOLED,
                f"share {what} over L1-L4 minus L0, {scope}, pp",
                bare=True,
            )
    # wrong-argument given matched (fp4-35k.37): levels (T20) and L1-L4 minus L0 (T19 D8)
    for scope, suf in (("all", ""), ("airline", "Airline"), ("retail", "Retail")):
        for lab, pol, r in (("LZero", "L0", ""), ("Compacted", ds.COMPACTED, ds.POOLED)):
            k = (scope, pol, r, "wrong_given_matched")
            row = None if t20 is None or k not in t20.index else t20.loc[k]
            name, doc = (
                nb.macro_name("WrongGivenMatched", lab, suf),
                f"wrong-argument given matched {pol}, {scope}, % of matched writes",
            )
            add(name, nb.pct(val(row, "point")), doc)
            add(
                name + "CI",
                nb.NA if row is None else nb.ci(row["ci_lo"], row["ci_hi"], nb.pct),
                doc + ", 95% CI",
            )
    contrast(
        "WrongGivenMatchedDiff",
        "all",
        "D8",
        POOLED,
        "wrong-argument given matched over L1-L4 minus L0, pp",
    )
    for scope, suf in (("airline", "Airline"), ("retail", "Retail")):
        contrast(
            "WrongGivenMatchedDiff" + suf,
            scope,
            "D8",
            POOLED,
            f"wrong-argument given matched over L1-L4 minus L0, {scope}, pp",
            bare=True,
        )
    # TPS levels and TPS(Lk) - TPS(L0) are in T19/T20 only: the cost table (T22) emits the
    # \TPS* and \TPSDiff* macros
    # T19 per domain (main r of each id) and per r (all tasks)
    for scope in DOMAINS:
        for cid, r in DOMAIN_KEYS.items():
            contrast(nb.macro_name(cid, scope), scope, cid, r, f"{cid} at r = {r}, {scope}")
    for cid in PER_R_KEYS:
        for r in R.rs:
            contrast(nb.macro_name(cid, "r", r), "all", cid, f"{r:g}", f"{cid} at r = {r:g}")
    return out


# --- entry point -------------------------------------------------------------------------------


def run(df, W, fig_dir, tab_dir, label: str = "") -> dict:
    """T19, T20, F8 and the per-seed drops; the dict macros() reads."""
    fig_dir, tab_dir = Path(fig_dir), Path(tab_dir)
    t19 = table_domain_r(df, W, tab_dir, label=label)
    t20, skipped = ds.table_descriptives(df, W, tab_dir, label=label)
    if skipped:
        print(f"T20: skipped (columns absent): {', '.join(skipped)}")
    fig_accuracy_drop(df, W, fig_dir)
    frame = fg.figure_frame(df, W.excluded, W.expected)
    return {
        "t19": t19,
        "t20": t20,
        "t20_skipped": skipped,
        "drops": drops_by_seed(df, W),
        "n_episodes": len(df),
        "n_tasks": df[["domain", "task"]].drop_duplicates().shape[0],
        "seeds": sorted(int(s) for s in frame["seed"].unique()),
        "paths": {"figures": fig_dir, "tables": tab_dir},
    }
