"""MUST figures and tables of the study (spec §6.11): F1, F3, F5, F7, T1, T9.

Inputs are DataFrames read from the eval CSVs (layer 3 reads only CSVs, spec §5); every number
comes from stats.py. Outputs: figures as PNG + PDF + a CSV of the plotted numbers (the table
view), tables as CSV (raw numbers) + LaTeX (booktabs) + Markdown.

episodes.csv, one row per episode (`task` read as str):
    episode_id                                   str
    domain, task, seed, policy, r                str, str, int, "L0"…"L4", float (NaN for L0)
    n_gold_writes, n_correct,
    n_wrong_argument, n_missing                  int, matching.py SUMMARY_COLUMNS
    success                                      0/1, τ² reward (spec §6.10)
    agent_tokens                                 int, vLLM prompt + completion tokens of every
                                                 agent and summarizer call (PREREG §3, U16)
    confused                                     0/1, any same-customer confusion (PREREG §3)
leaves.csv (F3 and contrast A9 only): matching.py LEAF_COLUMNS `episode_id`, `right_primary`, plus
    low_info                                     bool, the labeler's low-information flag
    provenance_l0                                "dialogue" | "record-only" | "derived": the
                                                 per-episode label of the L0 run of the same task
                                                 and seed (PREREG §3, H2 primary stratifier)
prepare() adds accuracy = n_correct / n_gold_writes and, from leaves, per-episode counts
n_leaves_rec, n_wrong_rec, n_leaves_dia, n_wrong_dia over high-information leaves (wrong = not
right_primary, so leaves of missing writes are wrong: primary scoring).

Figures use the seeds in which all 13 conditions are complete; each T1 contrast uses the seeds in
which its own conditions are complete (PREREG U15). Colours: reference categorical slots 1–4,
validated for CVD; each policy also has its own marker and line style, so the figures read in
grayscale. Rendering is deterministic (Agg, fixed rcParams, no dates in file metadata).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from matplotlib.figure import Figure  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from analysis.study import stats  # noqa: E402

POLICIES = ("L1", "L2", "L3", "L4")
NAMES = {"L0": "Full history (L0)", "L1": "Truncation (L1)", "L2": "Masking (L2)",
         "L3": "Summarization (L3)", "L4": "Hybrid (L4)"}
_STYLE = {  # reference palette slots 1–4 + marker + line style (identity never by colour alone)
    "L1": ("#2a78d6", "o", "-"), "L2": ("#eb6834", "s", "--"),
    "L3": ("#1baf7a", "^", ":"), "L4": ("#eda100", "D", "-."),
}
L0_COLOR = "#52514e"
L0_FILL = "#d9d8d4"
INK, MUTED = "#0b0b0b", "#6b6a66"
RC = {
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#e4e3df", "grid.linewidth": 0.6,
    "lines.linewidth": 1.6, "lines.markersize": 5, "pdf.fonttype": 42, "svg.hashsalt": "fp4",
    "figure.dpi": 100, "savefig.dpi": 200,
}


def policy_style(policy: str) -> dict:
    """Matplotlib kwargs for a policy's line: colour, marker, line style and legend label."""
    color, marker, ls = _STYLE[policy]
    return {"color": color, "marker": marker, "linestyle": ls, "label": NAMES[policy],
            "markeredgecolor": "white", "markeredgewidth": 0.6}


# --- writing -----------------------------------------------------------------------------------

def new_figure(n_panels: int, sharey: bool = True, height: float = 2.6):
    """A Figure (no pyplot state) with n_panels axes side by side."""
    matplotlib.rcParams.update(RC)
    fig = Figure(figsize=(min(7.0, 2.35 * n_panels + 0.5), height), layout="constrained")
    axes = fig.subplots(1, n_panels, sharey=sharey, squeeze=False)[0]
    return fig, list(axes)


def save_figure(fig: Figure, out_dir, name: str) -> list[Path]:
    """Write <name>.png and <name>.pdf with no timestamps or software strings in the metadata."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    png, pdf = out / f"{name}.png", out / f"{name}.pdf"
    fig.savefig(png, metadata={"Software": None})
    fig.savefig(pdf, metadata={"Creator": None, "Producer": None, "CreationDate": None})
    return [png, pdf]


_TEX_ESC = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
            "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}",
            "^": r"\textasciicircum{}", "−": "-", "–": "--", "Δ": r"$\Delta$", "ρ": r"$\rho$",
            "κ": r"$\kappa$", "Π": r"$\Pi$", "≤": r"$\leq$", "≥": r"$\geq$", "×": r"$\times$",
            "÷": r"$\div$", "±": r"$\pm$", "₄": r"$_4$", "·": r"$\cdot$"}


def tex_escape(s) -> str:
    return "".join(_TEX_ESC.get(ch, ch) for ch in str(s))


def _cell(v) -> str:
    if isinstance(v, (float, np.floating)):
        return "" if np.isnan(v) else f"{v:.4g}"
    return str(v)


def write_table(df: pd.DataFrame, out_dir, name: str, caption: str = "",
                display: pd.DataFrame | None = None) -> list[Path]:
    """<name>.csv (raw df) + <name>.tex and <name>.md (display, default df formatted)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    shown = df if display is None else display
    cols = [str(c) for c in shown.columns]
    rows = [[_cell(v) for v in rec] for rec in shown.itertuples(index=False)]
    csv, tex, md = out / f"{name}.csv", out / f"{name}.tex", out / f"{name}.md"
    df.to_csv(csv, index=False)
    lines = [r"\begin{table}[t]", r"\centering", r"\small"]
    if caption:
        lines.append(rf"\caption{{{tex_escape(caption)}}}")
    lines += [rf"\label{{tab:{name}}}", r"\begin{tabular}{" + "l" * len(cols) + "}", r"\toprule",
              " & ".join(tex_escape(c) for c in cols) + r" \\", r"\midrule"]
    lines += [" & ".join(tex_escape(c) for c in r) + r" \\" for r in rows]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    tex.write_text("\n".join(lines) + "\n")

    def md_row(cells):
        return "| " + " | ".join(c.replace("|", r"\|") for c in cells) + " |"

    body = [md_row(cols), "|" + "|".join("---" for _ in cols) + "|"] + [md_row(r) for r in rows]
    md.write_text(("**" + caption + "**\n\n" if caption else "") + "\n".join(body) + "\n")
    return [csv, tex, md]


# --- inputs ------------------------------------------------------------------------------------

EPISODE_COLUMNS = ("episode_id", "domain", "task", "seed", "policy", "r", "n_gold_writes",
                   "n_correct", "n_wrong_argument", "n_missing", "success", "agent_tokens",
                   "confused")
LEAF_COLUMNS = ("episode_id", "right_primary", "low_info", "provenance_l0")
STRATA = {"rec": "record-only", "dia": "dialogue"}
_PROVENANCE = {"dialogue", "record-only", "derived"}

# name: (numerator column, denominator column or None = per-episode mean)  (PREREG §3)
METRICS = {
    "accuracy": ("accuracy", None),
    "wrong_argument_share": ("n_wrong_argument", "n_gold_writes"),
    "missing_share": ("n_missing", "n_gold_writes"),
    "confusion_rate": ("confused", None),
    "tps": ("agent_tokens", "success"),
    "error_rec": ("n_wrong_rec", "n_leaves_rec"),
    "error_dia": ("n_wrong_dia", "n_leaves_dia"),
}


def _require(df: pd.DataFrame, cols, what: str):
    absent = [c for c in cols if c not in df.columns]
    if absent:
        raise KeyError(f"{what} lacks columns {absent}")


def _as_bool(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s
    m = s.astype(str).str.strip().str.lower().map({"true": True, "1": True, "1.0": True,
                                                   "false": False, "0": False, "0.0": False})
    if m.isna().any():
        raise ValueError(f"column {s.name!r} has non-boolean values")
    return m.astype(bool)


def prepare(episodes: pd.DataFrame, leaves: pd.DataFrame | None = None) -> pd.DataFrame:
    """Validated episode table with `accuracy` and, given leaves, the H2 stratum counts."""
    _require(episodes, EPISODE_COLUMNS, "episodes")
    df = episodes.copy()
    df["task"] = df["task"].astype(str)
    df["seed"] = df["seed"].astype(int)
    df["r"] = pd.to_numeric(df["r"], errors="coerce").astype(float)
    if (df["n_gold_writes"] <= 0).any():
        raise ValueError("every episode needs n_gold_writes > 0")
    df["accuracy"] = df["n_correct"] / df["n_gold_writes"]
    if leaves is None:
        return df
    _require(leaves, LEAF_COLUMNS, "leaves")
    lv = leaves[list(LEAF_COLUMNS)].copy()
    lv["right_primary"] = _as_bool(lv["right_primary"])
    lv["low_info"] = _as_bool(lv["low_info"])
    bad = set(lv["provenance_l0"].unique()) - _PROVENANCE
    if bad:
        raise ValueError(f"unknown provenance_l0 labels {sorted(map(str, bad))}")
    lv = lv[~lv["low_info"]]
    for suf, label in STRATA.items():
        part = lv[lv["provenance_l0"] == label].groupby("episode_id")["right_primary"]
        df[f"n_leaves_{suf}"] = df["episode_id"].map(part.size()).fillna(0).astype(int)
        df[f"n_wrong_{suf}"] = df["episode_id"].map(part.apply(lambda x: int((~x).sum()))) \
            .fillna(0).astype(int)
    return df


def r_values(df: pd.DataFrame) -> tuple[float, ...]:
    return tuple(sorted(float(r) for r in df["r"].dropna().unique()))


def conditions(df: pd.DataFrame) -> list[stats.Cond]:
    """L0 and every (policy, r) present in the data, in plotting order."""
    present = set(zip(df["policy"], df["r"].round(9)))
    out = [stats.Cond("L0")] if (df["policy"] == "L0").any() else []
    return out + [stats.Cond(p, r) for p in POLICIES for r in r_values(df)
                  if (p, round(r, 9)) in present]


def figure_frame(df: pd.DataFrame) -> pd.DataFrame:
    """The episodes of the seeds in which every condition present is complete (paired points)."""
    seeds = stats.complete_seeds(df, conditions(df))
    if not seeds:
        raise stats.PairingError("no seed has every condition complete")
    return df[df["seed"].isin(seeds)]


def _scope(df, W, scope):
    if scope == "all":
        return df, W
    return df[df["domain"] == scope], W.subset([scope])


def _boot(df, metric, cond, W) -> stats.Boot:
    num, den = METRICS[metric]
    if den is None:
        return stats.boot_mean(df, num, cond, W)
    return stats.boot_ratio(df, num, den, cond, W)


def condition_estimates(df: pd.DataFrame, W: stats.BootWeights, metric: str, conds=None,
                        scopes=("all", "airline", "retail"), alpha=stats.DEFAULT_ALPHA):
    """One row per (scope, condition): point and percentile CI from stats.py; absent cells skipped."""
    conds = conditions(df) if conds is None else [stats.as_cond(c) for c in conds]
    rows = []
    for scope in scopes:
        sub, Ws = _scope(df, W, scope)
        for c in conds:
            try:
                b = _boot(sub, metric, c, Ws)
            except stats.PairingError:
                continue
            lo, hi = b.ci(alpha)
            r = c.r if isinstance(c.r, float) else np.nan   # NaN for L0 and r-pooled
            in_r = np.zeros(len(sub), dtype=bool)
            for x in c.rs:
                in_r |= sub["r"].isna().to_numpy() if x is None else np.isclose(sub["r"], x)
            n = int(((sub["policy"] == c.policy).to_numpy() & in_r).sum())
            rows.append({"scope": scope, "policy": c.policy, "r": r, "metric": metric,
                         "point": b.point, "ci_lo": lo, "ci_hi": hi, "n_episodes": n})
    return pd.DataFrame(rows, columns=["scope", "policy", "r", "metric", "point", "ci_lo",
                                       "ci_hi", "n_episodes"])


# --- policy × r panels (F1, F5, F7) ------------------------------------------------------------

_DODGE = {"L1": -0.018, "L2": -0.006, "L3": 0.006, "L4": 0.018}
R_LABEL = "Kept fraction r (history kept after compaction ÷ trigger budget B)"
L0_LABEL = "Full history (L0), 95% CI band"
SCOPE_TITLE = {"all": "All tasks", "airline": "Airline", "retail": "Retail"}


def _top(values) -> float:
    v = np.asarray([x for x in values if np.isfinite(x)], dtype=float)
    return float(v.max()) if v.size else 1.0


def _policy_r_panel(ax, est: pd.DataFrame, scale: float, ylim=None):
    """L0 as a horizontal line + CI band; L1–L4 as dodged points with 95% CIs, joined across r."""
    finite_top = _top(pd.concat([est["point"], est["ci_hi"]]) * scale)
    # Extreme CI ends (few successes in a replicate) are clipped at 2.5× the largest point.
    top = ylim[1] if ylim else min(finite_top, 2.5 * _top(est["point"] * scale)) * 1.08 + 1e-12
    rs = sorted(est["r"].dropna().unique())
    l0 = est[est["policy"] == "L0"]
    if not l0.empty:
        lo, hi, pt = (min(l0[k].item() * scale, top) for k in ("ci_lo", "ci_hi", "point"))
        ax.axhspan(lo, hi, color=L0_FILL, alpha=0.7, lw=0, zorder=0, label=L0_LABEL)
        ax.axhline(pt, color=L0_COLOR, lw=1.2, ls=(0, (6, 2)), zorder=1)
    for pol in POLICIES:
        part = est[est["policy"] == pol].sort_values("r")
        if part.empty:
            continue
        x = part["r"].to_numpy() + _DODGE[pol]
        y = part["point"].to_numpy() * scale
        lo = part["ci_lo"].to_numpy() * scale
        hi = np.minimum(part["ci_hi"].to_numpy() * scale, top)
        st = policy_style(pol)
        ax.errorbar(x, y, yerr=[y - lo, hi - y], fmt="none", ecolor=st["color"], elinewidth=1.0,
                    capsize=2, zorder=2)
        ax.plot(x, y, zorder=3, **st)
        clipped = part["ci_hi"].to_numpy() * scale > top
        if clipped.any():  # CI runs past the axis (up to +inf with no success): open arrowhead
            ax.plot(x[clipped], np.full(clipped.sum(), top), marker="^", ls="none",
                    mfc="white", mec=st["color"], ms=5, zorder=4)
    ax.set_xticks(rs, [f"{r:g}" for r in rs])
    if rs:
        ax.set_xlim(min(rs) - 0.06, max(rs) + 0.06)
    ax.set_ylim(*(ylim or (0, top)))


def _scopes(df):
    return ["all"] + sorted(df["domain"].unique()) if df["domain"].nunique() > 1 else ["all"]


def _scope_title(df, scope):
    sub = df if scope == "all" else df[df["domain"] == scope]
    n = sub[["domain", "task"]].drop_duplicates().shape[0]
    return f"{SCOPE_TITLE.get(scope, scope)} ({n} tasks)"


def _legend(fig, ax):
    handles, labels = ax.get_legend_handles_labels()
    handles = [(h, Line2D([], [], color=L0_COLOR, lw=1.2, ls=(0, (6, 2)))) if lab == L0_LABEL
               else h for h, lab in zip(handles, labels)]
    order = sorted(range(len(labels)), key=lambda i: labels[i] != L0_LABEL)
    fig.legend([handles[i] for i in order], [labels[i] for i in order], loc="outside upper center",
               ncol=5, frameon=False, handlelength=2.6, columnspacing=1.2)


def _by_scope_figure(df, W, out_dir, metric, name, scale, ylabel, sharey):
    df = figure_frame(df)
    scopes = _scopes(df)
    est = condition_estimates(df, W, metric, scopes=scopes)
    fig, axes = new_figure(len(scopes), sharey=sharey, height=2.7)
    ylim = None
    if sharey:
        ylim = (0, min(100.0, _top(pd.concat([est["point"], est["ci_hi"]]) * scale) * 1.08)) \
            if scale == 100 else None
    for ax, scope in zip(axes, scopes):
        _policy_r_panel(ax, est[est["scope"] == scope], scale, ylim)
        ax.set_title(_scope_title(df, scope))
    axes[0].set_ylabel(ylabel)
    fig.supxlabel(R_LABEL, fontsize=RC["axes.labelsize"])
    _legend(fig, axes[0])
    save_figure(fig, out_dir, name)
    est.to_csv(Path(out_dir) / f"{name}.csv", index=False)
    return est


def fig_accuracy(df, W, out_dir) -> pd.DataFrame:
    """F1: gold-write accuracy vs r per policy, 95% CIs, L0 band; all tasks and per domain."""
    return _by_scope_figure(df, W, out_dir, "accuracy", "F1_accuracy_vs_r", 100,
                            "Gold-write accuracy (%)", sharey=True)


def fig_tokens_per_success(df, W, out_dir) -> pd.DataFrame:
    """F7: agent tokens per successful episode (ratio of sums) vs r per policy, L0 band."""
    return _by_scope_figure(df, W, out_dir, "tps", "F7_tokens_per_success", 1e-3,
                            "Agent tokens per success (thousands)", sharey=False)


def fig_failures(df, W, out_dir) -> pd.DataFrame:
    """F5: failure types vs r per policy (all tasks): wrong-argument and missing shares of gold
    writes (ratios of sums) and the same-customer confusion rate (share of episodes)."""
    df = figure_frame(df)
    panels = {"wrong_argument_share": "Wrong-argument writes\n(% of gold writes)",
              "missing_share": "Missing writes\n(% of gold writes)",
              "confusion_rate": "Same-customer confusion\n(% of episodes)"}
    est = pd.concat([condition_estimates(df, W, m, scopes=("all",)) for m in panels],
                    ignore_index=True)
    top = min(100.0, _top(pd.concat([est["point"], est["ci_hi"]]) * 100) * 1.08)
    fig, axes = new_figure(len(panels), sharey=True, height=2.8)
    for ax, (m, title) in zip(axes, panels.items()):
        _policy_r_panel(ax, est[est["metric"] == m], 100, (0, top))
        ax.set_title(title)
    axes[0].set_ylabel("Percent (%)")
    fig.supxlabel(R_LABEL, fontsize=RC["axes.labelsize"])
    _legend(fig, axes[0])
    save_figure(fig, out_dir, "F5_failure_types")
    est.to_csv(Path(out_dir) / "F5_failure_types.csv", index=False)
    return est


STRATUM_ORDER = (("dia", "dialogue", "Dialogue"), ("rec", "record-only", "Record-only"))
_F3_POLICIES = ("L0", "L2", "L3")


def fig_provenance(df, W, out_dir) -> pd.DataFrame:
    """F3: provenance crossover. Leaf error rate (ratio of sums, high-information leaves, missing
    writes' leaves wrong) by L0-run stratum for L2 and L3, with L0 for reference; panels r-pooled
    and each r. Lines that cross between strata are the H2 crossover."""
    df = figure_frame(df)
    rs = r_values(df)
    panels = [("r-pooled", rs)] + [(f"r = {r:g}", r) for r in rs]
    rows = []
    for panel, r in panels:
        conds = [stats.Cond("L0")] + [stats.Cond(p, r) for p in _F3_POLICIES[1:]]
        for suf, label, _ in STRATUM_ORDER:
            e = condition_estimates(df, W, f"error_{suf}", conds=conds, scopes=("all",))
            rows.append(e.assign(panel=panel, stratum=label))
    est = pd.concat(rows, ignore_index=True)[["panel", "policy", "stratum", "metric", "point",
                                              "ci_lo", "ci_hi", "n_episodes"]]
    top = min(100.0, _top(pd.concat([est["point"], est["ci_hi"]]) * 100) * 1.08)
    fig, axes = new_figure(len(panels), sharey=True, height=2.7)
    dodge = {"L0": -0.14, "L2": 0.0, "L3": 0.14}
    for ax, (panel, _) in zip(axes, panels):
        part = est[est["panel"] == panel]
        for pol in _F3_POLICIES:
            p = part[part["policy"] == pol].set_index("stratum").reindex(
                [lab for _, lab, _ in STRATUM_ORDER])
            x = np.arange(len(STRATUM_ORDER)) + dodge[pol]
            y, lo, hi = (p[k].to_numpy() * 100 for k in ("point", "ci_lo", "ci_hi"))
            if pol == "L0":
                st = {"color": L0_COLOR, "marker": "o", "linestyle": "none", "mfc": "white",
                      "label": NAMES["L0"]}
            else:
                st = policy_style(pol)
            ax.errorbar(x, y, yerr=[y - lo, np.minimum(hi, top) - y], fmt="none",
                        ecolor=st["color"], elinewidth=1.0, capsize=2, zorder=2)
            ax.plot(x, y, zorder=3, **st)
        ax.set_xticks(range(len(STRATUM_ORDER)), [t for *_, t in STRATUM_ORDER])
        ax.set_xlim(-0.5, len(STRATUM_ORDER) - 0.5)
        ax.set_ylim(0, top)
        ax.set_title(panel)
    axes[0].set_ylabel("Leaf error rate (%)")
    fig.supxlabel("Where the value was available (label from the L0 run of the same task and seed)",
                  fontsize=RC["axes.labelsize"])
    _legend(fig, axes[0])
    save_figure(fig, out_dir, "F3_provenance_crossover")
    est.to_csv(Path(out_dir) / "F3_provenance_crossover.csv", index=False)
    return est
