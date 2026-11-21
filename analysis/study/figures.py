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
