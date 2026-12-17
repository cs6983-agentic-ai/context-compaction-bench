"""Presentation figures P1–P6: the interim report, slides and paper versions of the findings.

Design chosen with the team on 2026-11-25 (seed-2 interim report): one Okabe-Ito colour and one
marker per policy (figures.COLORS, MARKERS), action titles, direct labels, every policy measured
against full history as a paired difference (dot = estimate, thick bar = middle 50%, thin line
= 95% range), and a scorecard of the pre-registered hypotheses.

    P1_loss_vs_full   accuracy change vs full history (L0), r-pooled, one row per policy
    P2_cost_map       accuracy vs tokens per solved task, L0 and r-pooled policies
    P3_loss_by_r      P1 at each r, one panel per policy
    P4_failure_mix    gold writes done right / wrong details / never done, per domain
    P5_hypotheses     scorecard: deciding contrast of each hypothesis vs its predicted zone
    P6_h2_crossover   H2: predicted crossover vs found error rates, and the interaction I

Every number comes from stats.py on the shared W, on the seeds in which every condition is
complete (figures.figure_frame, PREREG U15, review B2), so the figures regenerate unchanged in
method when seeds are added. Titles state a claim only when a fixed rule (title_* below) finds
the data support it; otherwise they fall back to a neutral description. Each figure writes
<name>.png, .pdf and .csv (the plotted numbers); make_all returns the facts the report uses.
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.patches import Patch, Rectangle
from matplotlib.transforms import blended_transform_factory

from analysis.study import descriptives as ds
from analysis.study import figures as fg
from analysis.study import hypotheses as hy
from analysis.study import secondary as sec
from analysis.study import stats

C = stats.Cond
POLICIES = fg.POLICIES
ALL = ("L0", *POLICIES)
COLORS, MARKERS, SHORT = fg.COLORS, fg.MARKERS, fg.SHORT
PLANNED_SEEDS = (1, 2, 3)  # spec §2 seeds 1 and 2, plus seed 3 (amendment A2)
INK, MUTED, ZONE = "#1d1d1f", "#666666", "#1E8449"
RC = {
    **fg.RC,
    "font.size": 11,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.labelsize": 10.5,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "axes.grid": False,
    "axes.edgecolor": "#888888",
    "xtick.color": "#444444",
    "ytick.color": "#444444",
    "text.color": INK,
    "axes.labelcolor": INK,
    "savefig.dpi": 220,
}
VERDICT_MARK = {
    "supported": ("✓", "Supported", ZONE),
    "partial": ("◐", "Partial", "#B9770E"),
    "disconfirmed": ("✗", "Disconfirmed", "#C0392B"),
    "inconclusive": ("?", "Inconclusive", "#777777"),
}


def count_order(pending: bool) -> tuple:
    """(verdict, plain label) in scorecard order. An inconclusive verdict reads "not yet decided"
    only while a planned seed is pending; with every planned seed in it is final: "inconclusive"
    (fp4-35k.30)."""
    return (
        ("supported", "supported"),
        ("partial", "partly supported"),
        ("disconfirmed", "disconfirmed"),
        ("inconclusive", "not yet decided" if pending else "inconclusive"),
    )


def verdict_word(verdict, pending: bool) -> str:
    """Plain label of a verdict; a missing or unknown verdict reads as undecided."""
    words = dict(count_order(pending))
    return words.get(verdict, words["inconclusive"])


def pending_seeds(seeds, planned=None, dropped=()) -> list[int]:
    """Planned seeds not analysed yet; a seed excluded as incomplete (A2) is not pending."""
    planned = PLANNED_SEEDS if planned is None else planned
    have, gone = {int(s) for s in seeds}, {int(s) for s in dropped}
    return [int(s) for s in planned if int(s) not in have and int(s) not in gone]


_WORDS = dict(
    enumerate(
        ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")
    )
)


# --- small helpers -----------------------------------------------------------------------------


def _join(items) -> str:
    items = [str(x) for x in items]
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def _word(n: int) -> str:
    return _WORDS.get(n, str(n))


def _name(p: str) -> str:
    return SHORT[p].lower()


def _cap(s: str) -> str:
    return s[:1].upper() + s[1:]


def _pct(r: float) -> str:
    return f"{int(round(r * 100))}%"


def _clean(x):
    """JSON-safe: numpy scalars to Python, NaN/inf to None."""
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return float(x) if np.isfinite(x) else None
    return x


def _seeds_word(seeds) -> str:
    return f"seed {seeds[0]}" if len(seeds) == 1 else f"seeds {_join(seeds)}"


def seed_note(seeds, planned=PLANNED_SEEDS, dropped=()) -> str:
    """'Seed 2 only; seed 1 pending.' / 'Seeds 1 and 2.' / 'Seeds 1 and 2 only; seed 3 excluded
    (incomplete).' from the seeds analysed; `dropped`: seeds excluded as incomplete (A2)."""
    seeds = sorted(int(s) for s in seeds)
    dropped = sorted(int(s) for s in dropped)
    pending = [s for s in planned if s not in seeds and s not in dropped]
    head = f"Seed {seeds[0]}" if len(seeds) == 1 else f"Seeds {_join(seeds)}"
    tails = ([f"{_seeds_word(dropped)} excluded (incomplete)"] if dropped else []) + (
        [f"{_seeds_word(pending)} pending"] if pending else []
    )
    if not tails:
        return f"{head}."
    return f"{head} only; {'; '.join(tails)}."


# PREREG §12 / §5.4: policy-vs-full-history contrasts are in no Holm family and decide nothing.
EXPLORATORY = "Exploratory (PREREG §12): unadjusted 95% ranges vs full history, no verdict."


# the weighting of each metric, stated on its figure (fp4-35k.37, review R4-11)
ACC_WEIGHT = f"Accuracy = mean of per-episode accuracy ({fg.EPISODE_W}: each episode counts once)."
TPS_WEIGHT = "Tokens per solved task = ratio of sums (all tokens ÷ all solved tasks)."
MIX_WEIGHT = (
    f"Shares pool every required change ({fg.WRITE_W}: an episode counts once per "
    f"change), so “done right” is not the {fg.EPISODE_W} accuracy of the other figures."
)
SCORE_WEIGHT = (
    f"Accuracy rows {fg.EPISODE_W}; missing-write rows {fg.WRITE_W} (sums over "
    f"required changes); mix-up rows a share of episodes ({fg.EPISODE_W}); H2 error "
    f"rates {fg.LEAF_W} (sums over values)."
)


def exploratory(title: str) -> str:
    return f"{title} (exploratory)"


# --- numbers -----------------------------------------------------------------------------------


def _frame(df, W):
    return fg.figure_frame(df, W.excluded, W.expected)


def vs_full(df: pd.DataFrame, W: stats.BootWeights, metric: str, by_r: bool = False):
    """Paired change vs full history (policy − L0) of a figures.METRICS metric, per policy
    r-pooled (r = NaN) or at each r: point, 95% (lo, hi) and 50% (lo50, hi50) intervals."""
    d = _frame(df, W)
    rs = fg.r_values(d)
    num, den = fg.METRICS[metric]
    rows = []
    for p in POLICIES:
        for r in rs if by_r else (None,):
            try:
                b = stats.contrast(d, num, C(p, rs if r is None else r), C("L0"), W, den=den)
            except stats.PairingError:
                continue
            lo, hi = b.ci()
            lo50, hi50 = b.ci(0.5)
            rows.append(
                {
                    "policy": p,
                    "r": np.nan if r is None else r,
                    "metric": metric,
                    "point": b.point,
                    "lo": lo,
                    "hi": hi,
                    "lo50": lo50,
                    "hi50": hi50,
                }
            )
    return pd.DataFrame(
        rows, columns=["policy", "r", "metric", "point", "lo", "hi", "lo50", "hi50"]
    )


def levels(df: pd.DataFrame, W: stats.BootWeights, metric: str) -> pd.DataFrame:
    """Level of a metric for L0 and each r-pooled policy: point and 95% interval."""
    d = _frame(df, W)
    rs = fg.r_values(d)
    rows = []
    for p in ALL:
        try:
            b = fg._boot(d, metric, C("L0") if p == "L0" else C(p, rs), W)
        except stats.PairingError:
            continue
        lo, hi = b.ci()
        rows.append({"policy": p, "metric": metric, "point": b.point, "lo": lo, "hi": hi})
    return pd.DataFrame(rows, columns=["policy", "metric", "point", "lo", "hi"])


def failure_mix(df: pd.DataFrame, W: stats.BootWeights) -> pd.DataFrame:
    """Share of gold writes done right / with wrong arguments / missing (ratio of sums), per
    domain and policy (r-pooled)."""
    d = _frame(df, W)
    rows = []
    for dom in sorted(d["domain"].unique()):
        for p in ALL:
            sub = d[(d["domain"] == dom) & (d["policy"] == p)]
            if sub.empty:
                continue
            n = sub["n_gold_writes"].sum()
            rows.append(
                {
                    "scope": dom,
                    "policy": p,
                    "n_gold_writes": int(n),
                    "correct": sub["n_correct"].sum() / n,
                    "wrong_argument": sub["n_wrong_argument"].sum() / n,
                    "missing": sub["n_missing"].sum() / n,
                }
            )
    return pd.DataFrame(
        rows, columns=["scope", "policy", "n_gold_writes", "correct", "wrong_argument", "missing"]
    )


def multi_write_l0(d: pd.DataFrame) -> dict:
    """{n, of}: full-history episodes with two or more gold writes, of all full-history episodes.
    Those episodes count more in P4's write-weighted shares than in the episode-weighted accuracy
    (fp4-35k.37, review R4-11)."""
    l0 = d[d["policy"] == "L0"]
    return {"n": int((l0["n_gold_writes"] >= 2).sum()), "of": int(len(l0))}


# --- title rules -------------------------------------------------------------------------------


def _by_policy(est, col="point") -> dict:
    return dict(zip(est["policy"], est[col]))


def title_loss(est: pd.DataFrame) -> str:
    """P1. Claim 'every policy loses' only when every 95% range is below zero."""
    pts = est["point"].to_numpy()
    if len(pts) and (est["hi"].to_numpy() < 0).all():
        small, big = int(round(-pts.max() * 100)), int(round(-pts.min() * 100))
        span = f"{small} points" if small == big else f"{small} to {big} points"
        return f"Every policy loses accuracy vs keeping full history ({span})"
    if len(pts) and (pts < 0).all():
        return "Every policy scores below full history; not every gap is clear yet"
    return "Change in accuracy vs full history"


def title_cost(acc: pd.DataFrame, tps: pd.DataFrame) -> str:
    """P2. acc, tps: change vs full history (vs_full rows). Every claim reads the 95% ranges
    (fp4-35k.30): 'cheaper' needs a range below zero, 'costs more' a range above zero for every
    policy, 'less accurate' every accuracy range below zero. Every point ≥ 0 with no range below
    zero gives 'none is clearly cheaper'."""
    cheaper = [
        p
        for p in POLICIES
        if p in set(tps["policy"]) and tps.loc[tps["policy"] == p, "hi"].item() < 0
    ]
    if cheaper:
        verb = "costs" if len(cheaper) == 1 else "cost"
        return (
            f"{_cap(_join(_name(p) for p in cheaper))} {verb} fewer tokens per solved task "
            f"than full history"
        )
    less_accurate = bool(len(acc)) and bool((acc["hi"].to_numpy() < 0).all())
    if len(tps) and (tps["lo"].to_numpy() > 0).all():
        if less_accurate:
            return "Full history is more accurate than every policy and cheaper per solved task"
        return "Every policy costs more tokens per solved task than full history"
    if len(tps) and (tps["point"].to_numpy() >= 0).all():
        if less_accurate:
            return (
                "Every policy is less accurate than full history, and none is clearly cheaper "
                "per solved task"
            )
        return "No policy is clearly cheaper per solved task than full history"
    return "Accuracy vs tokens per solved task"


def close_settings(est: pd.DataFrame) -> list[str]:
    """(policy, r) settings whose 95% range reaches zero, e.g. ['truncation at 70%']."""
    out = []
    for p in POLICIES:
        part = est[(est["policy"] == p) & (est["hi"] >= 0)].sort_values("r")
        out += [f"{_name(p)} at {_pct(r)}" for r in part["r"]]
    return out


def narrows(est: pd.DataFrame) -> bool:
    """Every policy's change vs full history is higher at the largest r than at the smallest."""
    ok = []
    for p in POLICIES:
        part = est[est["policy"] == p].sort_values("r")
        if len(part) >= 2:
            ok.append(part["point"].iloc[-1] > part["point"].iloc[0])
    return bool(ok) and all(ok)


def separates(est: pd.DataFrame) -> bool:
    """Every policy's 95% range at the largest r lies wholly above its range at the smallest r
    (a conservative CI reading of 'narrows'; no paired r contrast is computed here)."""
    ok = []
    for p in POLICIES:
        part = est[est["policy"] == p].sort_values("r")
        if len(part) >= 2:
            ok.append(part["lo"].iloc[-1] > part["hi"].iloc[0])
    return bool(ok) and all(ok)


def title_by_r(est: pd.DataFrame) -> str:
    """P3. est: vs_full(..., by_r=True) rows. 'Narrows' needs every point higher at the largest r
    and the two end ranges apart (separates; fp4-35k.30)."""
    close = close_settings(est)
    if narrows(est) and separates(est):
        head = "Keeping more memory narrows the loss"
        if not close:
            return f"{head}; no setting comes close to full history"
        if len(close) <= 2:
            verb = "comes" if len(close) == 1 else "come"
            return f"{head}; only {_join(close)} {verb} close to full history"
    else:
        head = "Change in accuracy vs full history by memory kept"
        if not close:
            return f"{head}; no setting comes close"
        if len(close) <= 2:
            return f"{head}; only {_join(close)} {'comes' if len(close) == 1 else 'come'} close"
    return f"{head}; {len(close)} of {len(est)} settings come close"


def title_failures(missing: pd.DataFrame, wrong: pd.DataFrame) -> str:
    """P4. missing, wrong: change vs full history (vs_full rows) of the missing / wrong-argument
    shares. A claim needs every policy's range for one kind above zero and every range for the
    other kind to reach zero (fp4-35k.30; no range for missing minus wrong is computed here)."""
    pols = [p for p in POLICIES if p in set(missing["policy"]) and p in set(wrong["policy"])]

    def ci(est, p):
        row = est[est["policy"] == p].iloc[0]
        return row["lo"], row["hi"]

    def up(est):
        return bool(pols) and all(ci(est, p)[0] > 0 for p in pols)

    def flat(est):
        return bool(pols) and all(ci(est, p)[0] <= 0 <= ci(est, p)[1] for p in pols)

    if up(missing) and flat(wrong):
        return "Every policy leaves more actions never done; no clear change in wrong details"
    if up(wrong) and flat(missing):
        return "Every policy gets more details wrong; no clear change in actions never done"
    return "What happened to each required database change"


def title_scorecard(verdicts: dict, pending: bool = False) -> str:
    """P5. verdicts: {hypothesis: verdict}; pending: a planned seed is still to come."""
    vals = list(verdicts.values())
    parts = [
        f"{_word(vals.count(v))} {label}" for v, label in count_order(pending) if vals.count(v)
    ]
    return "Pre-registered hypotheses: " + ", ".join(parts)


def h2_worse_on_both(e_rec) -> str | None:
    """The policy that errs more on both kinds of fact when H2's same-sign arm held: e_rec =
    Err_rec(masking) − Err_rec(summarization) > 0 means masking (its range excludes zero then)."""
    x = None if not e_rec else e_rec.get("point")
    if x is None or not np.isfinite(x) or x == 0:
        return None
    return "L2" if x > 0 else "L3"


def title_h2(verdict, arms=None, e_rec=None, pending: bool = False) -> str:
    """P6. arms: H2's rule arms (hypotheses.json); e_rec: {point, lo, hi} of the record-only
    simple effect. A disconfirmation states only what its arm shows (fp4-35k.30): the same-sign
    arm (both simple-effect ranges exclude zero, one direction) names the policy that errs more on
    both kinds of fact; the small-interaction arm alone shows only that the crossover is smaller
    than predicted, not that the policies fail on the same kinds of facts."""
    arms = arms or {}
    if verdict == "supported":
        return "H2: masking and summarization fail on different kinds of facts"
    if verdict == "partial":
        return "H2: masking and summarization fail on partly different kinds of facts"
    if verdict == "disconfirmed":
        if arms.get("disconfirm_same_sign"):
            who = h2_worse_on_both(e_rec)
            if who is None:
                return "H2: one policy errs more on both kinds of fact; the errors do not cross"
            other = "L3" if who == "L2" else "L2"
            return (
                f"H2: {_name(who)} errs more than {_name(other)} on both kinds of fact; the "
                f"errors do not cross"
            )
        if arms.get("disconfirm_small_interaction"):
            return "H2: no crossover of the predicted size"
        return "H2: the predicted crossover is disconfirmed"
    if pending:
        return "H2: too early to tell whether the error patterns cross"
    return "H2: the data do not decide whether the error patterns cross"


# --- scorecard ---------------------------------------------------------------------------------


def scorecard_spec(rules: hy.Rules = hy.DEFAULT_RULES) -> list[tuple]:
    """(hypothesis, T1 id, label, zone) of each scorecard row; zone = (side, edge) in the
    contrast's units: the region the hypothesis predicted (PREREG §7)."""
    lo, hi = _pct(rules.h1b_r_lo), _pct(rules.h1b_r_hi)
    return [
        ("H1a", "A2", f"Summarization − Masking (r = {rules.h1a_r:g})", ("below", rules.margin)),
        ("H1b", "A7", f"Policy spread at {lo} − at {hi}", ("above", 0.0)),
        ("H2", "A9", "Crossover size (masking vs summ.)", ("above", rules.h2_partial_min)),
        ("H3a", "B1", "Truncation − Masking: missing writes", ("above", 0.0)),
        ("H3a", "B2", "Summarization − Masking: missing writes", ("above", 0.0)),
        ("H3b", "B3", "Summarization − Truncation: record mix-ups", ("above", 0.0)),
        ("H3b", "B4", "Summarization − Masking: record mix-ups", ("above", 0.0)),
        ("H3b", "B5", "Summarization − Hybrid: record mix-ups", ("above", 0.0)),
        ("H4", "A8", "Hybrid − best single policy", ("above", -rules.h4_shortfall_max)),
    ]


def scorecard_rows(t1: pd.DataFrame, verdicts: dict, rules: hy.Rules = hy.DEFAULT_RULES):
    """Scorecard rows from the T1 table (figures.contrast_table) and {hypothesis: verdict}."""
    t = t1.set_index("id")
    rows = []
    for h, cid, label, zone in scorecard_spec(rules):
        x = t.loc[cid]
        note = x.get("note", "")
        rows.append(
            {
                "hypothesis": h,
                "id": cid,
                "label": label,
                "zone": zone,
                "point": x["point"],
                "lo": x["ci_lo"],
                "hi": x["ci_hi"],
                "verdict": verdicts.get(h),
                "note": "" if pd.isna(note) else str(note),
            }
        )
    return rows


def verdict_map(verdicts) -> dict:
    """{hypothesis: verdict} from any format figures.verdict_rows accepts."""
    v = fg.verdict_rows(verdicts)
    return dict(zip(v["hypothesis"], v["verdict"]))


def verdict_details(verdicts) -> dict:
    """{hypothesis: {reason, arms, numbers}} from the hypotheses.json document (or the list or
    mapping figures.verdict_rows accepts); a field the input lacks is empty."""
    if isinstance(verdicts, dict) and isinstance(verdicts.get("hypotheses"), list):
        rows = verdicts["hypotheses"]
    elif isinstance(verdicts, dict):
        rows = [{"hypothesis": h, **v} for h, v in verdicts.items() if isinstance(v, dict)]
    else:
        rows = list(verdicts or [])
    return {
        r["hypothesis"]: {
            "reason": r.get("reason") or "",
            "arms": dict(r.get("arms") or {}),
            "numbers": dict(r.get("numbers") or {}),
        }
        for r in rows
    }


def h2_effects(detail: dict) -> dict:
    """H2's simple effects {e_rec, e_dia: {point, lo, hi}} from its hypotheses.json numbers, or {}
    when either is missing or not run."""
    nums = (detail or {}).get("numbers") or {}
    out = {}
    for k in ("e_rec", "e_dia"):
        x, ci = nums.get(k), nums.get(f"{k} 95% CI")
        if not isinstance(x, (int, float)) or not isinstance(ci, (list, tuple)) or len(ci) != 2:
            return {}
        out[k] = {"point": x, "lo": ci[0], "hi": ci[1]}
    return out


# --- drawing -----------------------------------------------------------------------------------


@contextmanager
def _style():
    with matplotlib.rc_context(RC):
        yield


def _interval(ax, y, row, color, marker, size=9, vertical=False):
    """Dot = estimate, thick bar = middle 50%, thin line = 95% range."""
    seg = (lambda a, b: ([y, y], [a, b])) if vertical else (lambda a, b: ([a, b], [y, y]))
    ax.plot(*seg(row["lo"] * 100, row["hi"] * 100), color=color, lw=1.4, solid_capstyle="butt")
    if "lo50" in row:
        ax.plot(
            *seg(row["lo50"] * 100, row["hi50"] * 100),
            color=color,
            lw=5,
            alpha=0.55,
            solid_capstyle="butt",
        )
    xy = (y, row["point"] * 100) if vertical else (row["point"] * 100, y)
    ax.plot(*xy, marker, color=color, ms=size, mec="white", mew=1)


_LABEL_BOX = {"boxstyle": "square,pad=0.15", "fc": "white", "ec": "none"}


def _footnote(fig, text, y=-0.04):
    fig.text(0.01, y, text, fontsize=8.5, color=MUTED, ha="left", va="top")


def _suptitle(fig, text, y=1.02):
    fig.suptitle(text, x=0.01, y=y, ha="left", fontweight="bold", fontsize=12)


def _range(values, pad, include=()):
    v = np.asarray([x for x in [*values, *include] if np.isfinite(x)], dtype=float)
    return float(v.min() - pad), float(v.max() + pad)


def draw_loss(est, l0_acc, title, note, out_dir, name="P1_loss_vs_full"):
    with _style():
        fig = Figure(figsize=(7.5, 3.4))
        ax = fig.add_subplot()
        pols = list(est["policy"])[::-1]
        lo, hi = _range(est[["lo", "hi"]].to_numpy().ravel() * 100, 3, include=(0,))
        lo -= 3  # room for the value labels
        for i, p in enumerate(pols):
            row = est[est["policy"] == p].iloc[0]
            _interval(ax, i, row, COLORS[p], MARKERS[p])
            ax.text(
                row["lo"] * 100 - 0.6,
                i,
                f"{row['point'] * 100:+.1f}",
                va="center",
                ha="right",
                fontsize=10,
                color="#333333",
            )
        ax.axvline(0, color=COLORS["L0"], lw=1.2, ls="--")
        ax.text(
            0,
            len(pols) - 0.45,
            f"Full history\n({l0_acc * 100:.1f}%)",
            ha="center",
            fontsize=9,
            color=COLORS["L0"],
            bbox=_LABEL_BOX,
        )
        ax.set_yticks(range(len(pols)), [SHORT[p] for p in pols])
        ax.set_ylim(-0.6, len(pols) + 0.1)
        ax.set_xlim(lo, hi + 2)
        ax.set_xlabel(f"Change in accuracy vs full history (percentage points; {fg.EPISODE_W})")
        ax.set_title(title)
        _footnote(
            fig,
            f"{EXPLORATORY} Dot = measured change. Thick bar = middle 50% of likely "
            f"values, thin line = 95% range (paired bootstrap over tasks).\n"
            f"{ACC_WEIGHT} {note}",
        )
        fg.save_figure(fig, out_dir, name, tight=True)
    est.assign(analysis="exploratory").to_csv(Path(out_dir) / f"{name}.csv", index=False)


_LABEL_AT = {
    "L0": (9, 6, "left"),
    "L1": (10, -16, "left"),
    "L2": (-10, -16, "right"),
    "L3": (-10, 8, "right"),
    "L4": (10, 8, "left"),
}


def draw_cost(acc, tps, title, note, rs, out_dir, name="P2_cost_map"):
    with _style():
        fig = Figure(figsize=(7.5, 4.2))
        ax = fig.add_subplot()
        x_lo, x_hi = _range(tps[["point", "lo", "hi"]].to_numpy().ravel() / 1e3, 10)
        for p in tps["policy"]:
            a, t = acc[acc["policy"] == p].iloc[0], tps[tps["policy"] == p].iloc[0]
            tx = np.clip([t["lo"] / 1e3, t["hi"] / 1e3], x_lo, x_hi)
            ax.plot(tx, [a["point"] * 100] * 2, color=COLORS[p], lw=1, alpha=0.45)
            ax.plot(
                [t["point"] / 1e3] * 2,
                [a["lo"] * 100, a["hi"] * 100],
                color=COLORS[p],
                lw=1,
                alpha=0.45,
            )
            ax.plot(
                t["point"] / 1e3,
                a["point"] * 100,
                MARKERS[p],
                color=COLORS[p],
                ms=11,
                mec="white",
                mew=1.2,
            )
            dx, dy, ha = _LABEL_AT[p]
            ax.annotate(
                SHORT[p],
                (t["point"] / 1e3, a["point"] * 100),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=10,
                color=INK,
                fontweight="bold",
                ha=ha,
                bbox=_LABEL_BOX,
                zorder=5,
            )
        ax.set_xlim(x_lo, x_hi)
        ax.set_xlabel("Tokens per solved task (thousands)  ← cheaper")
        ax.set_ylabel(f"Accuracy (%, {fg.EPISODE_W})  ↑ better")
        ax.set_title(title)
        _footnote(
            fig,
            f"Descriptive (PREREG §5.4): levels with unadjusted 95% ranges in each "
            f"direction. Averaged over r = {', '.join(f'{r:g}' for r in rs)}.\n"
            f"{ACC_WEIGHT} {TPS_WEIGHT} {note}",
        )
        fg.save_figure(fig, out_dir, name, tight=True)
    pd.concat([acc, tps], ignore_index=True).to_csv(Path(out_dir) / f"{name}.csv", index=False)


def draw_by_r(est, title, note, out_dir, name="P3_loss_by_r"):
    rs = sorted(est["r"].unique())
    pols = [p for p in POLICIES if p in set(est["policy"])]
    with _style():
        fig = Figure(figsize=(10.5, 3.3))
        axes = fig.subplots(1, len(pols), sharey=True, squeeze=False)[0]
        lo, hi = _range(est[["lo", "hi"]].to_numpy().ravel() * 100, 2, include=(0,))
        for ax, p in zip(axes, pols):
            for o in pols:
                if o != p:
                    part = est[est["policy"] == o].sort_values("r")
                    ax.plot(part["r"], part["point"] * 100, color="#CCCCCC", lw=1.2, zorder=1)
            part = est[est["policy"] == p].sort_values("r")
            for _, row in part.iterrows():
                _interval(ax, row["r"], row, COLORS[p], MARKERS[p], size=8, vertical=True)
            ax.plot(part["r"], part["point"] * 100, color=COLORS[p], lw=1.6, zorder=2)
            ax.axhline(0, color=COLORS["L0"], ls="--", lw=1)
            ax.set_xticks(rs, [_pct(r) for r in rs])
            ax.set_xlim(min(rs) - 0.1, max(rs) + 0.1)
            ax.set_ylim(lo, hi)
            ax.set_title(SHORT[p], fontsize=11)
        axes[0].set_ylabel("Change vs full history (points)")
        fig.text(0.5, -0.03, "Memory kept after compaction (r)", fontsize=10.5, ha="center")
        _suptitle(fig, title, y=1.06)
        _footnote(
            fig,
            f"{EXPLORATORY} Grey lines = the other three policies. Bars = 50% and "
            f"95% ranges; per-setting ranges are wider than pooled ones.\n"
            f"{ACC_WEIGHT} {note}",
            y=-0.1,
        )
        fg.save_figure(fig, out_dir, name, tight=True)
    est.assign(analysis="exploratory").to_csv(Path(out_dir) / f"{name}.csv", index=False)


SEGMENTS = (
    ("correct", "Done right", "#DDDDDD"),
    ("wrong_argument", "Wrong details", "#E69F00"),
    ("missing", "Never done", "#333333"),
)


def draw_failures(mix, tasks, title, note, out_dir, name="P4_failure_mix"):
    scopes = list(dict.fromkeys(mix["scope"]))
    with _style():
        fig = Figure(figsize=(10, 3.4))
        axes = fig.subplots(1, len(scopes), sharey=True, squeeze=False)[0]
        for ax, dom in zip(axes, scopes):
            part = mix[mix["scope"] == dom].set_index("policy")
            pols = [p for p in ALL if p in part.index][::-1]
            for i, p in enumerate(pols):
                left = 0.0
                for col, _, color in SEGMENTS:
                    v = part.loc[p, col] * 100
                    ax.barh(i, v, left=left, color=color, edgecolor="white", height=0.7)
                    if v > 7:
                        ax.text(
                            left + v / 2,
                            i,
                            f"{v:.0f}",
                            ha="center",
                            va="center",
                            fontsize=9,
                            color="white" if color == "#333333" else "#222222",
                        )
                    left += v
            ax.set_yticks(range(len(pols)), [SHORT[p] for p in pols])
            ax.set_title(f"{dom.capitalize()} ({tasks.get(dom, 0)} tasks)", fontsize=11)
            ax.set_xlim(0, 100)
            ax.set_xlabel("% of required database changes")
        fig.legend(
            handles=[Patch(color=c, label=lab) for _, lab, c in SEGMENTS],
            loc="lower center",
            bbox_to_anchor=(0.5, -0.17),
            ncol=3,
            frameon=False,
        )
        _suptitle(fig, title, y=1.04)
        _footnote(
            fig,
            f"Descriptive: shares of required database changes, no verdict. "
            f"Averaged over every kept fraction r.\n{MIX_WEIGHT} {note}",
            y=-0.2,
        )
        fg.save_figure(fig, out_dir, name, tight=True)
    mix.to_csv(Path(out_dir) / f"{name}.csv", index=False)


VERDICT_RULE = (
    "Verdicts follow PREREG §7, not the dot and range alone: Holm-adjusted p within "
    "family A and RQ3, the margin tests E1/E2, the cost arms of H1a and H4, and "
    "the precondition (H1a, H4 inconclusive if it fails)."
)


def _cost_line(ratios, rules):
    if not ratios:
        return ""
    bits = []
    if "rho" in ratios:
        bits.append(
            f"masking ≥{_pct(1 - rules.h1a_cost_max)} cheaper than summarization "
            f"(ratio {ratios['rho']:.2f}, needed ≤ {rules.h1a_cost_max:.2f})"
        )
    if "rho4" in ratios:
        bits.append(
            f"hybrid ≥{_pct(1 - rules.h4_cost_max)} cheaper than the best single "
            f"policy (ratio {ratios['rho4']:.2f}, needed ≤ {rules.h4_cost_max:.2f})"
        )
    return "Cost arms: " + "; ".join(bits) + ".\n"


def draw_scorecard(
    rows, title, note, ratios, out_dir, rules=hy.DEFAULT_RULES, name="P5_hypotheses"
):
    n = len(rows)
    vals = [x * 100 for r in rows for x in (r["lo"], r["hi"], r["zone"][1])]
    x_lo, x_hi = _range(vals, 3)
    with _style():
        fig = Figure(figsize=(12.5, 4.6))
        ax = fig.add_axes((0.36, 0.12, 0.34, 0.78))
        ax.set_xlim(x_lo, x_hi)
        ax.set_ylim(-0.7, n - 0.3)
        row_tf = blended_transform_factory(fig.transFigure, ax.transData)

        def row_text(x, y, text, **kw):
            fig.text(x, y, text, transform=row_tf, **kw)

        for i, r in enumerate(rows):
            y = n - 1 - i
            side, edge = r["zone"][0], r["zone"][1] * 100
            x0, x1 = (edge, x_hi) if side == "above" else (x_lo, edge)
            ax.add_patch(Rectangle((x0, y - 0.42), x1 - x0, 0.84, color=ZONE, alpha=0.10, lw=0))
            ax.plot([edge, edge], [y - 0.42, y + 0.42], color=ZONE, ls="--", lw=1.1)
            fy = y
            row_text(0.01, fy, r["hypothesis"], fontsize=10.5, fontweight="bold", va="center")
            row_text(0.055, fy, r["label"], fontsize=9.5, va="center")
            if np.isfinite(r["point"]):
                ax.plot([r["lo"] * 100, r["hi"] * 100], [y, y], color="#222222", lw=1.6)
                ax.plot(r["point"] * 100, y, "o", color="#222222", ms=7)
                shown = f"{r['point'] * 100:+.1f} [{r['lo'] * 100:+.1f}, {r['hi'] * 100:+.1f}]"
            else:
                shown = r["note"] or "not run"
            row_text(0.72, fy, shown, fontsize=9, va="center", family="monospace")
            sym, word, color = VERDICT_MARK.get(r["verdict"], ("", "", MUTED))
            row_text(
                0.865,
                fy,
                f"{sym} {word}",
                fontsize=9.5,
                va="center",
                color=color,
                fontweight="bold",
            )
        ax.axvline(0, color="#888888", lw=1)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_xlabel("Difference (percentage points); green zone = what the hypothesis predicted")
        fig.text(0.01, 0.97, title, fontsize=12, fontweight="bold")
        fig.text(0.72, 0.92, "estimate [95% range]", fontsize=8.5, color=MUTED)
        fig.text(0.865, 0.92, "verdict", fontsize=8.5, color=MUTED)
        fig.text(
            0.01,
            -0.02,
            f"{_cost_line(ratios, rules)}{VERDICT_RULE}\n{SCORE_WEIGHT} {note}",
            fontsize=8.5,
            color=MUTED,
            va="top",
            linespacing=1.5,
        )
        fg.save_figure(fig, out_dir, name, tight=True)
    table = pd.DataFrame(
        [
            {
                **{k: v for k, v in r.items() if k != "zone"},
                "zone_side": r["zone"][0],
                "zone_edge": r["zone"][1],
            }
            for r in rows
        ]
    )
    table.to_csv(Path(out_dir) / f"{name}.csv", index=False)


def draw_h2(
    strata, inter, verdict, title, note, out_dir, rules=hy.DEFAULT_RULES, name="P6_h2_crossover"
):
    xs, labels = [0, 1], ["Said by\ncustomer", "Only in\ndatabase"]
    order = ("dialogue", "record-only")
    edge = rules.h2_partial_min * 100
    with _style():
        fig = Figure(figsize=(10.5, 3.3))
        p1, p2, p3 = fig.subplots(1, 3, gridspec_kw={"width_ratios": [1, 1.2, 0.9]})
        p1.plot(xs, [30, 50], color=COLORS["L2"], lw=2, ls="--", marker=MARKERS["L2"])
        p1.plot(xs, [50, 30], color=COLORS["L3"], lw=2, ls="--", marker=MARKERS["L3"])
        p1.text(1.05, 50, "Masking", color=INK, va="center", fontweight="bold")
        p1.text(1.05, 30, "Summ.", color=INK, va="center", fontweight="bold")
        p1.set_title("1. We predicted: lines cross", fontsize=10.5)
        p1.set_yticks([])
        p1.set_ylim(22, 58)
        p1.set_ylabel("Error rate (sketch)")
        for p, off in (("L2", -0.04), ("L3", 0.04)):
            s = strata[strata["policy"] == p].set_index("stratum").reindex(order)
            y = s["point"].to_numpy() * 100
            p2.plot([x + off for x in xs], y, color=COLORS[p], lw=2, marker=MARKERS[p], ms=8)
            for x, a, b in zip(xs, s["ci_lo"] * 100, s["ci_hi"] * 100):
                p2.plot([x + off] * 2, [a, b], color=COLORS[p], lw=1.2, alpha=0.6)
            p2.text(1.14, y[1], SHORT[p], color=INK, va="center", fontweight="bold", fontsize=9.5)
        p2.set_title("2. We found", fontsize=10.5)
        p2.set_ylabel("Error rate (%)")
        for a in (p1, p2):
            a.set_xticks(xs, labels)
            a.set_xlim(-0.3, 1.6)
        lo, hi = _range([inter["lo"] * 100, inter["hi"] * 100, edge, 0], 3)
        p3.add_patch(Rectangle((edge, -0.5), hi - edge, 1, color=ZONE, alpha=0.1, lw=0))
        p3.axvline(edge, color=ZONE, ls="--", lw=1)
        if np.isfinite(inter["point"]):
            p3.plot([inter["lo"] * 100, inter["hi"] * 100], [0, 0], color="#222222", lw=1.6)
            p3.plot(inter["point"] * 100, 0, "o", color="#222222", ms=8)
        p3.axvline(0, color="#888888", lw=1)
        p3.set_xlim(lo, hi)
        p3.set_ylim(-0.5, 0.5)
        p3.set_yticks([])
        p3.spines["left"].set_visible(False)
        sym, word, color = VERDICT_MARK.get(verdict, ("", "Not decided", MUTED))
        p3.set_title(f"3. Crossover size: {sym} {word}", fontsize=10.5, color=color)
        p3.set_xlabel(f"points (predicted ≥ {edge:g})")
        _suptitle(fig, title, y=1.06)
        _footnote(
            fig,
            f"Error rate = share of high-information values in required writes that "
            f"were wrong or never written, summed over values ({fg.LEAF_W}), r-pooled. "
            f"Bars = 95% "
            f"ranges. {note}",
            y=-0.06,
        )
        fg.save_figure(fig, out_dir, name, tight=True)
    strata.to_csv(Path(out_dir) / f"{name}.csv", index=False)


# --- everything --------------------------------------------------------------------------------

# --- PREREG §8.4 framing and the recovery-cost facts (fp4-35k.5) --------------------------------

# key: (episodes.csv column, the T20 metric with the same estimate, or None)
RECOVERY = {
    "relookups": ("n_relookups", "relookups"),
    "relookups_prev_hidden": ("n_relookups_prev_hidden", "relookups_prev_hidden"),
    "calls": ("n_model_calls", None),
}


def recovery_costs(df: pd.DataFrame, W: stats.BootWeights) -> dict:
    """Per-episode levels of what recovering compacted state costs, for L0 and L1-L4 pooled
    over r ({key: {"L0": {point, lo, hi}, "L1-L4": {...}}}). Re-lookups and hidden re-lookups
    are T20's rows (descriptives.py, same estimator, frame and W); agent calls per episode are the
    same estimator on n_model_calls (the count T12 sums). Descriptive (PREREG §5.4): no verdict,
    unadjusted ranges. A measure whose column is absent is left out, never invented."""
    d = _frame(df, W)
    rs = fg.r_values(d)
    if not rs:
        return {}
    comp = [C(p, rs) for p in POLICIES]
    out = {}
    for key, (col, _) in RECOVERY.items():
        if col not in d.columns:
            continue
        rows = {}
        for lab, conds in (("L0", [C("L0")]), (ds.COMPACTED, comp)):
            try:  # as T20: a condition set that is not paired is left out
                stats.check_paired(d, conds)
            except stats.PairingError:
                continue
            b = ds.pooled(d, col, None, conds, W)
            lo, hi = b.ci(stats.DEFAULT_ALPHA)
            rows[lab] = {"point": b.point, "lo": lo, "hi": hi}
        if rows:
            out[key] = rows
    return out


def framing_facts(res: dict | None) -> dict:
    """PREREG §8.4 [U12]: the framing T15 chose (secondary.refetch_table, all-tasks row) with the
    share and threshold it rests on. "undetermined" when the share was not computed."""
    out = {
        "framing": "undetermined",
        "share": None,
        "lo": None,
        "hi": None,
        "threshold": sec.DEPENDENCE_SHARE_MIN,
        "seeds": "",
    }
    rf = (res or {}).get("refetch")
    top = None if rf is None else rf[rf["scope"] == "all"]
    if top is None or top.empty:
        return out
    row = top.iloc[0]
    point = row.get("point")
    out.update(
        share=point,
        lo=row.get("ci_lo"),
        hi=row.get("ci_hi"),
        threshold=row.get("threshold", sec.DEPENDENCE_SHARE_MIN),
        seeds=row["seeds"] if isinstance(row.get("seeds"), str) else "",
        framing=sec.framing(None if pd.isna(point) else float(point)),
    )
    return _clean(out)


def add_framing(facts: dict, res: dict | None) -> None:
    """facts["framing"] from the PREREG §8 results (secondary.run); the report's title, cover and
    key findings follow it."""
    facts["framing"] = framing_facts(res)


def _rows_dict(est) -> dict:
    return {
        r["policy"]: {"point": r["point"], "lo": r["lo"], "hi": r["hi"]} for _, r in est.iterrows()
    }


def make_all(
    df: pd.DataFrame,
    W: stats.BootWeights,
    out_dir,
    t1: pd.DataFrame | None = None,
    verdicts=None,
    planned=PLANNED_SEEDS,
    rules: hy.Rules = hy.DEFAULT_RULES,
    variant: str | None = None,
    dropped=(),
) -> dict:
    """Write P1–P4 (always), P5 (needs T1 and verdicts) and P6 (needs leaves and verdicts) to
    out_dir; return the facts the interim report uses (strict-JSON-safe). variant: a label
    added to every figure note and the report (e.g. the sensitivity analysis), None for the
    primary analysis. dropped: seeds excluded as incomplete (named in the notes)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    d = _frame(df, W)
    seeds = sorted(int(s) for s in d["seed"].unique())
    pending = bool(pending_seeds(seeds, planned, dropped))
    note = seed_note(seeds, planned, dropped)
    if variant:
        note = f"{note} {variant.rstrip('.')}."
    rs = fg.r_values(d)
    tasks = {
        dom: int(n)
        for dom, n in d[["domain", "task"]]
        .drop_duplicates()["domain"]
        .value_counts()
        .sort_index()
        .items()
    }
    titles = {}

    loss = vs_full(d, W, "accuracy")
    acc, tps = levels(d, W, "accuracy"), levels(d, W, "tps")
    l0_acc = acc.loc[acc["policy"] == "L0", "point"].item()
    titles["P1"] = exploratory(title_loss(loss))
    draw_loss(loss, l0_acc, titles["P1"], note, out)

    tps_diff = vs_full(d, W, "tps")
    titles["P2"] = exploratory(title_cost(loss, tps_diff))
    draw_cost(acc, tps, titles["P2"], note, rs, out)

    by_r = vs_full(d, W, "accuracy", by_r=True)
    titles["P3"] = exploratory(title_by_r(by_r))
    draw_by_r(by_r, titles["P3"], note, out)

    mix = failure_mix(d, W)
    d_missing, d_wrong = vs_full(d, W, "missing_share"), vs_full(d, W, "wrong_argument_share")
    titles["P4"] = exploratory(title_failures(d_missing, d_wrong))
    draw_failures(mix, tasks, titles["P4"], note, out)

    facts = {
        "seeds": seeds,
        "planned_seeds": list(planned),
        "seed_note": note,
        "variant": variant,
        "dropped_seeds": sorted(int(s) for s in dropped),
        "n_episodes": len(d),
        "tasks": tasks,
        "rs": list(rs),
        "l0_accuracy": l0_acc,
        "loss": _rows_dict(loss),
        "accuracy": _by_policy(acc),
        "tps": _by_policy(tps),
        "tps_diff": _rows_dict(tps_diff),
        "by_r_narrows": narrows(by_r),
        "by_r_separates": separates(by_r),
        "by_r_close": close_settings(by_r),
        "by_r": by_r.to_dict("records"),
        "missing_diff": _rows_dict(d_missing),
        "wrong_diff": _rows_dict(d_wrong),
        "mix": mix.to_dict("records"),
        "multi_write_l0": multi_write_l0(d),
        "cost_ratios": {},
        "recovery": recovery_costs(d, W),
    }

    if t1 is not None:
        facts["contrasts"] = {
            r["id"]: {"point": r["point"], "lo": r["ci_lo"], "hi": r["ci_hi"]}
            for _, r in t1.iterrows()
        }
    if verdicts is not None and t1 is not None:
        vmap = verdict_map(verdicts)
        detail = verdict_details(verdicts)
        doc = verdicts if isinstance(verdicts, dict) else {}
        ratios = {
            k: doc["contrasts"][k]["point"]
            for k in ("rho", "rho4")
            if (doc.get("contrasts") or {}).get(k)
        }
        rows = scorecard_rows(t1, vmap, rules)
        titles["P5"] = title_scorecard(vmap, pending)
        draw_scorecard(rows, titles["P5"], note, ratios, out, rules)
        facts.update(verdicts=vmap, scorecard=rows, cost_ratios=ratios, verdict_detail=detail)
        if {"n_wrong_rec", "n_wrong_dia"} <= set(d.columns):
            strata = pd.concat(
                [
                    fg.condition_estimates(
                        d, W, f"error_{suf}", conds=[C("L2", rs), C("L3", rs)], scopes=("all",)
                    ).assign(stratum=label)
                    for suf, label in fg.STRATA.items()
                ],
                ignore_index=True,
            )
            a9 = t1.set_index("id").loc["A9"]
            inter = {"point": a9["point"], "lo": a9["ci_lo"], "hi": a9["ci_hi"]}
            verdict = vmap.get("H2", "inconclusive")
            effects = h2_effects(detail.get("H2"))
            titles["P6"] = title_h2(
                verdict, (detail.get("H2") or {}).get("arms"), effects.get("e_rec"), pending
            )
            draw_h2(strata, inter, verdict, titles["P6"], note, out, rules)
            facts["h2"] = {
                "verdict": verdict,
                "I": inter,
                **effects,
                "strata": strata[["policy", "stratum", "point", "ci_lo", "ci_hi"]].to_dict(
                    "records"
                ),
            }
    facts["titles"] = titles
    return _clean(facts)
