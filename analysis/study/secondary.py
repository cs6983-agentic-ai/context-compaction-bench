"""PREREG §8 secondary and sensitivity analyses that carry no verdict: items 1, 2, 4 and 5.

    §8 item 1  H2 matched-only: "leaves of missing writes dropped (spec §6.10)".
    §8 item 2  H2 own-trace label: "each policy's own per-episode label instead of the L0-run
               label".
    §8 item 4  Re-fetch framing [U12]: "if, in sweep L0 episodes, fewer than 5% of
               high-information gold-write leaves are in the dependence subset (last visible
               > 4k tokens before the write), the study is reported as one about the cost of
               recovering compacted state rather than about lost memory (FP2 §2.7)".
    §8 item 5  Dependence subset: "all accuracy contrasts restricted to it".
(Item 3, per r and per domain, is applied to the contrasts here: every row is given for all
tasks and per domain, and every r-pooled contrast also at each r, PREREG §4.4. Item 6 is
gee.py, item 7 has no excluded write yet, item 8 is the --keep-a2 run of the whole pipeline,
which writes these tables too.)

Machinery as everywhere else (PREREG §4): the shared bootstrap W (paired, task-clustered,
domain-stratified), percentile 95% CIs, two-sided p from stats.p_two_sided, best/worst
re-selected inside every replicate, and each contrast on the seeds in which all of its
conditions are complete (U15). Exclusions and the whole-seed rule are applied before this
module sees the table (python -m analysis.study), so both variants (A2 applied / kept) get the
same analyses on their own episodes. No verdict, no Holm family: §8 says "no verdicts" and
§5.4 reports what is not in a Holm family with unadjusted p; every row says so.

Readings chosen where PREREG §8 is not explicit:
 1. Items 1 and 2 report the H2 statistics of §7.3: e_rec = Err_rec(L2) − Err_rec(L3),
    e_dia = Err_dia(L3) − Err_dia(L2) and I = (e_rec + e_dia)/2, stratum error rates as
    ratios of sums over high-information, non-derived leaves (§3, §11 rule 7). Item 1 keeps the
    L0-run label and drops the leaves of missing writes (wrong = not right_matched). Item 2
    keeps primary scoring and swaps the label for the run's own one (episodes.csv
    n_rec_own … wrong_dia_own). The primary row (L0-run label, primary scoring: episodes.csv
    n_rec … wrong_dia, as hypotheses.json) is shown beside them as the reference.
 2. Item 4's share is a ratio of sums over the L0 episodes of the analysed seeds:
    Σ high-information, non-derived gold-write leaves with dependence_l0 ÷ Σ high-information,
    non-derived gold-write leaves (derived by the L0-run label, provenance_l0): PREREG §3 drops
    derived leaves from leaf metrics, so the share follows the same rule.
    The framing rule reads the point estimate (§8 states no CI condition; like U10, a check, not
    a claim); its 95% CI is reported. Per-domain shares are descriptive. The pilot value (an
    "early warning only") is not part of the sweep data and is not computed here.
 3. Item 5 restricts to the dependence subset as FP2 §2.5 defines it, "writes whose value was
    last visible more than 4k tokens earlier in the L0 run": a gold write is in it if any of
    its high-information leaves has dependence_l0 (= gold_writes.csv dependence_l0). The
    per-episode accuracy restricted to it is (correct dependence writes) ÷ (dependence writes)
    and a condition's accuracy is its mean over the episodes that have ≥ 1 dependence write
    (episodes without one contribute nothing; the subset is fixed by the L0 run, so it is the
    same for every condition of a (task, seed)). "All accuracy contrasts" = every contrast of
    §5–§6 on accuracy: A1–A8, the margin statistics E1 and E2 (one-sided margin p and TOST p,
    unadjusted) and the precondition contrast Π1; A8 is also given at each r (§4.4).

Outputs (write_tables): tables/T14_h2_sensitivity, T15_refetch_framing, T16_dependence_subset
(.csv raw numbers, .tex, .md in pp); macros (numbers.tex) for the all-tasks rows; the report
page rows (report_facts). An analysis whose columns are absent (no leaves.csv, CSVs from an
older evaluator) is skipped with a printed reason, and its macros are \\NA.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from analysis.study import figures as fg
from analysis.study import stats

C = stats.Cond
SINGLES = ("L1", "L2", "L3")
DEPENDENCE_SHARE_MIN = 0.05          # PREREG §8 item 4 [U12]
NO_VERDICT = "no verdict; unadjusted p (PREREG §8, §5.4)"

# leaves.csv columns (docs/evaluation-csv.md) the leaf-based analyses read
LEAF_COLUMNS = ("episode_id", "gold_index", "write_label", "matched", "right_matched",
                "low_info", "provenance_l0", "dependence_l0")
# per-episode columns added by prepare()
MATCHED = ("wrong_rec_matched", "n_rec_matched", "wrong_dia_matched", "n_dia_matched")
REFETCH = ("n_dep_leaves", "n_hi_leaves")
DEPENDENCE = ("acc_dep", "has_dep", "n_dep_writes")

# (key, item, label, kind, (wrong_rec, n_rec, wrong_dia, n_dia))
H2_VARIANTS = (
    ("primary", "7.3", "reference: L0-run label, primary scoring (= e_rec, e_dia, I/A9)",
     "primary (reference)", ("wrong_rec", "n_rec", "wrong_dia", "n_dia")),
    ("matched_only", "8.1", "matched-only: L0-run label, leaves of missing writes dropped",
     "sensitivity", MATCHED),
    ("own_trace", "8.2", "own-trace label: each policy's own label, primary scoring",
     "sensitivity", ("wrong_rec_own", "n_rec_own", "wrong_dia_own", "n_dia_own")),
)
H2_STATS = ("e_rec", "e_dia", "I")


# --- per-episode columns -------------------------------------------------------------------------

def _bool(s: pd.Series) -> pd.Series:
    """True / False / NA (empty cell) from a CSV column read by pandas."""
    if s.dtype == bool:
        return s.astype("boolean")
    words = {"true": True, "1": True, "1.0": True, "false": False, "0": False, "0.0": False}
    out = []
    for v in s:
        if v is None or v is pd.NA or (isinstance(v, float) and np.isnan(v)):
            out.append(pd.NA)
        elif str(v).strip().lower() in words:
            out.append(words[str(v).strip().lower()])
        else:
            raise ValueError(f"column {s.name!r} has non-boolean values")
    return pd.Series(out, index=s.index, dtype="boolean", name=s.name)


def _per_episode(df: pd.DataFrame, counts: pd.Series) -> np.ndarray:
    return df["episode_id"].map(counts).fillna(0).to_numpy()


def prepare(df: pd.DataFrame, leaves: pd.DataFrame | None) -> tuple[pd.DataFrame, dict]:
    """df (figures.prepare output, after exclusions and the whole-seed rule) plus the
    per-episode columns the leaf-based analyses need; and {analysis: reason} for the analyses
    that cannot run. Leaves of episodes not in df are ignored.

    Added: wrong/n_{rec,dia}_matched (high-information matched leaves by L0-run stratum, wrong =
    not right_matched); n_hi_leaves, n_dep_leaves (high-information leaves that are not
    derived by the L0-run label, and those with dependence_l0); n_dep_writes (gold writes
    with a high-information dependence leaf), acc_dep (correct ones ÷ n_dep_writes, 0 if
    none) and has_dep (n_dep_writes > 0)."""
    out = df.copy()
    skipped = {}
    own = H2_VARIANTS[2][4]
    if any(c not in out.columns for c in own):
        skipped["own_trace"] = f"episodes.csv lacks {', '.join(c for c in own if c not in out)}"
    if any(c not in out.columns for c in H2_VARIANTS[0][4]):
        skipped["primary"] = "episodes.csv lacks n_rec, wrong_rec, n_dia, wrong_dia"
    if leaves is None:
        for k in ("matched_only", "refetch", "dependence"):
            skipped[k] = "no eval/leaves.csv"
        return out, skipped
    absent = [c for c in LEAF_COLUMNS if c not in leaves.columns]
    if absent:
        for k in ("matched_only", "refetch", "dependence"):
            skipped[k] = f"leaves.csv lacks {', '.join(absent)}"
        return out, skipped

    lv = leaves[list(LEAF_COLUMNS)].copy()
    lv = lv[lv["episode_id"].isin(set(out["episode_id"]))]
    for c in ("matched", "right_matched", "low_info", "dependence_l0"):
        lv[c] = _bool(lv[c])
    if lv["low_info"].isna().any() or lv["matched"].isna().any():
        raise ValueError("leaves.csv: low_info and matched must be True or False on every row")
    hi = lv[~lv["low_info"].astype(bool)]
    dep = hi["dependence_l0"].fillna(False).astype(bool)   # empty: no L0 run, not in the subset

    # §8 item 1: matched writes only; the L0-run strata as in figures.prepare / run_eval
    m = hi[hi["matched"].astype(bool)]
    if m["right_matched"].isna().any():
        raise ValueError("leaves.csv: right_matched is empty on a matched leaf")
    for suf, label in fg.STRATA.items():
        part = m[m["provenance_l0"] == label]
        out[f"n_{suf}_matched"] = _per_episode(out, part.groupby("episode_id").size()).astype(int)
        wrong = (~part["right_matched"].astype(bool)).groupby(part["episode_id"]).sum()
        out[f"wrong_{suf}_matched"] = _per_episode(out, wrong).astype(int)

    # §8 item 4: high-information gold-write leaves, and those in the dependence subset
    # (not derived, PREREG §3; derived by the L0-run label as in the H2 strata)
    nd = (hi["provenance_l0"] != "derived").to_numpy()
    out["n_hi_leaves"] = _per_episode(out, hi[nd].groupby("episode_id").size()).astype(int)
    out["n_dep_leaves"] = _per_episode(out, dep[nd].groupby(hi["episode_id"][nd]).sum()) \
        .astype(int)

    # §8 item 5: gold writes with a high-information dependence leaf (FP2 §2.5)
    w = pd.DataFrame({"episode_id": hi["episode_id"], "gold_index": hi["gold_index"],
                      "dep": dep, "correct": hi["write_label"] == "correct"})
    w = w.groupby(["episode_id", "gold_index"]).agg(dep=("dep", "any"), correct=("correct", "all"))
    w = w[w["dep"]].reset_index()
    n_w = _per_episode(out, w.groupby("episode_id").size()).astype(int)
    n_c = _per_episode(out, w.groupby("episode_id")["correct"].sum()).astype(int)
    out["n_dep_writes"] = n_w
    out["n_dep_correct"] = n_c
    out["has_dep"] = (n_w > 0).astype(int)
    out["acc_dep"] = np.where(n_w > 0, n_c / np.maximum(n_w, 1), 0.0)
    return out, skipped


# --- helpers -------------------------------------------------------------------------------------

def _scopes(df):
    return ["all"] + sorted(df["domain"].unique()) if df["domain"].nunique() > 1 else ["all"]


def _scope(df, W, scope):
    return (df, W) if scope == "all" else (df[df["domain"] == scope], W.subset([scope]))


def _seeded(df, W, conds):
    seeds = stats.complete_seeds(df, conds, W.excluded, W.expected)
    return (None, "") if not seeds else (df[df["seed"].isin(seeds)],
                                          ",".join(str(int(s)) for s in seeds))


def _rows_of(d, conds):
    mask = np.zeros(len(d), dtype=bool)
    for c in conds:
        for r in c.rs:
            rm = d["r"].isna().to_numpy() if r is None else np.isclose(d["r"], r)
            mask |= (d["policy"] == c.policy).to_numpy() & rm
    return d[mask]


def _r_label(r) -> str:
    return "pooled" if isinstance(r, tuple) else f"{r:g}"


def _ci(b, alpha=stats.DEFAULT_ALPHA):
    lo, hi = b.ci(alpha)
    return {"point": b.point, "ci_lo": lo, "ci_hi": hi}


# --- §8 items 1 and 2: H2 sensitivity ------------------------------------------------------------

H2_COLUMNS = ["item", "analysis", "kind", "scope", "r", "statistic", "point", "ci_lo", "ci_hi",
              "p", "seeds", "n_leaves_rec", "n_leaves_dia", "note"]


def h2_table(df: pd.DataFrame, W: stats.BootWeights, variants=None) -> pd.DataFrame:
    """e_rec, e_dia and I (PREREG §7.3) for each H2 variant, all tasks and per domain, r-pooled
    and at each r; L2 vs L3 on the seeds where both are complete. variants: keys of
    H2_VARIANTS to compute (default: those whose columns are in df)."""
    rs = fg.r_values(df)
    rows = []
    for key, item, label, kind, (wr, nr, wd, nd) in H2_VARIANTS:
        if (variants is not None and key not in variants) or \
                any(c not in df.columns for c in (wr, nr, wd, nd)):
            continue
        for scope in _scopes(df):
            sub, Ws = _scope(df, W, scope)
            for r in (rs, *rs):
                conds = [C("L2", r), C("L3", r)]
                base = {"item": item, "analysis": label, "kind": kind, "scope": scope,
                        "r": _r_label(r)}
                d, seeds = _seeded(sub, Ws, conds)
                if d is None:
                    rows += [{**base, "statistic": s, "note": "not run"} for s in H2_STATS]
                    continue
                m_rec, s_rec = stats.boot_means(d, wr, conds, Ws, den=nr)
                m_dia, s_dia = stats.boot_means(d, wd, conds, Ws, den=nd)
                e_rec, e_dia = m_rec - s_rec, s_dia - m_dia
                inter = (e_rec + e_dia) * 0.5
                used = _rows_of(d, conds)
                n = {"n_leaves_rec": int(used[nr].sum()), "n_leaves_dia": int(used[nd].sum())}
                for s, b in zip(H2_STATS, (e_rec, e_dia, inter)):
                    rows.append({**base, "statistic": s, **_ci(b), "p": b.p_two_sided(),
                                 "seeds": seeds, **n, "note": NO_VERDICT})
    return pd.DataFrame(rows, columns=H2_COLUMNS)


# --- §8 item 4: re-fetch framing -----------------------------------------------------------------

REFETCH_COLUMNS = ["item", "scope", "statistic", "point", "ci_lo", "ci_hi", "threshold",
                   "framing", "n_episodes", "n_hi_leaves", "n_dep_leaves", "seeds", "note"]
FRAMING = {True: "cost of recovering compacted state", False: "lost memory"}


def framing(share: float) -> str:
    """§8 item 4 [U12]: the study's framing from the point estimate of the dependence share."""
    if share is None or not np.isfinite(share):
        return "undetermined"
    return FRAMING[bool(share < DEPENDENCE_SHARE_MIN)]


def refetch_table(df: pd.DataFrame, W: stats.BootWeights) -> pd.DataFrame:
    """Share of high-information, non-derived gold-write leaves in the dependence subset,
    sweep L0 episodes (ratio of sums), all tasks (decides the framing) and per domain
    (descriptive)."""
    rows = []
    for scope in _scopes(df):
        sub, Ws = _scope(df, W, scope)
        base = {"item": "8.4", "scope": scope, "statistic": "dependence share, L0",
                "threshold": DEPENDENCE_SHARE_MIN}
        d, seeds = _seeded(sub, Ws, [C("L0")])
        if d is None:
            rows.append({**base, "framing": "", "note": "not run"})
            continue
        b = stats.boot_ratio(d, "n_dep_leaves", "n_hi_leaves", C("L0"), Ws)
        used = _rows_of(d, [C("L0")])
        rows.append({**base, **_ci(b),
                     "framing": framing(b.point) if scope == "all" else "",
                     "n_episodes": len(used), "n_hi_leaves": int(used["n_hi_leaves"].sum()),
                     "n_dep_leaves": int(used["n_dep_leaves"].sum()), "seeds": seeds,
                     "note": "framing rule on the all-tasks point estimate (< 5%)"
                     if scope == "all" else "per domain: descriptive"})
    return pd.DataFrame(rows, columns=REFETCH_COLUMNS)


# --- §8 item 5: accuracy contrasts in the dependence subset --------------------------------------

DEP_COLUMNS = ["item", "id", "contrast", "scope", "r", "test", "point", "ci_lo", "ci_hi", "p",
               "p_tost", "seeds", "n_episodes", "n_dep_writes", "note"]
MARGIN = fg.MARGIN


def _dep_specs(rs):
    """(id, label, r label, test, conds, fn(d, W) -> (Boot, p, p_tost)), T1's accuracy rows
    (figures._contrast_specs) with accuracy restricted to the dependence subset."""
    pooled = tuple(rs)
    lo, mid, hi = rs[0], rs[len(rs) // 2], rs[-1]

    def means(d, W, conds):
        return stats.boot_means(d, "acc_dep", conds, W, den="has_dep")

    def two(b):
        return b, b.p_two_sided(), np.nan

    def diff(a, b):
        return lambda d, W: two(stats.contrast(d, "acc_dep", a, b, W, den="has_dep"))

    four = lambda r: [C(p, r) for p in fg.POLICIES]  # noqa: E731

    def gap_at(r):
        def f(d, W):
            bs = means(d, W, four(r))
            return stats.gap(bs), stats.range_test_p(bs), np.nan
        return f

    def a7(d, W):
        return two(stats.gap(means(d, W, four(lo))) - stats.gap(means(d, W, four(hi))))

    def hybrid_vs_best(r):      # Acc(L4) − Acc(best single), best re-selected per replicate
        def f(d, W):
            bs = means(d, W, four(r))
            return bs[3] - stats.select(bs[:3], "max")[0]
        return f

    def margin(fn):
        def f(d, W):
            b = fn(d, W)
            return b, stats.p_margin_upper(b.dist, MARGIN), stats.tost_p(b.dist, MARGIN)
        return f

    m_test = f"one-sided margin, H0: δ ≥ +{MARGIN * 100:g} pp"
    specs = [(f"A{k}", "L3 - L2", f"{r:g}", "two-sided", [C("L3", r), C("L2", r)],
              diff(C("L3", r), C("L2", r))) for k, r in enumerate(rs, start=1)]
    specs += [(f"A{k}", "gap: max - min of L1-L4", f"{r:g}", "range test", four(r), gap_at(r))
              for k, r in enumerate(rs, start=4)]
    specs += [("A7", f"gap({lo:g}) - gap({hi:g})", f"{lo:g} vs {hi:g}", "two-sided",
               four(lo) + four(hi), a7)]
    specs += [("A8", "L4 - best single of L1-L3", _r_label(r), "two-sided", four(r),
               (lambda fn: lambda d, W: two(fn(d, W)))(hybrid_vs_best(r)))
              for r in (pooled, *rs)]
    specs += [("E1", "L3 - L2 (H1a margin statistic)", f"{mid:g}", m_test,
               [C("L3", mid), C("L2", mid)],
               margin(lambda d, W: stats.contrast(d, "acc_dep", C("L3", mid), C("L2", mid), W,
                                                  den="has_dep"))),
              ("E2", "best single - L4 (H4 shortfall)", "pooled", m_test, four(pooled),
               margin(lambda d, W: -hybrid_vs_best(pooled)(d, W))),
              ("Pi1", "L0 - L1 (precondition contrast)", f"{lo:g}", "two-sided",
               [C("L0"), C("L1", lo)], diff(C("L0"), C("L1", lo)))]
    return specs


def dependence_table(df: pd.DataFrame, W: stats.BootWeights) -> pd.DataFrame:
    """Every accuracy contrast (A1–A8, E1, E2, Π1) with accuracy restricted to the dependence
    subset, all tasks and per domain; each on the seeds where its conditions are complete."""
    rows = []
    specs = _dep_specs(fg.r_values(df))
    for scope in _scopes(df):
        sub, Ws = _scope(df, W, scope)
        for cid, label, r, test, conds, fn in specs:
            base = {"item": "8.5", "id": cid, "contrast": label, "scope": scope, "r": r,
                    "test": test}
            d, seeds = _seeded(sub, Ws, conds)
            if d is None:
                rows.append({**base, "note": "not run"})
                continue
            b, p, p_tost = fn(d, Ws)
            used = _rows_of(d, conds)
            rows.append({**base, **_ci(b), "p": p, "p_tost": p_tost, "seeds": seeds,
                         "n_episodes": int(used["has_dep"].sum()),
                         "n_dep_writes": int(used["n_dep_writes"].sum()), "note": NO_VERDICT})
    return pd.DataFrame(rows, columns=DEP_COLUMNS)


# --- run -----------------------------------------------------------------------------------------

def _pp(x) -> str:
    if pd.isna(x):
        return ""
    s = f"{x * 100:.1f}"
    return "0.0" if s == "-0.0" else s


def _pv(x) -> str:
    return "" if pd.isna(x) else ("<0.001" if x < 0.001 else f"{x:.3f}")


def _ci_text(t):
    return [f"[{_pp(a)}, {_pp(b)}]" if pd.notna(a) else n or ""
            for a, b, n in zip(t["ci_lo"], t["ci_hi"], t["note"])]


def write_tables(tables: dict, out_dir, label: str = "") -> None:
    """T14_h2_sensitivity, T15_refetch_framing, T16_dependence_subset (.csv, .tex, .md)."""
    tail = f" {label.rstrip('.')}." if label else ""
    t = tables.get("h2")
    if t is not None:
        shown = pd.DataFrame({
            "Item": t["item"], "Analysis": t["analysis"], "Scope": t["scope"], "r": t["r"],
            "Statistic": t["statistic"], "Estimate (pp)": t["point"].map(_pp),
            "95% CI (pp)": _ci_text(t), "p (unadj.)": t["p"].map(_pv), "Seeds": t["seeds"]})
        fg.write_table(t, out_dir, "T14_h2_sensitivity", display=shown,
                       caption="H2 sensitivity analyses (PREREG §8 items 1-2; no verdicts): "
                               "e_rec = Err_rec(L2) - Err_rec(L3), e_dia = Err_dia(L3) - "
                               "Err_dia(L2), I = (e_rec + e_dia)/2, high-information non-derived "
                               "leaves, ratios of sums. Paired task-clustered bootstrap, "
                               "percentile 95% CIs, unadjusted p." + tail)
    t = tables.get("refetch")
    if t is not None:
        shown = pd.DataFrame({
            "Scope": t["scope"], "Share (%)": t["point"].map(_pp), "95% CI (%)": _ci_text(t),
            "Leaves": t["n_hi_leaves"], "In subset": t["n_dep_leaves"],
            "Framing": t["framing"], "Seeds": t["seeds"]})
        fg.write_table(t, out_dir, "T15_refetch_framing", display=shown,
                       caption="Re-fetch framing (PREREG §8 item 4, U12): share of "
                               "high-information, non-derived gold-write leaves in the "
                               "dependence subset (last visible > 4k tokens before the "
                               "write) in sweep L0 episodes; below 5% (point estimate, all "
                               "tasks) the study is reported as one about the cost of recovering compacted state."
                               + tail)
    t = tables.get("dependence")
    if t is not None:
        shown = pd.DataFrame({
            "ID": t["id"], "Contrast": t["contrast"], "Scope": t["scope"], "r": t["r"],
            "Estimate (pp)": t["point"].map(_pp), "95% CI (pp)": _ci_text(t),
            "p (unadj.)": t["p"].map(_pv), "Test": t["test"], "Episodes": t["n_episodes"],
            "Writes": t["n_dep_writes"], "Seeds": t["seeds"]})
        fg.write_table(t, out_dir, "T16_dependence_subset", display=shown,
                       caption="Accuracy contrasts restricted to the dependence subset (PREREG "
                               "§8 item 5; no verdicts): gold writes with a high-information "
                               "value last visible > 4k tokens before the write in the L0 run. "
                               "Unadjusted p (margin p one-sided for E1, E2)." + tail)


def compute(df: pd.DataFrame, leaves: pd.DataFrame | None, W: stats.BootWeights) -> dict:
    """Every table that its columns allow: {"h2", "refetch", "dependence": DataFrame or None,
    "skipped": {analysis: reason}}."""
    d, skipped = prepare(df, leaves)
    variants = [k for k, *_ in H2_VARIANTS if k not in skipped]
    out = {"skipped": skipped}
    out["h2"] = h2_table(d, W, variants) if set(variants) - {"primary"} else None
    out["refetch"] = None if "refetch" in skipped else refetch_table(d, W)
    out["dependence"] = None if "dependence" in skipped else dependence_table(d, W)
    return out


def run(df: pd.DataFrame, leaves: pd.DataFrame | None, W: stats.BootWeights, out_dir,
        label: str = "") -> dict:
    """compute() and write the tables (write_tables); prints what is skipped and why."""
    out = compute(df, leaves, W)
    write_tables(out, out_dir, label)
    for k, why in out["skipped"].items():
        print(f"skip PREREG §8 {k}: {why}")
    return out


def status(res: dict) -> dict:
    """{table: {"rows": n, "skipped": {analysis: reason}}} for scope.json."""
    sk = res.get("skipped", {})
    parts = {"T14_h2_sensitivity": ("matched_only", "own_trace"),
             "T15_refetch_framing": ("refetch",), "T16_dependence_subset": ("dependence",)}
    tabs = {"T14_h2_sensitivity": "h2", "T15_refetch_framing": "refetch",
            "T16_dependence_subset": "dependence"}
    return {n: {"rows": 0 if res.get(tabs[n]) is None else len(res[tabs[n]]),
                "skipped": {k: sk[k] for k in parts[n] if k in sk}} for n in parts}


# --- numbers.tex ---------------------------------------------------------------------------------

SECTION = "Secondary analyses (PREREG 8 items 1, 2, 4, 5; no verdicts)"
H2_MACRO = {"matched_only": "HTwoMatched", "own_trace": "HTwoOwn"}
STAT_MACRO = {"e_rec": "ERec", "e_dia": "EDia", "I": "I"}
DOMAINS = ("airline", "retail")


def macros(res: dict | None, rs=None) -> dict:
    """numbers.tex macros for the all-tasks rows (and the per-domain re-fetch shares); the same
    names whatever the data hold, \\NA where an analysis did not run. rs: the r grid of the
    names (default hypotheses.DEFAULT_RULES.rs)."""
    from analysis.study import numbers as nb
    from analysis.study.hypotheses import DEFAULT_RULES
    rs = tuple(DEFAULT_RULES.rs if rs is None else rs)
    res = res or {}
    out: dict = {}

    def find(t, **kw):
        if t is None:
            return None
        m = np.ones(len(t), dtype=bool)
        for k, v in kw.items():
            m &= (t[k].astype(str) == str(v)).to_numpy()
        hit = t[m]
        return None if hit.empty else hit.iloc[0]

    def add(name, value, doc):
        nb._add(out, name, value, doc, SECTION)

    def est(prefix, row, doc, p_doc="unadjusted two-sided p", fmt=nb.pct, tost=False):
        ok = row is not None and row.get("note") != "not run"
        add(prefix + "Point", fmt(row["point"]) if ok else nb.NA, doc)
        add(prefix + "CI", nb.ci(row["ci_lo"], row["ci_hi"], fmt) if ok else nb.NA,
            f"{doc}: 95% CI")
        add(prefix + "Lo", fmt(row["ci_lo"]) if ok else nb.NA, f"{doc}: CI low")
        add(prefix + "Hi", fmt(row["ci_hi"]) if ok else nb.NA, f"{doc}: CI high")
        if p_doc:
            add(prefix + "PRaw", nb.pval(row["p"]) if ok else nb.NA, f"{doc}: {p_doc}")
        if tost:
            add(prefix + "PTost", nb.pval(row["p_tost"]) if ok else nb.NA,
                f"{doc}: TOST p (+-10 pp), unadjusted")
        add(prefix + "Seeds", (", ".join(str(row["seeds"]).split(",")) if ok and
                               isinstance(row["seeds"], str) and row["seeds"] else nb.NA),
            f"{doc}: seeds used")

    h2 = res.get("h2")
    for key, item, label, *_ in H2_VARIANTS[1:]:
        for r in ("pooled", *rs):
            for s in H2_STATS:
                row = find(h2, analysis=label, scope="all", r="pooled" if r == "pooled"
                           else f"{r:g}", statistic=s)
                parts = [H2_MACRO[key], STAT_MACRO[s]] + ([] if r == "pooled" else ["r", r])
                where = "r-pooled" if r == "pooled" else f"r = {r:g}"
                est(nb.macro_name(*parts), row, f"PREREG {item} H2 {label}: {s}, {where}, pp")

    rf = res.get("refetch")
    row = find(rf, scope="all")
    est("RefetchShare", row, "PREREG 8.4: share of high-information non-derived gold-write "
                             "leaves in the dependence subset, sweep L0, %", p_doc=None)
    ok = row is not None and row.get("note") != "not run"
    add("RefetchFraming", row["framing"] if ok else nb.NA,
        "PREREG 8.4 framing: lost memory / cost of recovering compacted state")
    add("RefetchLeaves", nb.count(row["n_hi_leaves"]) if ok else nb.NA,
        "PREREG 8.4: high-information non-derived gold-write leaves, sweep L0")
    add("RefetchDependenceLeaves", nb.count(row["n_dep_leaves"]) if ok else nb.NA,
        "PREREG 8.4: of them in the dependence subset")
    add("RefetchThreshold", nb.pct(DEPENDENCE_SHARE_MIN), "PREREG 8.4 [U12] threshold, %")
    for dom in DOMAINS:
        r_ = find(rf, scope=dom)
        okd = r_ is not None and r_.get("note") != "not run"
        add(nb.macro_name("RefetchShare", dom, "Point"), nb.pct(r_["point"]) if okd else nb.NA,
            f"PREREG 8.4: dependence share, {dom} (descriptive), %")
        add(nb.macro_name("RefetchShare", dom, "CI"),
            nb.ci(r_["ci_lo"], r_["ci_hi"], nb.pct) if okd else nb.NA,
            f"PREREG 8.4: dependence share, {dom}: 95% CI")

    dep = res.get("dependence")
    lo, mid, hi = rs[0], rs[len(rs) // 2], rs[-1]
    keys = [(f"A{k}", f"{r:g}") for k, r in enumerate(rs, start=1)]
    keys += [(f"A{k}", f"{r:g}") for k, r in enumerate(rs, start=4)]
    keys += [("A7", f"{lo:g} vs {hi:g}"), ("A8", "pooled")] + [("A8", f"{r:g}") for r in rs]
    keys += [("E1", f"{mid:g}"), ("E2", "pooled"), ("Pi1", f"{lo:g}")]
    for cid, r in keys:
        row = find(dep, id=cid, scope="all", r=r)
        per_r = cid == "A8" and r != "pooled"
        name = nb.macro_name("Dep", cid, *(["r", float(r)] if per_r else []))
        margin = cid in ("E1", "E2")
        est(name, row, f"PREREG 8.5 {cid} in the dependence subset"
            + (f" at r = {r}" if per_r else "") + ", pp",
            p_doc="one-sided margin p, unadjusted" if margin else
            ("range-test p" if cid in ("A4", "A5", "A6") else "unadjusted two-sided p"),
            tost=margin)
    return out


# --- report page ---------------------------------------------------------------------------------

def report_facts(res: dict | None) -> dict | None:
    """Rows for the report's PREREG §8 page (all tasks; strict-JSON-safe strings), or None."""
    if not res:
        return None
    rows = []

    def pp(row, signed=True):
        if row is None or pd.isna(row["point"]):
            return "n/a", "not run" if row is None else (row.get("note") or "n/a")
        x = row["point"] * 100
        return (f"{x:+.1f}" if signed else f"{x:.1f}%"), \
            f"[{_pp(row['ci_lo'])}, {_pp(row['ci_hi'])}]"

    h2 = res.get("h2")
    if h2 is not None:
        for _, item, label, *_ in H2_VARIANTS:
            part = h2[(h2["analysis"] == label) & (h2["scope"] == "all") & (h2["r"] == "pooled")]
            for s in H2_STATS:
                hit = part[part["statistic"] == s]
                row = None if hit.empty else hit.iloc[0]
                if row is None:
                    continue
                e, c = pp(row)
                rows.append([f"§{item} H2 {label.split(':')[0]}", f"{s}, r-pooled (pp)", e, c,
                             row["seeds"] if isinstance(row["seeds"], str) else ""])
    rf = res.get("refetch")
    if rf is not None:
        for _, row in rf.iterrows():
            e, c = pp(row, signed=False)
            what = "share in dependence subset, L0" + ("" if row["scope"] == "all"
                                                       else f" ({row['scope']})")
            rows.append(["§8.4 Re-fetch framing", what, e, c,
                         row["seeds"] if isinstance(row["seeds"], str) else ""])
        top = rf[rf["scope"] == "all"]
        if not top.empty:
            rows.append(["§8.4 Re-fetch framing", "framing (point < 5%: recovery)",
                         top.iloc[0]["framing"] or "n/a", "", ""])
    dep = res.get("dependence")
    if dep is not None:
        for _, row in dep[dep["scope"] == "all"].iterrows():
            if row["id"] == "A8" and row["r"] != "pooled":
                continue
            e, c = pp(row)
            rows.append(["§8.5 Dependence subset", f"{row['id']} {row['contrast']}, r {row['r']}"
                         " (pp)", e, c, row["seeds"] if isinstance(row["seeds"], str) else ""])
    skipped = res.get("skipped") or {}
    return {"rows": rows, "skipped": [f"{k}: {v}" for k, v in sorted(skipped.items())
                                      if k != "primary"]}
