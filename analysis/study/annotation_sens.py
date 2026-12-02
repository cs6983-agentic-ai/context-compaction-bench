"""Annotation agreement and the D59 sensitivity with the human leaf labels (fp4-35k.47).

Why. PREREG §1 said a category whose κ with the labeler is < 0.8 is hand-labelled in full.
DEVIATIONS D59 (2026-11-27, before any κ existed) replaced that with (1) κ and a 95% bootstrap
CI per category (analysis/annotate kappa), (2) a caveat naming the category, its κ and the
labeler's re-weighted error rate (analysis/annotate kappa --adjudicated: error_rates.csv), and
(3) this sensitivity: the statistics that use the provenance labels are recomputed after dropping
every sampled leaf whose adjudicated human label disagrees with the labeler's on a flagged
category, in every episode, condition and seed. A leaf the humans call `derived` and the labeler
does not is dropped in every variant (it belongs in no H2 stratum and not in the §8 item 4
share). Reported beside the primary result; no verdict, no rule arm.

Input. --human-labels PATH: human_labels.csv written by `python -m analysis.annotate kappa ...
--adjudicated adjudication.csv` (analysis/annotate/annotate.HUMAN_LABEL_COLUMNS). The flagged
categories come from summary.json beside it (flags: label = user/tool/both/derived and
paraphrase); without summary.json every category counts as flagged. kappa.csv and
error_rates.csv beside it feed the \\AnnotationKappa… and \\AnnotationErrorRate… macros.
Leaves join on (domain, task, gold_index, leaf_index), the key of key.csv; the labeler's label
and paraphrase in the file must equal leaves.csv instruction_label / instruction_user_fuzzy on
every joined row (otherwise the file is from another labeler and the sensitivity is skipped).

Variants. "primary" (nothing dropped: must equal hypotheses.json, T14, T15 and F3), "flagged"
(disagreement on any flagged category), one per flagged category when more than one is flagged,
and "any" (disagreement on any category). Each drops the selected sample leaves from leaves.csv
and recounts the label-dependent episode columns (n_rec, wrong_rec, n_dia, wrong_dia, their _own
forms, n_dependence, wrong_dependence) as harness/evaluation/run_eval.py does; the recount of the
full leaves must reproduce episodes.csv first, else the sensitivity is skipped with the reason.

Statistics (shared bootstrap W, so primary and sensitivity are paired), all tasks, r-pooled:
  H2 (§7.3)       e_rec, e_dia and I (= A9; its p Holm-adjusted in family A) from
                  hypotheses.evaluate on the recounted table;
  §8 items 1, 2   H2 matched-only and own-trace (secondary.prepare + secondary.h2_table);
  §8 item 4       the dependence share of the L0 episodes (secondary.refetch_table);
  F3              stratum error rates of L0, L2 and L3 (figures.condition_estimates).
§8 item 6: gee.py fits no provenance term (accuracy, missing, success, confusion only), so there is
nothing to recompute; status() says so. Accuracy, success, tokens, H1, H3 and H4 do not use the
labels.

Outputs: tables/T28_annotation_sensitivity (.csv, .tex, .md); macros AnnotationKappa…,
AnnotationErrorRate…, AnnotationFalseRate…, AnnotationSens… (\\NA when no labels file is
given: then nothing else is written and the analysis is unchanged); scope.json
"annotation_sensitivity".
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.study import figures as fg
from analysis.study import hypotheses as hy
from analysis.study import secondary as sec
from analysis.study import stats

TABLE = "T28_annotation_sensitivity"
SECTION = "Annotation agreement and sensitivity (DEVIATIONS D59; no verdict)"
LABELS = ("user", "tool", "both", "derived")
CATEGORIES = LABELS + ("paraphrase",)
KEY = ["domain", "task", "gold_index", "leaf_index"]
HUMAN_COLUMNS = KEY + [
    "item_id",
    "labeler_label",
    "labeler_paraphrase",
    "human_label",
    "human_paraphrase",
]
# episode columns recounted from leaves.csv (run_eval.py), and fg.prepare's F3 columns
STRATA = {"rec": "record-only", "dia": "dialogue"}
RECOUNT = (
    "n_rec",
    "wrong_rec",
    "n_dia",
    "wrong_dia",
    "n_rec_own",
    "wrong_rec_own",
    "n_dia_own",
    "wrong_dia_own",
    "n_dependence",
    "wrong_dependence",
    "n_leaves_rec",
    "n_wrong_rec",
    "n_leaves_dia",
    "n_wrong_dia",
)
F3_POLICIES = ("L0", "L2", "L3")
NO_VERDICT = "no verdict (DEVIATIONS D59)"
GEE_NOTE = "gee.py has no provenance term (PREREG 8 item 6): nothing to recompute"
COLUMNS = [
    "variant",
    "categories",
    "n_items_dropped",
    "n_leaf_rows_dropped",
    "item",
    "statistic",
    "point",
    "ci_lo",
    "ci_hi",
    "p",
    "primary",
    "primary_lo",
    "primary_hi",
    "primary_p",
    "change",
    "seeds",
    "note",
]


# --- inputs --------------------------------------------------------------------------------------


def _yes(v) -> bool:
    return str(v).strip().lower() in ("yes", "true", "1", "1.0")


def read_human_labels(path) -> pd.DataFrame:
    """human_labels.csv with typed join columns; ValueError if a column is missing or a label is
    not one of LABELS."""
    return read_human_labels_frame(pd.read_csv(path, dtype=str, keep_default_na=False), path)


def read_human_labels_frame(h: pd.DataFrame, path="human labels") -> pd.DataFrame:
    """read_human_labels on a frame already read (every column as text or typed)."""
    h = h.reset_index(drop=True).astype(
        {
            c: str
            for c in (
                "domain",
                "task",
                "human_label",
                "labeler_label",
                "human_paraphrase",
                "labeler_paraphrase",
            )
            if c in h
        }
    )
    absent = [c for c in HUMAN_COLUMNS if c not in h.columns]
    if absent:
        raise ValueError(f"{path}: not a human_labels.csv (lacks {', '.join(absent)})")
    h["gold_index"] = h["gold_index"].astype(int)
    h["leaf_index"] = h["leaf_index"].astype(int)
    for c in ("human_label", "labeler_label"):
        h[c] = h[c].str.strip().str.lower()
        bad = sorted(set(h[c]) - set(LABELS))
        if bad:
            raise ValueError(f"{path}: {c} has values {bad}")
    for c in ("human_paraphrase", "labeler_paraphrase"):
        h[c] = h[c].map(_yes)
    if h.duplicated(KEY).any():
        raise ValueError(f"{path}: a leaf ({', '.join(KEY)}) appears twice")
    return h


def read_flags(path) -> list[str] | None:
    """Flagged categories (CATEGORIES order) from summary.json beside the labels file; None if
    there is no summary.json."""
    p = Path(path).parent / "summary.json"
    if not p.exists():
        return None
    flags = json.loads(p.read_text()).get("flags", [])
    got = {f["category"] if f["column"] == "label" else f["column"] for f in flags}
    return [c for c in CATEGORIES if c in got]


def disagree(h: pd.DataFrame, cats) -> pd.Series:
    """Per labelled leaf: humans and labeler disagree on any category in cats (one-vs-rest;
    paraphrase: the flag), or humans call it derived and the labeler does not (D59 item 3: such
    a leaf leaves the H2 strata and the §8 item 4 share in every variant). A leaf both call
    derived is kept (it is a leaf the primary analysis already treats as derived). Empty cats:
    nothing."""
    out = pd.Series(False, index=h.index)
    if not cats:
        return out
    for c in cats:
        if c == "paraphrase":
            out |= h["human_paraphrase"] != h["labeler_paraphrase"]
        else:
            out |= (h["human_label"] == c) != (h["labeler_label"] == c)
    return out | ((h["human_label"] == "derived") & (h["labeler_label"] != "derived"))


def variants(flags: list[str]) -> list[tuple[str, tuple]]:
    """(name, categories): primary, flagged (if any), each flagged category (if several), any."""
    out = [("primary", ())]
    if flags:
        out.append(("flagged", tuple(flags)))
        if len(flags) > 1:
            out += [(c, (c,)) for c in flags]
    return out + [("any", CATEGORIES)]


# --- recount -------------------------------------------------------------------------------------


def _flag(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s
    return s.map(lambda v: _yes(v) if isinstance(v, str) or not pd.isna(v) else False)


def recount(df: pd.DataFrame, leaves: pd.DataFrame) -> pd.DataFrame:
    """The RECOUNT columns of every episode of df from leaves (high-information leaves; wrong =
    not right_primary), indexed by episode_id; a column whose source is absent is left out."""
    ids = pd.Index(df["episode_id"], name="episode_id")
    lv = leaves[leaves["episode_id"].isin(set(ids))].set_index("episode_id")
    high = ~_flag(lv["low_info"])
    right = _flag(lv["right_primary"])
    out = pd.DataFrame(index=ids)

    def per_ep(mask):
        return mask.groupby(level=0).sum().reindex(ids).fillna(0).astype(int)

    for suf, label in STRATA.items():
        for col, src in ((suf, "provenance_l0"), (f"{suf}_own", "provenance")):
            if src in lv:
                part = high & (lv[src] == label)
                out[f"n_{col}"] = per_ep(part)
                out[f"wrong_{col}"] = per_ep(part & ~right)
        out[f"n_leaves_{suf}"], out[f"n_wrong_{suf}"] = out[f"n_{suf}"], out[f"wrong_{suf}"]
    if "dependence_l0" in lv:
        dep = high & _flag(lv["dependence_l0"])
        out["n_dependence"] = per_ep(dep)
        out["wrong_dependence"] = per_ep(dep & ~right)
    return out


def check_reproduces(df: pd.DataFrame, leaves: pd.DataFrame) -> None:
    """ValueError unless the recount of the full leaves equals every RECOUNT column df has."""
    new = recount(df, leaves)
    mine = df.set_index("episode_id")
    for c in RECOUNT:
        if c in mine and c in new:
            a = pd.to_numeric(mine[c], errors="coerce").to_numpy(dtype=float)
            b = new[c].reindex(mine.index).to_numpy(dtype=float)
            bad = ~np.isclose(a, b, equal_nan=True)
            if bad.any():
                raise ValueError(
                    f"{c} recounted from leaves.csv differs from the episode table "
                    f"for {int(bad.sum())} episodes (e.g. {mine.index[bad][0]})"
                )


def join(leaves: pd.DataFrame, h: pd.DataFrame) -> pd.Series:
    """Per leaves row: the human_labels index of its leaf, or -1. ValueError if the labeler's
    label or paraphrase in the file differs from leaves.csv on a joined row."""
    lk = leaves[KEY].astype({"task": str, "gold_index": int, "leaf_index": int})
    hk = h[KEY].astype({"task": str}).reset_index().rename(columns={"index": "_h"})
    m = lk.reset_index().merge(hk, on=KEY, how="left").set_index("index")["_h"]
    m = m.reindex(leaves.index).fillna(-1).astype(int)
    hit = m >= 0
    if "instruction_label" in leaves:
        lab = h["labeler_label"].to_numpy()[m[hit]]
        para = h["labeler_paraphrase"].to_numpy()[m[hit]]
        bad = leaves.loc[hit, "instruction_label"].to_numpy() != lab
        if "instruction_user_fuzzy" in leaves:
            bad |= _flag(leaves.loc[hit, "instruction_user_fuzzy"]).to_numpy() != para
        if bad.any():
            i = leaves.index[hit][bad][0]
            raise ValueError(
                f"the labels file's labeler label differs from leaves.csv "
                f"instruction_label on {int(bad.sum())} rows (e.g. "
                f"{leaves.loc[i, 'episode_id']} gold "
                f"{leaves.loc[i, 'gold_index']} leaf "
                f"{leaves.loc[i, 'leaf_index']})"
            )
    return m


def apply(df: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in new.columns:
        if c in out.columns:
            out[c] = out["episode_id"].map(new[c]).to_numpy().astype(out[c].dtype)
    return out


# --- statistics ----------------------------------------------------------------------------------


def _row(item, statistic, point, lo, hi, p=np.nan, seeds="", note=NO_VERDICT) -> dict:
    return {
        "item": item,
        "statistic": statistic,
        "point": point,
        "ci_lo": lo,
        "ci_hi": hi,
        "p": np.nan if p is None else p,
        "seeds": seeds,
        "note": note,
    }


def statistics(
    df: pd.DataFrame, leaves: pd.DataFrame, W: stats.BootWeights, rules: hy.Rules = hy.DEFAULT_RULES
) -> list[dict]:
    """Every label-dependent statistic of D59 on (df, leaves): see the module docstring."""
    rows = []
    ev = hy.evaluate(df, W, rules)
    for key, name in (("e_rec", "H2 e_rec"), ("e_dia", "H2 e_dia"), ("A9", "H2 I (A9)")):
        e = ev.contrasts.get(key)
        seeds = ",".join(str(s) for s in ev.seeds.get(key, ()))
        rows.append(
            _row(
                "7.3",
                name,
                *((np.nan,) * 3 if e is None else (e.point, e.lo, e.hi)),
                p=None if e is None else e.p,
                seeds=seeds,
                note=NO_VERDICT + ("; p Holm-adjusted (family A)" if key == "A9" else ""),
            )
        )
    d, skipped = sec.prepare(df, leaves)
    want = [k for k in ("matched_only", "own_trace") if k not in skipped]
    t = sec.h2_table(d, W, want) if want else pd.DataFrame(columns=sec.H2_COLUMNS)
    t = t[(t["scope"] == "all") & (t["r"] == "pooled")]
    for key, item, *_ in sec.H2_VARIANTS[1:]:
        for s in sec.H2_STATS:
            r = t[(t["item"] == item) & (t["statistic"] == s)]
            if r.empty:
                rows.append(
                    _row(
                        item,
                        f"{key} {s}",
                        np.nan,
                        np.nan,
                        np.nan,
                        note=f"not run ({skipped.get(key, 'no rows')})",
                    )
                )
            else:
                r = r.iloc[0]
                rows.append(
                    _row(
                        item,
                        f"{key} {s}",
                        r["point"],
                        r["ci_lo"],
                        r["ci_hi"],
                        r["p"],
                        r["seeds"],
                        NO_VERDICT + "; unadjusted p",
                    )
                )
    if "refetch" in skipped:
        rows.append(
            _row(
                "8.4",
                "dependence share, L0",
                np.nan,
                np.nan,
                np.nan,
                note=f"not run ({skipped['refetch']})",
            )
        )
    else:
        r = sec.refetch_table(d, W)
        r = r[r["scope"] == "all"].iloc[0]
        rows.append(
            _row(
                "8.4",
                "dependence share, L0",
                r["point"],
                r["ci_lo"],
                r["ci_hi"],
                seeds=r["seeds"],
                note=f"{NO_VERDICT}; the share's framing would read '{r['framing']}'",
            )
        )
    if all(c in df.columns for c in ("n_leaves_rec", "n_wrong_rec", "n_leaves_dia", "n_wrong_dia")):
        frame = fg.figure_frame(df, W.excluded, W.expected)
        rs = fg.r_values(frame)
        conds = [stats.Cond("L0")] + [stats.Cond(p, rs) for p in F3_POLICIES[1:]]
        for suf, label, _ in fg.STRATUM_ORDER:
            e = fg.condition_estimates(frame, W, f"error_{suf}", conds=conds, scopes=("all",))
            for r in e.itertuples():
                rows.append(
                    _row(
                        "F3",
                        f"error {label}, {r.policy}",
                        r.point,
                        r.ci_lo,
                        r.ci_hi,
                        note="descriptive, r-pooled (F3)",
                    )
                )
    return rows


def compute(
    df: pd.DataFrame,
    leaves: pd.DataFrame,
    W: stats.BootWeights,
    h: pd.DataFrame,
    flags: list[str],
    rules: hy.Rules = hy.DEFAULT_RULES,
) -> dict:
    """{"table": T28 rows (COLUMNS), "variants": {name: {...counts}}, "flags", "n_items",
    "n_items_joined"}. Raises ValueError when the join or the recount check fails."""
    check_reproduces(df, leaves)
    m = join(leaves, h)
    rows, info, base = [], {}, None
    for name, cats in variants(flags):
        drop = disagree(h, cats)
        gone = m.isin(np.flatnonzero(drop.to_numpy()))
        lv2 = leaves[~gone.to_numpy()]
        df2 = df if not gone.any() else apply(df, recount(df, lv2))
        st = statistics(df2, lv2, W, rules)
        base = st if name == "primary" else base
        info[name] = {
            "categories": list(cats),
            "n_items_dropped": int(drop.sum()),
            "n_leaf_rows_dropped": int(gone.sum()),
            "items_dropped": sorted(h.loc[drop, "item_id"]),
        }
        for r, b in zip(st, base):
            rows.append(
                {
                    "variant": name,
                    "categories": ",".join(cats) or "(none)",
                    "n_items_dropped": int(drop.sum()),
                    "n_leaf_rows_dropped": int(gone.sum()),
                    **r,
                    "primary": b["point"],
                    "primary_lo": b["ci_lo"],
                    "primary_hi": b["ci_hi"],
                    "primary_p": b["p"],
                    "change": r["point"] - b["point"],
                }
            )
    return {
        "table": pd.DataFrame(rows, columns=COLUMNS),
        "variants": info,
        "flags": flags,
        "n_items": len(h),
        "n_items_joined": int(len(set(m[m >= 0]))),
    }


# --- outputs -------------------------------------------------------------------------------------


def write_table(res: dict, out_dir, label: str = "") -> None:
    t = res["table"]

    def pct(x):
        return "" if pd.isna(x) else f"{x * 100:.1f}"

    shown = []
    for r in t[t["variant"] != "primary"].itertuples():
        p = "" if pd.isna(r.p) else f" p={r.p:.3f}"
        shown.append(
            [
                r.variant,
                r.categories,
                f"{r.n_items_dropped} / {r.n_leaf_rows_dropped}",
                f"{r.item} {r.statistic}",
                f"{pct(r.primary)} [{pct(r.primary_lo)}, {pct(r.primary_hi)}]",
                f"{pct(r.point)} [{pct(r.ci_lo)}, {pct(r.ci_hi)}]{p}",
                "" if pd.isna(r.change) else f"{r.change * 100:+.1f}",
            ]
        )
    display = pd.DataFrame(
        shown,
        columns=[
            "Variant",
            "Categories",
            "Items / leaf rows dropped",
            "Statistic",
            "Primary [95% CI]",
            "Human labels [95% CI]",
            "Change (pp)",
        ],
    )
    flags = ", ".join(res["flags"]) or "none"
    tail = f" {label.rstrip('.')}." if label else ""
    fg.write_table(
        t,
        out_dir,
        TABLE,
        display=display,
        caption="Annotation sensitivity (DEVIATIONS D59; descriptive, no verdict): "
        "sampled leaves whose adjudicated human label disagrees with the "
        "labeler's on the categories shown (or that the humans call derived "
        "and the labeler does not) "
        "are dropped in every episode, condition and seed, and the "
        "label-dependent statistics are recomputed (all tasks, r-pooled; "
        "percentages, pp for differences). Same bootstrap W and percentile 95% "
        f"CIs as the primary analysis. Flagged categories (kappa < 0.8 with the "
        f"labeler): {flags}. {GEE_NOTE}." + tail,
    )


def run(df, leaves, W, ev, out_dir, path, label: str = "") -> dict | None:
    """No-op (None, nothing printed or written) when path is None. Otherwise compute and write
    T28; None with a printed reason when it cannot run."""
    if path is None:
        return None
    path = Path(path)
    if leaves is None:
        print("skip annotation sensitivity (T28): no eval/leaves.csv")
        return {"skipped": "no eval/leaves.csv", "path": str(path)}
    try:
        h = read_human_labels(path)
        flags = read_flags(path)
        if flags is None:
            print(
                f"annotation sensitivity: no summary.json beside {path}; every category "
                f"counts as flagged"
            )
            flags = list(CATEGORIES)
        res = compute(df, leaves, W, h, flags)
    except (ValueError, KeyError) as e:  # never stop the primary analysis
        print(f"skip annotation sensitivity (T28): {e}")
        return {"skipped": str(e), "path": str(path)}
    res["path"] = str(path)
    write_table(res, out_dir, label)
    t = res["table"].set_index(["variant", "statistic"])
    for v in res["variants"]:
        if v == "primary":
            continue
        r = t.loc[(v, "H2 I (A9)")]
        info = res["variants"][v]
        print(
            f"annotation sensitivity (D59, no verdict) {v}: {info['n_items_dropped']} sampled "
            f"leaves dropped ({info['n_leaf_rows_dropped']} leaf rows); "
            f"I = {r['point'] * 100:+.1f} pp (primary {r['primary'] * 100:+.1f} pp)"
        )
    print(f"tables/{TABLE}")
    return res


def status(res: dict | None) -> dict:
    if res is None:
        return {"skipped": "no --human-labels"}
    if "skipped" in res:
        return {"skipped": res["skipped"], "path": res["path"]}
    return {
        "path": res["path"],
        "flags": res["flags"],
        "n_items": res["n_items"],
        "n_items_joined": res["n_items_joined"],
        "variants": res["variants"],
        "gee": GEE_NOTE,
    }


# --- numbers.tex ---------------------------------------------------------------------------------

PAIRS = (("Annotators", 0), ("LabelerA", 1), ("LabelerB", 2))
MACRO_CATS = (
    ("All", "label", "(all)"),
    ("User", "label", "user"),
    ("Tool", "label", "tool"),
    ("Both", "label", "both"),
    ("Derived", "label", "derived"),
    ("Paraphrase", "paraphrase", "(all)"),
)
SENS_STATS = (
    ("ERec", "H2 e_rec"),
    ("EDia", "H2 e_dia"),
    ("I", "H2 I (A9)"),
    ("HTwoMatchedI", "matched_only I"),
    ("HTwoOwnI", "own_trace I"),
    ("DepShare", "dependence share, L0"),
)


def _agreement(res: dict | None):
    """(kappa rows, error-rate rows, raters) from the folder of the labels file, or Nones."""
    if not res or "path" not in res:
        return None, None, None
    d = Path(res["path"]).parent
    k = pd.read_csv(d / "kappa.csv") if (d / "kappa.csv").exists() else None
    e = pd.read_csv(d / "error_rates.csv") if (d / "error_rates.csv").exists() else None
    s = d / "summary.json"
    raters = json.loads(s.read_text()).get("raters") if s.exists() else None
    return k, e, raters


def macros(res: dict | None, prefix: str = "") -> dict:
    """numbers.tex macros; the same names whatever the data hold, \\NA where not available."""
    from analysis.study import numbers as nb

    out: dict = {}

    def add(name, value, doc):
        nb._add(out, prefix + name, value, doc, SECTION)

    kappa, err, raters = _agreement(res)
    ann = [r for r in (raters or []) if r != "labeler"]
    pair_names = (
        None if len(ann) < 2 else (f"{ann[0]}-{ann[1]}", f"{ann[0]}-labeler", f"{ann[1]}-labeler")
    )

    def krow(column, cat, i):
        if kappa is None or pair_names is None:
            return None
        r = kappa[
            (kappa["pair"] == pair_names[i])
            & (kappa["column"] == column)
            & (kappa["category"] == cat)
        ]
        return None if r.empty else r.iloc[0]

    top = krow("label", "(all)", 0)
    add(
        "AnnotationKappa",
        nb.NA if top is None else nb.ratio(top["kappa"]),
        "Cohen's kappa, provenance label (4 categories), annotator vs annotator",
    )
    add(
        "AnnotationKappaCI",
        nb.NA if top is None else nb.ci(top["ci_lo"], top["ci_hi"], nb.ratio),
        "its 95% percentile bootstrap CI (2,000 replicates of the 150 items)",
    )
    for cname, column, cat in MACRO_CATS:
        for pname, i in PAIRS:
            r = krow(column, cat, i)
            who = {
                "Annotators": "annotator A vs annotator B",
                "LabelerA": "annotator A vs the labeler",
                "LabelerB": "annotator B vs the labeler",
            }[pname]
            base = f"AnnotationKappa{cname}{pname}"
            add(
                base,
                nb.NA if r is None else nb.ratio(r["kappa"]),
                f"kappa, {column} = {cat}, {who} (A, B: summary.json raters order)",
            )
            add(
                base + "CI",
                nb.NA if r is None else nb.ci(r["ci_lo"], r["ci_hi"], nb.ratio),
                f"{base}: 95% percentile bootstrap CI",
            )
    flags = None if not res or "flags" not in res else res["flags"]
    add(
        "AnnotationKappaFlags",
        nb.NA if flags is None else nb.tex_text(", ".join(flags) or "none"),
        "categories with kappa < 0.8 (or undefined) against the labeler (D59 caveat)",
    )
    add(
        "AnnotationNItems",
        nb.NA if not res or "n_items" not in res else nb.count(res["n_items"]),
        "adjudicated leaves in the human labels file",
    )
    for cname, column, cat in MACRO_CATS:
        key = "paraphrase" if column == "paraphrase" else cat
        r = None if err is None else err[err["category"] == key]
        r = None if r is None or r.empty else r.iloc[0]
        add(
            f"AnnotationErrorRate{cname}",
            nb.NA if r is None else nb.pct(r["error_rate"]),
            f"labeler error rate, {key}: share of the high-information leaves whose membership "
            f"it gets wrong, re-weighted by the sampling fractions, %",
        )
        if cname != "All":
            add(
                f"AnnotationFalseRate{cname}",
                nb.NA if r is None else nb.pct(r["false_rate"]),
                f"of the leaves the labeler labels {key}, the re-weighted share humans do not, %",
            )
    t = None if not res or "table" not in res else res["table"].set_index(["variant", "statistic"])
    for tag, v in (("Flagged", "flagged"), ("Any", "any")):
        info = None if not res or "variants" not in res else res["variants"].get(v)
        add(
            f"AnnotationSens{tag}NItems",
            nb.NA if info is None else nb.count(info["n_items_dropped"]),
            f"sampled leaves dropped ({v} variant)",
        )
        add(
            f"AnnotationSens{tag}NLeafRows",
            nb.NA if info is None else nb.count(info["n_leaf_rows_dropped"]),
            f"leaf rows dropped over episodes, conditions and seeds ({v} variant)",
        )
        for mname, stat in SENS_STATS:
            r = None if t is None or (v, stat) not in t.index else t.loc[(v, stat)]
            add(
                f"AnnotationSens{tag}{mname}Point",
                nb.NA if r is None else nb.pct(r["point"]),
                f"{stat} with the human labels ({v} variant), pp / %",
            )
            add(
                f"AnnotationSens{tag}{mname}CI",
                nb.NA if r is None else nb.ci(r["ci_lo"], r["ci_hi"], nb.pct),
                f"{stat} ({v} variant): 95% CI",
            )
            if mname == "I":
                add(
                    f"AnnotationSens{tag}IP",
                    nb.NA if r is None else nb.pval(r["p"]),
                    "its Holm-adjusted p (family A), descriptive",
                )
    return out
