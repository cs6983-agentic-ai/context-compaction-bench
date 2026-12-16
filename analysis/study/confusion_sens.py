"""H3b confusion without payment and new-variant arguments (fp4-35k.25, review R2-3; T25).

Why. A leaf confusion (PREREG §3, docs/evaluation-csv.md `leaf_confusion`) is a wrong value of
a matched write that belongs to another of the customer's records (CustomerIndex,
harness/evaluation/provenance.py). For payment_id (airline), payment_method_id (retail) and
new_item_ids[] (retail exchange / modify) the tools accept only the customer's own payment
methods and the variants of the products the customer ordered, so almost any wrong value there
is one of the customer's records: in seeds 1-2 every wrong payment_id and payment_method_id leaf
and most wrong new_item_ids[] leaves count as confusion, even when the user asked for that value
(airline 32, L4 r=0.7: the user asked for gift_card_7344518). For these arguments the label says
little beyond "wrong". This is a construct caveat on H3b's outcome, not a coding error.

What (POST HOC: written after the seed 1-2 outcomes were seen, PREREG A4; descriptive only, no
verdict, no change to any rule, hypotheses.json and the eval CSVs untouched):
  confused_sens  per episode, 1 if at least one leaf confusion on a leaf whose `arg` is NOT one
                 of ARGS, or at least one record confusion (a missing write paired with an extra
                 write to another record: not argument-based, kept).
  contrasts      B3-B5 (confusion rate L3 - L1, L2, L4, r-pooled) recomputed on confused_sens by
                 hypotheses.evaluate itself (Columns.confused -> confused_sens), so the bootstrap
                 W (same replicates, paired with the primary), the seeds rule and the Holm RQ3
                 family (B1, B2 unchanged + the new B3-B5) are the primary's. The H3b rule read
                 on them is reported for comparability only.
  rates          r-pooled confusion rate by policy (L0 r=None), primary and sensitivity.
  arguments      per excluded argument (and "other"), wrong high-information leaves of matched
                 writes and how many are flagged as confusion, per seed and in all; the share of
                 all confusion leaves that are on the excluded arguments.

Outputs: tables/T25_confusion_sensitivity (.csv, .tex, .md); numbers.tex macros
ConfusionSensBThree ... BFive (+ CI, P, Primary, PrimaryCI), ConfusionSensShare,
ConfusionSensLeaves(Excluded), ConfusionSensEpisodesLost, ConfusionSensHThreeb(Primary),
ConfusionSensStatement and per argument <Arg>Flagged / <Arg>Wrong; scope.json
"confusion_sensitivity".
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd

from analysis.study import figures as fg
from analysis.study import hypotheses as hy
from analysis.study import stats

ARGS = ("payment_id", "payment_method_id", "new_item_ids[]")
OTHER = "other"
TABLE = "T25_confusion_sensitivity"
SECTION = "H3b confusion sensitivity (post hoc; fp4-35k.25)"
SENS_COL = "confused_sens"
LEAF_COLUMNS = ("episode_id", "arg", "leaf_confusion", "matched", "right_primary", "low_info")
EPISODE_COLUMNS = ("confused", "n_leaf_confusions", "n_record_confusions")
POLICIES = ("L0", "L1", "L2", "L3", "L4")
CAVEAT = (
    "Construct caveat: for payment_id, payment_method_id and new_item_ids the tools accept "
    "only the customer's own payment methods and ordered products' variants, so a wrong "
    "value there counts as same-customer confusion almost automatically (airline 32 L4 "
    "r=0.7 counts although the user asked for that gift card)."
)


def args_text(args=ARGS) -> str:
    args = list(args)
    return args[0] if len(args) == 1 else ", ".join(args[:-1]) + " and " + args[-1]


# --- the per-episode indicator -------------------------------------------------------------------


def _leaves(df: pd.DataFrame, leaves: pd.DataFrame) -> pd.DataFrame:
    """The leaves of df's episodes, booleans parsed, with the episode's seed."""
    lv = leaves[list(LEAF_COLUMNS)].copy()
    lv = lv[lv["episode_id"].isin(df["episode_id"])]
    lv["leaf_confusion"] = fg._as_bool(lv["leaf_confusion"])
    lv["matched"] = fg._as_bool(lv["matched"])
    lv["right_primary"] = fg._as_bool(lv["right_primary"])
    lv["low_info"] = fg._as_bool(lv["low_info"])
    lv["seed"] = lv["episode_id"].map(df.set_index("episode_id")["seed"]).astype(int)
    return lv


def confused_without(df: pd.DataFrame, leaves: pd.DataFrame, args=ARGS) -> pd.Series:
    """0/1 per row of df: any leaf confusion off `args`, or any record confusion.

    Checks first that leaves.csv reproduces episodes.csv: per episode, the leaf confusions
    counted from leaves equal n_leaf_confusions, and confused = (leaf or record confusion)."""
    lv = _leaves(df, leaves)
    flagged = lv[lv["leaf_confusion"]]
    n_leaf = df["episode_id"].map(flagged.groupby("episode_id").size()).fillna(0).astype(int)
    bad = (n_leaf != df["n_leaf_confusions"]).to_numpy()
    if bad.any():
        raise ValueError(
            f"leaves.csv leaf_confusion disagrees with episodes.csv "
            f"n_leaf_confusions in {int(bad.sum())} episodes "
            f"(e.g. {df.loc[bad, 'episode_id'].iloc[0]})"
        )
    rec = df["n_record_confusions"].gt(0)
    bad = (df["confused"].astype(int) != (n_leaf.gt(0) | rec).astype(int)).to_numpy()
    if bad.any():
        raise ValueError(
            f"confused is not (leaf or record confusion) in {int(bad.sum())} "
            f"episodes (e.g. {df.loc[bad, 'episode_id'].iloc[0]})"
        )
    kept = flagged[~flagged["arg"].isin(list(args))].groupby("episode_id").size()
    out = (df["episode_id"].map(kept).fillna(0).gt(0) | rec).astype(int)
    out.name = SENS_COL
    return out


# --- argument counts -----------------------------------------------------------------------------


def arg_counts(df: pd.DataFrame, leaves: pd.DataFrame, args=ARGS) -> pd.DataFrame:
    """arg (each of args, then "other") x seed (each, then "all"): wrong high-information leaves
    of matched writes and how many of them are flagged as leaf confusion."""
    lv = _leaves(df, leaves)
    wrong = lv[lv["matched"] & ~lv["right_primary"] & ~lv["low_info"]].copy()
    flagged_off = lv["leaf_confusion"] & ~(lv["matched"] & ~lv["right_primary"] & ~lv["low_info"])
    if flagged_off.any():
        raise ValueError(
            f"{int(flagged_off.sum())} confusion leaves are not wrong "
            f"high-information leaves of matched writes"
        )
    wrong["group"] = wrong["arg"].where(wrong["arg"].isin(list(args)), OTHER)
    rows = []
    seeds = sorted(int(s) for s in df["seed"].unique())
    for a in (*args, OTHER):
        for s in (*seeds, None):
            w = wrong[wrong["group"] == a]
            if s is not None:
                w = w[w["seed"] == s]
            rows.append(
                {
                    "arg": a,
                    "seed": "all" if s is None else str(s),
                    "wrong": len(w),
                    "flagged": int(w["leaf_confusion"].sum()),
                }
            )
    return pd.DataFrame(rows)


# --- rates and contrasts -------------------------------------------------------------------------


def _cond(p, rules):
    return stats.Cond(p) if p == hy.FULL else stats.Cond(p, rules.rs)


def rate_table(d2: pd.DataFrame, W, rules) -> pd.DataFrame:
    """r-pooled confusion rate by policy, primary and sensitivity (each on its complete seeds)."""
    rows = []
    for p in POLICIES:
        c = _cond(p, rules)
        seeds = stats.complete_seeds(d2, [c], W.excluded, W.expected)
        if not seeds:
            continue
        sub = d2[d2["seed"].isin(seeds)]
        row = {"policy": p, "seeds": ",".join(str(int(s)) for s in seeds)}
        for tag, col in (("primary", "confused"), ("sens", SENS_COL)):
            b = stats.boot_mean(sub, col, c, W)
            row[tag] = b.point
            row[f"{tag}_lo"], row[f"{tag}_hi"] = b.ci(rules.ci_alpha)
        rows.append(row)
    return pd.DataFrame(rows)


def contrast_table(ev: hy.Evaluation, ev2: hy.Evaluation, rules) -> pd.DataFrame:
    rows = []
    for i, rv in enumerate(rules.h3b_rivals):
        key = f"B{3 + i}"
        row = {"key": key, "contrast": f"L3 - {rv}"}
        for tag, e in (("primary", ev), ("sens", ev2)):
            est = e.contrasts.get(key)
            row[tag] = np.nan if est is None else est.point
            row[f"{tag}_lo"] = np.nan if est is None else est.lo
            row[f"{tag}_hi"] = np.nan if est is None else est.hi
            row[f"{tag}_p"] = np.nan if est is None or est.p is None else est.p
            row[f"seeds_{tag}"] = ",".join(str(s) for s in e.seeds.get(key, ()))
        rows.append(row)
    return pd.DataFrame(rows)


def statement(
    t: pd.DataFrame | None, h_primary=None, h_sens=None, share=None, tex: bool = False
) -> str:
    """One descriptive sentence: B3-B5 without the arguments beside the primary values."""
    if t is None:
        return "not run"
    pp = "~pp" if tex else " pp"

    def f(x):
        if pd.isna(x):
            return "n/a"
        s = f"{x * 100:+.1f}"
        return s.replace("-", "\\ensuremath{-}", 1) if tex else s

    vals = "; ".join(
        f"{r.key} {f(r.sens)}{pp} (primary {f(r.primary)}{pp})" for r in t.itertuples()
    )
    pct = "\\%" if tex else "%"
    lead = (
        ""
        if share is None or pd.isna(share)
        else f"{share * 100:.1f}{pct} of confusion leaves are payment or new-variant arguments; "
    )
    return (
        f"{lead}without them {vals}; the H3b rule would read {h_sens} (primary {h_primary}); "
        f"post hoc and descriptive, no verdict changes (PREREG A4)"
    )


# --- entry points --------------------------------------------------------------------------------


def compute(
    df: pd.DataFrame,
    leaves: pd.DataFrame | None,
    W: stats.BootWeights,
    ev: hy.Evaluation | None = None,
    rules: hy.Rules = hy.DEFAULT_RULES,
    args=ARGS,
) -> dict:
    """{"contrasts", "rates", "arguments", "share", "n_flagged", "n_flagged_excluded",
    "episodes_lost", "h3b_primary", "h3b_sens", "statement", "statement_tex", "args",
    "skipped"}; contrasts/rates/arguments None when skipped. ev: the primary Evaluation."""
    res = {
        "contrasts": None,
        "rates": None,
        "arguments": None,
        "share": np.nan,
        "n_flagged": None,
        "n_flagged_excluded": None,
        "episodes_lost": None,
        "h3b_primary": None,
        "h3b_sens": None,
        "args": tuple(args),
        "skipped": {},
    }
    if leaves is None:
        res["skipped"]["leaves"] = "no eval/leaves.csv"
    else:
        miss = [c for c in LEAF_COLUMNS if c not in leaves.columns]
        miss += [c for c in EPISODE_COLUMNS if c not in df.columns]
        hmiss = [c for c in dataclasses.astuple(hy.Columns()) if c not in df.columns]
        if miss or hmiss:
            res["skipped"]["confusion"] = "the eval CSVs lack " + ", ".join(miss + hmiss)
    if res["skipped"]:
        res["statement"] = res["statement_tex"] = "not run"
        return res
    d2 = df.assign(**{SENS_COL: confused_without(df, leaves, args)})
    ev = hy.evaluate(df, W, rules) if ev is None else ev
    ev2 = hy.evaluate(d2, W, rules, dataclasses.replace(hy.Columns(), confused=SENS_COL))
    t = contrast_table(ev, ev2, rules)
    counts = arg_counts(df, leaves, args)
    tot = counts[counts["seed"] == "all"]
    n_flag = int(tot["flagged"].sum())
    n_ex = int(tot.loc[tot["arg"] != OTHER, "flagged"].sum())
    share = n_ex / n_flag if n_flag else np.nan
    hp, hs = ev.results["H3b"].verdict.value, ev2.results["H3b"].verdict.value
    res.update(
        contrasts=t,
        rates=rate_table(d2, W, rules),
        arguments=counts,
        share=share,
        n_flagged=n_flag,
        n_flagged_excluded=n_ex,
        episodes_lost=int((d2["confused"].astype(int) - d2[SENS_COL]).sum()),
        h3b_primary=hp,
        h3b_sens=hs,
        statement=statement(t, hp, hs, share),
        statement_tex=statement(t, hp, hs, share, tex=True),
    )
    return res


def write_table(res: dict, out_dir, label: str = "") -> None:
    """T25: B3-B5 rows, then rate rows (%), then argument rows (flagged / wrong leaves)."""
    if res.get("contrasts") is None:
        return

    def pp(x):
        return "" if pd.isna(x) else f"{x * 100:+.1f}"

    def pc(x):
        return "" if pd.isna(x) else f"{x * 100:.1f}"

    def pv(x):
        return "" if pd.isna(x) else ("<0.001" if x < 0.001 else f"{x:.3f}")

    t, rates, counts = res["contrasts"], res["rates"], res["arguments"]
    raw = [
        t.assign(block="contrast"),
        rates.assign(block="rate", key=rates["policy"]),
        counts.assign(block="leaves", key=counts["arg"]),
    ]
    shown = [
        [
            f"{r.key} ({r.contrast}, r-pooled), pp",
            f"{pp(r.primary)} [{pp(r.primary_lo)}, {pp(r.primary_hi)}] p={pv(r.primary_p)}",
            f"{pp(r.sens)} [{pp(r.sens_lo)}, {pp(r.sens_hi)}] p={pv(r.sens_p)}",
            r.seeds_primary,
        ]
        for r in t.itertuples()
    ]
    shown.append(
        ["H3b rule (descriptive)", res["h3b_primary"], f"{res['h3b_sens']} (not a verdict)", ""]
    )
    shown += [
        [
            f"confusion rate {r.policy}" + ("" if r.policy == hy.FULL else ", r-pooled") + ", %",
            f"{pc(r.primary)} [{pc(r.primary_lo)}, {pc(r.primary_hi)}]",
            f"{pc(r.sens)} [{pc(r.sens_lo)}, {pc(r.sens_hi)}]",
            r.seeds,
        ]
        for r in rates.itertuples()
    ]
    for a in (*res["args"], OTHER):
        c = counts[counts["arg"] == a]
        per = ", ".join(
            f"s{r.seed} {r.flagged}/{r.wrong}" for r in c.itertuples() if r.seed != "all"
        )
        allr = c[c["seed"] == "all"].iloc[0]
        shown.append(
            [
                f"{a}: wrong leaves flagged as confusion",
                f"{allr.flagged}/{allr.wrong} ({per})",
                "excluded" if a != OTHER else "kept",
                "",
            ]
        )
    shown.append(
        [
            "share of confusion leaves on excluded arguments, %",
            f"{pc(res['share'])} ({res['n_flagged_excluded']}/{res['n_flagged']})",
            "",
            "",
        ]
    )
    display = pd.DataFrame(
        shown,
        columns=[
            "Statistic",
            "Primary [95% CI] Holm p",
            f"Without {args_text(res['args'])} [95% CI] Holm p",
            "Seeds",
        ],
    )
    tail = f" {label.rstrip('.')}." if label else ""
    fg.write_table(
        pd.concat(raw, ignore_index=True),
        out_dir,
        TABLE,
        display=display,
        caption="Post-hoc H3b confusion sensitivity (written after the seed 1-2 "
        "outcomes were seen, PREREG A4; descriptive, no verdict): B3-B5 and "
        "confusion rates with leaf confusions on "
        f"{args_text(res['args'])} not counted (record confusions kept). "
        "Same bootstrap W, percentile 95% CIs, Holm over the RQ3 family as "
        "in the primary, for comparability only. " + CAVEAT + tail,
    )


def run(df, leaves, W, ev, out_dir, label: str = "") -> dict:
    """compute() and write the table; prints the statement."""
    res = compute(df, leaves, W, ev)
    write_table(res, out_dir, label)
    if res["skipped"]:
        for k, why in res["skipped"].items():
            print(f"skip confusion sensitivity {k}: {why}")
    else:
        print(f"confusion sensitivity (post hoc, fp4-35k.25): {res['statement']} (tables/{TABLE})")
    return res


def _plain(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else x


def status(res: dict) -> dict:
    """The scope.json record."""
    t = res.get("contrasts")
    return {
        "post_hoc": True,
        "arguments_excluded": list(res.get("args", ARGS)),
        "share_confusion_leaves_excluded": _plain(res.get("share")),
        "n_confusion_leaves": res.get("n_flagged"),
        "n_confusion_leaves_excluded": res.get("n_flagged_excluded"),
        "episodes_no_longer_confused": res.get("episodes_lost"),
        "contrasts": {}
        if t is None
        else {
            r.key: {
                "primary": _plain(r.primary),
                "sens": _plain(r.sens),
                "sens_ci": [_plain(r.sens_lo), _plain(r.sens_hi)],
                "sens_holm_p": _plain(r.sens_p),
            }
            for r in t.itertuples()
        },
        "h3b_rule_primary": res.get("h3b_primary"),
        "h3b_rule_sens": res.get("h3b_sens"),
        "statement": res.get("statement"),
        "skipped": dict(res.get("skipped", {})),
    }


def macros(res: dict | None, prefix: str = "") -> dict:
    """numbers.tex macros; the same names whatever the data hold, \\NA where not run."""
    from analysis.study import numbers as nb

    out: dict = {}

    def add(name, value, doc):
        nb._add(out, prefix + name, value, doc, SECTION)

    res = res or {}
    t = res.get("contrasts")
    rules = hy.DEFAULT_RULES
    for i, rv in enumerate(rules.h3b_rivals):
        key = f"B{3 + i}"
        row = None if t is None else t.set_index("key").loc[key]
        base = nb.macro_name("ConfusionSens", key)
        what = f"{key} (confusion rate L3 - {rv}, r-pooled) without payment/new-variant leaves"
        add(base, nb.NA if row is None else nb.pct(row["sens"]), f"{what}, pp (post hoc)")
        add(
            base + "CI",
            nb.NA if row is None else nb.ci(row["sens_lo"], row["sens_hi"], nb.pct),
            f"{what}: 95% CI",
        )
        add(
            base + "P",
            nb.NA if row is None else nb.pval(row["sens_p"]),
            f"{what}: Holm p over the RQ3 family (descriptive)",
        )
        add(
            base + "Primary",
            nb.NA if row is None else nb.pct(row["primary"]),
            f"{key} primary, pp (as in hypotheses.json)",
        )
        add(
            base + "PrimaryCI",
            nb.NA if row is None else nb.ci(row["primary_lo"], row["primary_hi"], nb.pct),
            f"{key} primary: 95% CI",
        )
    add(
        "ConfusionSensShare",
        nb.pct(res.get("share")) if t is not None else nb.NA,
        "share of leaf confusions on payment_id / payment_method_id / new_item_ids, %",
    )
    add(
        "ConfusionSensLeaves",
        nb.NA if t is None else nb.count(res["n_flagged"]),
        "leaf confusions, analysed seeds",
    )
    add(
        "ConfusionSensLeavesExcluded",
        nb.NA if t is None else nb.count(res["n_flagged_excluded"]),
        "leaf confusions on the excluded arguments",
    )
    add(
        "ConfusionSensEpisodesLost",
        nb.NA if t is None else nb.count(res["episodes_lost"]),
        "episodes confused in the primary but not in the sensitivity",
    )
    add("ConfusionSensHThreebPrimary", res.get("h3b_primary") or nb.NA, "H3b verdict (primary)")
    add(
        "ConfusionSensHThreeb",
        res.get("h3b_sens") or nb.NA,
        "H3b rule read on the sensitivity B3-B5 (descriptive, not a verdict)",
    )
    add(
        "ConfusionSensStatement",
        res.get("statement_tex", nb.NA) if t is not None else nb.NA,
        "post-hoc confusion sensitivity, descriptive statement",
    )
    counts = res.get("arguments")
    for a in ARGS:
        c = None if counts is None else counts[(counts["arg"] == a) & (counts["seed"] == "all")]
        base = nb.macro_name("ConfusionSens", a)
        add(
            base + "Flagged",
            nb.NA if c is None or c.empty else nb.count(c["flagged"].iloc[0]),
            f"wrong {a} leaves flagged as confusion",
        )
        add(
            base + "Wrong",
            nb.NA if c is None or c.empty else nb.count(c["wrong"].iloc[0]),
            f"wrong {a} leaves (high-information, matched writes)",
        )
    return out
