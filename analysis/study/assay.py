"""PREREG A4 Change 3 (fp4-35k.8): the share of decisions with no gold value in view, beside Π2.

Π2 (PREREG §6) is the share of L1-L4 gold-write decisions under pressure: before the decision
call, compaction dropped, masked or summarized a message holding at least one of the write's
high-information gold values (§3). D31 takes that literally: a decision is under pressure even
when another copy of the value (a later message, a re-fetch, the summary) is still in the view.
Compaction's first round always drops the preloaded records, so nearly every decision is under
pressure and Π2 cannot fail: it does not show assay sensitivity. §6's own rationale ("policy
differences can only come from decisions taken under pressure") points to the other reading,
a value that is gone from the view. A4 adds that share as a descriptive report beside Π2. No
verdict changes, no Holm family, no decision rule.

Statistic (readings chosen; A4 names the share, not its formula):
 1. A decision has a gold value not in view when at least one of its write's high-information
    gold values does not occur in the view sent at its decision call: leaves.csv
    value_in_context False on a leaf with low_info False (= gold_writes.csv value_in_context
    False). An empty cell (no decision call) does not count. This is the share the review
    (2026-11-27) quoted as 13.5%.
 2. Share = Σ such decisions ÷ Σ effective gold writes (episodes.csv n_gold_writes) over the
    L1-L4 episodes, r-pooled: the same denominator, episodes, seeds and computation as Π2 in
    hypotheses.evaluate (sum over policies of per-condition means, then the ratio), so the two
    shares sit side by side and the pooled pressure column equals hypotheses.json pi2.
 3. Also per domain (the domain's own columns of W, PREREG §4.5), per r (L1-L4 at that r) and
    per policy (r-pooled), as §6 asks of Π2 ("also reported per r and per policy").
 4. By outcome: of the decisions with a value not in view, the share whose write was missing,
    wrong-argument or correct (ratio of sums). For a missing write the decision call is the
    episode's last agent call (§3), so its view is the one at the episode's end.
Machinery as everywhere else (§4): the shared W (seed 20261207, 2,000 replicates; paired,
task-clustered, domain-stratified), percentile 95% CIs, each row on the seeds in which all its
conditions are complete (U15). Exclusions and the whole-seed rule are applied before this
module sees the table, so both variants (A2 applied / kept) get it on their own episodes.

Outputs: tables/T18_not_in_view (.csv raw shares, .tex and .md in %), numbers.tex macros
(NotInView…; \\NA when skipped) and rows plus one sentence on the report's secondary page.
Skipped, with a printed reason, when leaves.csv or its value_in_context column is absent.
"""

from __future__ import annotations

import pandas as pd

from analysis.study import figures as fg
from analysis.study import secondary as sec
from analysis.study import stats

C = stats.Cond
TABLE = "T18_not_in_view"
POLICIES = fg.POLICIES
ALL = "L1-L4"
LEAF_COLUMNS = ("episode_id", "gold_index", "write_label", "low_info", "value_in_context")
# (write label in leaves.csv, short key used in columns and macros, macro word)
OUTCOMES = (
    ("missing", "missing", "Missing"),
    ("wrong-argument", "wrong", "Wrong"),
    ("correct", "correct", "Correct"),
)
NIV = "n_not_in_view"
NO_VERDICT = "descriptive (PREREG A4 Change 3); no verdict"
SHARES = ("pressure", "niv") + tuple(k for _, k, _ in OUTCOMES)
COLUMNS = (
    ["scope", "policies", "r", "n_episodes", "n_gold_writes", "n_pressure", NIV]
    + [f"n_niv_{k}" for _, k, _ in OUTCOMES]
    + [f"{s}_{x}" for s in SHARES for x in ("point", "lo", "hi")]
    + ["seeds", "note"]
)
D31_SENTENCE = (
    "Pi2 counts a decision as under pressure even when the value is still visible "
    "elsewhere in the view (D31), so Pi2 does not show assay sensitivity."
)


# --- per-episode columns -------------------------------------------------------------------------


def prepare(df: pd.DataFrame, leaves: pd.DataFrame | None) -> tuple[pd.DataFrame, str | None]:
    """df plus n_not_in_view (gold writes with a high-information value not in view at the
    decision call) and n_niv_missing / n_niv_wrong / n_niv_correct (of them, by write label);
    and the reason the analysis cannot run (None if it can)."""
    out = df.copy()
    if "n_pressure" not in out.columns:
        return out, "episodes.csv lacks n_pressure"
    if leaves is None:
        return out, "no eval/leaves.csv"
    absent = [c for c in LEAF_COLUMNS if c not in leaves.columns]
    if absent:
        return out, f"leaves.csv lacks {', '.join(absent)}"
    lv = leaves[list(LEAF_COLUMNS)].copy()
    lv = lv[lv["episode_id"].isin(set(out["episode_id"]))]
    lv["low_info"] = sec._bool(lv["low_info"])
    lv["value_in_context"] = sec._bool(lv["value_in_context"])
    if lv["low_info"].isna().any():
        raise ValueError("leaves.csv: low_info must be True or False on every row")
    off = lv[~lv["low_info"].astype(bool) & (lv["value_in_context"] == False)]  # noqa: E712
    w = off[["episode_id", "gold_index", "write_label"]].drop_duplicates(
        ["episode_id", "gold_index"]
    )
    out[NIV] = sec._per_episode(out, w.groupby("episode_id").size()).astype(int)
    for label, key, _ in OUTCOMES:
        part = w[w["write_label"] == label]
        out[f"n_niv_{key}"] = sec._per_episode(out, part.groupby("episode_id").size()).astype(int)
    return out, None


# --- the table -----------------------------------------------------------------------------------


def _share(d, num: str, den: str, conds, W) -> stats.Boot:
    """Σnum ÷ Σden over the conditions' episodes, computed as Π2 is in hypotheses.evaluate."""
    nums = stats.boot_means(d, num, conds, W)
    dens = stats.boot_means(d, den, conds, W)
    tot_n, tot_d = nums[0], dens[0]
    for x, y in zip(nums[1:], dens[1:]):
        tot_n, tot_d = tot_n + x, tot_d + y
    return tot_n / tot_d


def _groups(rs):
    """(policies label, r label, conditions): L1-L4 r-pooled, L1-L4 at each r, each policy."""
    pooled = tuple(rs)
    out = [(ALL, "pooled", [C(p, pooled) for p in POLICIES])]
    out += [(ALL, f"{r:g}", [C(p, r) for p in POLICIES]) for r in rs]
    out += [(p, "pooled", [C(p, pooled)]) for p in POLICIES]
    return out


def table(d: pd.DataFrame, W: stats.BootWeights) -> pd.DataFrame:
    """Under-pressure share (Π2's statistic) and not-in-view share, with the outcome split, for
    all tasks and per domain, by the groups of _groups; d is prepare()'s output."""
    rows = []
    for scope in sec._scopes(d):
        sub, Ws = sec._scope(d, W, scope)
        for pols, r, conds in _groups(fg.r_values(d)):
            base = {"scope": scope, "policies": pols, "r": r}
            dd, seeds = sec._seeded(sub, Ws, conds)
            if dd is None:
                rows.append({**base, "note": "not run"})
                continue
            used = sec._rows_of(dd, conds)
            row = {**base, "n_episodes": len(used), "seeds": seeds, "note": NO_VERDICT}
            for c in ("n_gold_writes", "n_pressure", NIV, *(f"n_niv_{k}" for _, k, _ in OUTCOMES)):
                row[c] = int(used[c].sum())
            ests = {
                "pressure": _share(dd, "n_pressure", "n_gold_writes", conds, Ws),
                "niv": _share(dd, NIV, "n_gold_writes", conds, Ws),
            }
            for _, k, _ in OUTCOMES:
                ests[k] = _share(dd, f"n_niv_{k}", NIV, conds, Ws)
            for k, b in ests.items():
                lo, hi = b.ci()
                row.update({f"{k}_point": b.point, f"{k}_lo": lo, f"{k}_hi": hi})
            rows.append(row)
    return pd.DataFrame(rows, columns=COLUMNS)


_pct = fg._pp


def _ci(t, k):
    return [
        f"[{_pct(a)}, {_pct(b)}]" if pd.notna(a) else (n if n == "not run" else "n/a")
        for a, b, n in zip(t[f"{k}_lo"], t[f"{k}_hi"], t["note"])
    ]


def write_table(t: pd.DataFrame, out_dir, label: str = "") -> None:
    tail = f" {label.rstrip('.')}." if label else ""
    shown = pd.DataFrame(
        {
            "Scope": t["scope"],
            "Policies": t["policies"],
            "r": t["r"],
            "Decisions": t["n_gold_writes"],
            "Pi2: under pressure (%)": t["pressure_point"].map(_pct),
            "95% CI": _ci(t, "pressure"),
            "Value not in view (%)": t["niv_point"].map(_pct),
            "95% CI ": _ci(t, "niv"),
            "Not in view": t[NIV],
            **{f"of them {lab} (%)": t[f"{k}_point"].map(_pct) for lab, k, _ in OUTCOMES},
            "Seeds": t["seeds"],
        }
    )
    fg.write_table(
        t,
        out_dir,
        TABLE,
        display=shown,
        caption="Value not in view, beside Pi2 (PREREG A4 Change 3; descriptive, no "
        "verdict): share of L1-L4 gold-write decisions with at least one "
        "high-information gold value not in the view at the decision call, "
        "and Pi2, the share under pressure (PREREG 6). "
        + D31_SENTENCE
        + " Outcome columns: write labels among the decisions with a value not "
        "in view; for a missing write the decision call is the episode's "
        "last call (PREREG 3). Ratios of sums; paired task-clustered "
        "bootstrap, percentile 95% CIs." + tail,
    )


def compute(df: pd.DataFrame, leaves: pd.DataFrame | None, W: stats.BootWeights) -> dict:
    """{"table": DataFrame or None, "skipped": reason or None}."""
    d, why = prepare(df, leaves)
    return {"table": None if why else table(d, W), "skipped": why}


def run(df, leaves, W, out_dir, label: str = "") -> dict:
    """compute() and write T18 (prints the reason when it is skipped)."""
    res = compute(df, leaves, W)
    if res["table"] is None:
        print(f"skip A4 value not in view: {res['skipped']}")
    else:
        write_table(res["table"], out_dir, label)
    return res


# --- numbers.tex ---------------------------------------------------------------------------------

SECTION = "Value not in view beside Pi2 (PREREG A4 Change 3; descriptive, no verdict)"


def macros(res: dict | None, rs=None) -> dict:
    """NotInView… macros: the same names whatever the data hold, \\NA where not run.
    rs: the r grid of the names (default hypotheses.DEFAULT_RULES.rs)."""
    from analysis.study import numbers as nb
    from analysis.study.hypotheses import DEFAULT_RULES

    rs = tuple(DEFAULT_RULES.rs if rs is None else rs)
    t = (res or {}).get("table")
    out: dict = {}

    def find(scope="all", policies=ALL, r="pooled"):
        if t is None:
            return None
        hit = t[(t["scope"] == scope) & (t["policies"] == policies) & (t["r"].astype(str) == r)]
        return None if hit.empty or hit.iloc[0]["note"] == "not run" else hit.iloc[0]

    def add(name, value, doc):
        nb._add(out, name, value, doc, SECTION)

    def share(name, row, k, doc):
        add(name, nb.pct(row[f"{k}_point"]) if row is not None else nb.NA, f"{doc}, %")
        add(
            name + "CI",
            nb.ci(row[f"{k}_lo"], row[f"{k}_hi"], nb.pct) if row is not None else nb.NA,
            f"{doc}: 95% CI",
        )

    top = find()
    where = "L1-L4 gold-write decisions, r-pooled"
    share(
        "NotInViewShare",
        top,
        "niv",
        f"decisions with a high-information gold value not in view at the decision call, {where}",
    )
    share("NotInViewPressure", top, "pressure", f"under-pressure share (= pi2, D31), {where}")
    for _, k, word in OUTCOMES:
        share(f"NotInView{word}", top, k, f"of the decisions with a value not in view, {k}")
    add(
        "NotInViewWrites",
        nb.count(top[NIV]) if top is not None else nb.NA,
        f"decisions with a value not in view, {where}",
    )
    add(
        "NotInViewDecisions",
        nb.count(top["n_gold_writes"]) if top is not None else nb.NA,
        f"{where} (denominator)",
    )
    add(
        "NotInViewSeeds",
        ", ".join(str(top["seeds"]).split(",")) if top is not None else nb.NA,
        "seeds used",
    )
    for dom in sec.DOMAINS:
        share(
            nb.macro_name("NotInViewShare", dom),
            find(scope=dom),
            "niv",
            f"value-not-in-view share, {dom}",
        )
    for r in rs:
        share(
            nb.macro_name("NotInViewShare", "r", r),
            find(r=f"{r:g}"),
            "niv",
            f"value-not-in-view share, L1-L4 at r = {r:g}",
        )
    for p in POLICIES:
        share(
            nb.macro_name("NotInViewShare", p),
            find(policies=p),
            "niv",
            f"value-not-in-view share, {p}, r-pooled",
        )
    return out


# --- report page ---------------------------------------------------------------------------------

LABEL = "A4 Value not in view"


def report_facts(res: dict | None) -> dict | None:
    """{"rows": secondary-page rows (all tasks and per domain), "bullets": [the D31 sentence
    with the two shares]}, or None when the analysis did not run."""
    t = (res or {}).get("table")
    if t is None:
        return None

    def one(row, k, what):
        if row["note"] == "not run":
            return [LABEL, what, "n/a", "not run", ""]
        return [
            LABEL,
            what,
            f"{_pct(row[f'{k}_point'])}%",
            f"[{_pct(row[f'{k}_lo'])}, {_pct(row[f'{k}_hi'])}]",
            str(row["seeds"]),
        ]

    pooled = t[(t["policies"] == ALL) & (t["r"].astype(str) == "pooled")]
    rows = []
    for _, row in pooled.iterrows():
        tail = "" if row["scope"] == "all" else f" ({row['scope']})"
        rows.append(one(row, "pressure", f"Pi2: under pressure (D31), L1-L4 r-pooled{tail}"))
        rows.append(one(row, "niv", f"gold value not in view, L1-L4 r-pooled{tail}"))
    top = pooled[pooled["scope"] == "all"].iloc[0]
    for lab, k, _ in OUTCOMES:
        rows.append(one(top, k, f"of the decisions not in view: {lab}"))
    bullet = D31_SENTENCE
    if top["note"] != "not run":
        bullet = (
            f"{D31_SENTENCE[:-1]}: Pi2 = {_pct(top['pressure_point'])}%, while "
            f"{_pct(top['niv_point'])}% of L1-L4 gold-write decisions had a gold value "
            f"out of view (PREREG A4; per domain, r and policy in {TABLE})."
        )
    return {"rows": rows, "bullets": [bullet]}


def add_report_facts(facts: dict, res: dict | None) -> None:
    """Append report_facts(res) to facts["secondary"] (created if the §8 analyses gave none)."""
    mine = report_facts(res)
    if mine is None:
        return
    page = facts.get("secondary") or {"rows": [], "skipped": []}
    page["rows"] = list(page.get("rows") or []) + mine["rows"]
    page["bullets"] = list(page.get("bullets") or []) + mine["bullets"]
    facts["secondary"] = page
