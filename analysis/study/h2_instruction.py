"""Post-hoc H2 sensitivity by the run-independent instruction label (T24; fp4-35k.24).

Why. The primary H2 stratum (PREREG §3, §7.3; A9) is the per-episode label of the L0 run of the
same task and seed: a leaf is *dialogue* if its value occurs in any earlier customer turn
(harness/evaluation/provenance.episode_labels). That rule also accepts a customer who repeats an
ID the agent has just read out. In the seeds-1+2 L0 runs about 70% of the dialogue leaves are
values that are not in the customer's instructions at all (instruction label "tool"); and the L0
label depends on the L0 outcome (among those leaves the dialogue share is about 50% when the
write is correct and about 29% when it is wrong or missing, seed 2). So the dialogue stratum is
not a clean "customer-stated" stratum.

Status. Post hoc: written 2026-11-27 after seeds 1-2 outcomes and verdicts were seen (PREREG
A4). Descriptive only: no verdict, no Holm family, unadjusted p. The primary H2 (A9) and
hypotheses.json do not change. Every table caption says "Post hoc".

How it differs from T14 (secondary.py, PREREG §8 items 1-2). T14 keeps the per-episode labeller
and changes either the scoring (matched-only) or whose trace is labelled (each policy's own run).
Both labels are still outcome-dependent: they are read off a run in which the customer may echo
the agent. T24 replaces the labeller with labels that no run can move:

  instruction  leaves.csv instruction_label (provenance.instruction_labels): fixed by the task's
               user-scenario text and the gold-trajectory tool outputs, the same for every run.
               Mapping to the PREREG §3 strata: user, both -> dialogue (the value is in the
               customer's instructions, so the customer can state it unprompted; "both" is
               dialogue because the per-episode rule also puts a customer mention first);
               tool -> record-only (the value exists only in records); derived -> dropped
               (as PREREG §3 drops derived leaves).

Statistics: e_rec = Err_rec(L2) − Err_rec(L3), e_dia = Err_dia(L3) − Err_dia(L2),
I = (e_rec + e_dia)/2, stratum error rates as ratios of sums over high-information leaves,
primary scoring (a missing write's leaves are wrong); all tasks and per domain, r-pooled and at
each r; L2 vs L3 on the seeds where both are complete (U15). Machinery as everywhere else
(PREREG §4): the analysis' own bootstrap W (seed 20261207, 2,000 replicates in the study),
percentile 95% CIs. The primary row (episodes.csv n_rec … wrong_dia, = hypotheses.json) is
shown beside them as the reference.

Echo diagnostics (L0 episodes of the analysed seeds, high-information leaves), per seed and
pooled: L0 dialogue leaves; of them "echoes" (instruction label tool); the echo share
(= \\DialogueEchoShare); the tool-label leaves and their dialogue share, overall and by write
label (correct vs wrong-argument or missing: the outcome dependence); the agreement of each
policy's own label with the L0 label (non-L0 runs) and of the instruction stratum with the L0
stratum (L0 runs, derived dropped on both sides).

Outputs: tables/T24_h2_instruction and T24_dialogue_echo (.csv, .tex, .md); numbers.tex macros
HTwoInstr{ERec,EDia,I}{Point,CI,Lo,Hi,PRaw,Seeds}, HTwoInstrI (= the point), DialogueEchoShare (pooled; and SeedOne … SeedThree), DialogueEchoLeaves,
DialogueLeavesLZero, ToolLeavesDialogueShare, ToolLeavesDialogueShareCorrect / NotCorrect,
OwnLZeroAgreement, InstrLZeroAgreement; scope.json "h2_instruction".
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from analysis.study import figures as fg
from analysis.study import secondary as sec
from analysis.study import stats

C = stats.Cond
TABLE = "T24_h2_instruction"
ECHO_TABLE = "T24_dialogue_echo"
SECTION = "H2 instruction-label sensitivity (post hoc, fp4-35k.24; no verdict)"
NOTE = "post hoc (after seeds 1-2 outcomes, PREREG A4); no verdict; unadjusted p"
INSTRUCTION_STRATUM = {
    "user": "dialogue",
    "both": "dialogue",
    "tool": "record-only",
    "derived": None,
}
ECHO_LABEL = "tool"
INSTR = ("wrong_rec_instr", "n_rec_instr", "wrong_dia_instr", "n_dia_instr")
# (key, label, kind, (wrong_rec, n_rec, wrong_dia, n_dia))
VARIANTS = (
    (
        "primary",
        "reference: L0-run label (= e_rec, e_dia, I/A9 in hypotheses.json)",
        "primary (reference)",
        ("wrong_rec", "n_rec", "wrong_dia", "n_dia"),
    ),
    (
        "instruction",
        "instruction label: user/both = dialogue, tool = record-only (run-independent)",
        "post-hoc sensitivity",
        INSTR,
    ),
)
H2_STATS = ("e_rec", "e_dia", "I")
MACRO = {"instruction": "HTwoInstr"}
STAT_MACRO = {"e_rec": "ERec", "e_dia": "EDia", "I": "I"}
MACRO_SEEDS = (1, 2, 3)
LEAF_NEEDS = (
    "episode_id",
    "gold_index",
    "leaf_index",
    "write_label",
    "right_primary",
    "low_info",
    "provenance_l0",
)


# --- per-episode columns -------------------------------------------------------------------------


def _counts(out: pd.DataFrame, hi: pd.DataFrame, stratum: pd.Series, suffix: str) -> None:
    """n_/wrong_{rec,dia}_<suffix>: high-information leaves per episode in each stratum."""
    for suf, label in fg.STRATA.items():
        part = hi[(stratum == label).to_numpy()]
        n = part.groupby("episode_id").size()
        w = (~part["right_primary"].astype(bool)).groupby(part["episode_id"]).sum()
        out[f"n_{suf}_{suffix}"] = sec._per_episode(out, n).astype(int)
        out[f"wrong_{suf}_{suffix}"] = sec._per_episode(out, w).astype(int)


def _leaves(df: pd.DataFrame, leaves: pd.DataFrame) -> pd.DataFrame:
    """High-information leaves of df's episodes with domain/task/seed/policy and booleans."""
    cols = [c for c in (*LEAF_NEEDS, "instruction_label", "provenance") if c in leaves.columns]
    lv = leaves[cols].copy()
    lv = lv[lv["episode_id"].isin(set(df["episode_id"]))]
    for c in ("right_primary", "low_info"):
        lv[c] = sec._bool(lv[c])
    if lv["low_info"].isna().any() or lv["right_primary"].isna().any():
        raise ValueError("leaves.csv: low_info and right_primary must be True or False")
    lv = lv[~lv["low_info"].astype(bool)]
    meta = df.set_index("episode_id")[["domain", "task", "seed", "policy"]]
    return lv.join(meta, on="episode_id").reset_index(drop=True)


def prepare(df: pd.DataFrame, leaves: pd.DataFrame | None) -> tuple[pd.DataFrame, dict]:
    """df plus n_/wrong_{rec,dia}_instr, and {part: reason} for the parts that cannot run
    ("instruction", "echo")."""
    out = df.copy()
    skipped = {}
    if leaves is None:
        return out, {"instruction": "no eval/leaves.csv", "echo": "no eval/leaves.csv"}
    absent = [c for c in LEAF_NEEDS if c not in leaves.columns]
    if absent:
        why = f"leaves.csv lacks {', '.join(absent)}"
        return out, {"instruction": why, "echo": why}
    lv = _leaves(df, leaves)
    if "instruction_label" in lv.columns:
        bad = set(lv["instruction_label"].dropna()) - set(INSTRUCTION_STRATUM)
        if bad:
            raise ValueError(f"unknown instruction labels {sorted(bad)}")
        _counts(out, lv, lv["instruction_label"].map(INSTRUCTION_STRATUM), "instr")
    else:
        skipped["instruction"] = skipped["echo"] = "leaves.csv lacks instruction_label"
    return out, skipped


# --- H2 statistics -------------------------------------------------------------------------------

H2_COLUMNS = [
    "variant",
    "analysis",
    "kind",
    "scope",
    "r",
    "statistic",
    "point",
    "ci_lo",
    "ci_hi",
    "p",
    "seeds",
    "n_leaves_rec",
    "n_leaves_dia",
    "note",
]


def h2_table(df: pd.DataFrame, W: stats.BootWeights) -> pd.DataFrame:
    """e_rec, e_dia, I for every variant whose columns df has, all tasks and per domain,
    r-pooled and at each r (as secondary.h2_table)."""
    rs = fg.r_values(df)
    rows = []
    for key, label, kind, (wr, nr, wd, nd) in VARIANTS:
        if any(c not in df.columns for c in (wr, nr, wd, nd)):
            continue
        for scope in sec._scopes(df):
            sub, Ws = sec._scope(df, W, scope)
            for r in (rs, *rs):
                conds = [C("L2", r), C("L3", r)]
                base = {
                    "variant": key,
                    "analysis": label,
                    "kind": kind,
                    "scope": scope,
                    "r": sec._r_label(r),
                }
                d, seeds = sec._seeded(sub, Ws, conds)
                if d is None:
                    rows += [{**base, "statistic": s, "note": "not run"} for s in H2_STATS]
                    continue
                m_rec, s_rec = stats.boot_means(d, wr, conds, Ws, den=nr)
                m_dia, s_dia = stats.boot_means(d, wd, conds, Ws, den=nd)
                e_rec, e_dia = m_rec - s_rec, s_dia - m_dia
                inter = (e_rec + e_dia) * 0.5
                used = sec._rows_of(d, conds)
                n = {"n_leaves_rec": int(used[nr].sum()), "n_leaves_dia": int(used[nd].sum())}
                note = "reference (PREREG 7.3)" if key == "primary" else NOTE
                for s, b in zip(H2_STATS, (e_rec, e_dia, inter)):
                    rows.append(
                        {
                            **base,
                            "statistic": s,
                            **sec._ci(b),
                            "p": b.p_two_sided(),
                            "seeds": seeds,
                            **n,
                            "note": note,
                        }
                    )
    return pd.DataFrame(rows, columns=H2_COLUMNS)


# --- echo diagnostics ----------------------------------------------------------------------------

ECHO_COLUMNS = [
    "scope",
    "n_l0_leaves",
    "n_l0_dialogue",
    "n_echo",
    "echo_share",
    "n_tool",
    "tool_dialogue_share",
    "n_tool_correct",
    "tool_dialogue_share_correct",
    "n_tool_not_correct",
    "tool_dialogue_share_not_correct",
    "own_l0_agreement",
    "n_own",
    "instr_l0_agreement",
    "n_instr",
]


def _share(x: pd.Series) -> float:
    return float(x.mean()) if len(x) else np.nan


def echo_table(df: pd.DataFrame, leaves: pd.DataFrame) -> pd.DataFrame:
    """The diagnostics of the module docstring, per analysed seed and pooled ("all")."""
    lv = _leaves(df, leaves)
    rows = []
    for scope in ["all"] + [f"seed {int(s)}" for s in sorted(lv["seed"].unique())]:
        part = lv if scope == "all" else lv[lv["seed"] == int(scope.split()[1])]
        l0 = part[part["policy"] == "L0"]
        dia = l0["provenance_l0"] == "dialogue"
        tool = l0[l0["instruction_label"] == ECHO_LABEL]
        tdia = tool["provenance_l0"] == "dialogue"
        ok = (tool["write_label"] == "correct").to_numpy()
        n_echo = int((dia & (l0["instruction_label"] == ECHO_LABEL)).sum())
        row = {
            "scope": scope,
            "n_l0_leaves": len(l0),
            "n_l0_dialogue": int(dia.sum()),
            "n_echo": n_echo,
            "echo_share": n_echo / dia.sum() if dia.sum() else np.nan,
            "n_tool": len(tool),
            "tool_dialogue_share": _share(tdia),
            "n_tool_correct": int(ok.sum()),
            "tool_dialogue_share_correct": _share(tdia[ok]),
            "n_tool_not_correct": int((~ok).sum()),
            "tool_dialogue_share_not_correct": _share(tdia[~ok]),
        }
        if "provenance" in part.columns:
            nl0 = part[(part["policy"] != "L0") & part["provenance_l0"].notna()]
            row["own_l0_agreement"] = _share(nl0["provenance"] == nl0["provenance_l0"])
            row["n_own"] = len(nl0)
        st = l0["instruction_label"].map(INSTRUCTION_STRATUM)
        keep = st.notna() & l0["provenance_l0"].isin(list(fg.STRATA.values()))
        row["instr_l0_agreement"] = _share(st[keep] == l0["provenance_l0"][keep])
        row["n_instr"] = int(keep.sum())
        rows.append(row)
    return pd.DataFrame(rows, columns=ECHO_COLUMNS)


# --- tables, run, status -------------------------------------------------------------------------

_pct = fg._pp


def write_tables(res: dict, out_dir, label: str = "") -> None:
    tail = f" {label.rstrip('.')}." if label else ""
    t = res.get("h2")
    if t is not None:
        shown = pd.DataFrame(
            {
                "Analysis": t["analysis"],
                "Scope": t["scope"],
                "r": t["r"],
                "Statistic": t["statistic"],
                "Estimate (pp)": t["point"].map(sec._pp),
                "95% CI (pp)": sec._ci_text(t),
                "p (unadj.)": t["p"].map(sec._pv),
                "Leaves rec": t["n_leaves_rec"],
                "Leaves dia": t["n_leaves_dia"],
                "Seeds": t["seeds"],
            }
        )
        fg.write_table(
            t,
            out_dir,
            TABLE,
            display=shown,
            caption="Post hoc H2 sensitivity (fp4-35k.24; written after seeds 1-2 "
            "outcomes were seen, PREREG A4; no verdict, unadjusted p): H2 "
            "strata by the run-independent instruction label (user/both = "
            "dialogue, tool = record-only, derived dropped), beside the "
            "primary L0-run label. e_rec = Err_rec(L2) - Err_rec(L3), e_dia = "
            "Err_dia(L3) - Err_dia(L2), I = (e_rec + e_dia)/2; "
            "high-information leaves, primary scoring, ratios of sums; "
            "same bootstrap W, percentile 95% CIs." + tail,
        )
    e = res.get("echo")
    if e is not None:
        shown = pd.DataFrame(
            {
                "Scope": e["scope"],
                "L0 dialogue leaves": e["n_l0_dialogue"],
                "Echoes (tool label)": e["n_echo"],
                "Echo share (%)": e["echo_share"].map(_pct),
                "Tool-label leaves": e["n_tool"],
                "Dialogue share of tool (%)": e["tool_dialogue_share"].map(_pct),
                "... write correct (%)": e["tool_dialogue_share_correct"].map(_pct),
                "... wrong/missing (%)": e["tool_dialogue_share_not_correct"].map(_pct),
                "Own = L0 label (%)": e["own_l0_agreement"].map(_pct),
                "Instr. = L0 stratum (%)": e["instr_l0_agreement"].map(_pct),
            }
        )
        fg.write_table(
            e,
            out_dir,
            ECHO_TABLE,
            display=shown,
            caption="Post hoc diagnostics of the H2 dialogue stratum (fp4-35k.24; no "
            "verdict): L0 runs, high-information leaves. Echoes are L0 "
            "dialogue leaves whose value is not in the customer's "
            "instructions (instruction label tool). Own = L0: non-L0 "
            "runs." + tail,
        )


def compute(df, leaves, W) -> dict:
    d, skipped = prepare(df, leaves)
    out = {"skipped": skipped, "seeds": sorted(int(s) for s in df["seed"].unique())}
    out["h2"] = None if "instruction" in skipped else h2_table(d, W)
    out["echo"] = None if "echo" in skipped else echo_table(df, leaves)
    return out


def run(df, leaves, W, out_dir, label: str = "") -> dict:
    """compute() and write the tables; prints the all-tasks r-pooled I of each variant."""
    res = compute(df, leaves, W)
    write_tables(res, out_dir, label)
    t = res["h2"]
    if t is not None:
        pooled = t[(t["scope"] == "all") & (t["r"] == "pooled") & (t["statistic"] == "I")]
        txt = "; ".join(
            f"{v} I = {sec._pp(p)} pp [{sec._pp(lo)}, {sec._pp(hi)}]"
            for v, p, lo, hi in zip(
                pooled["variant"], pooled["point"], pooled["ci_lo"], pooled["ci_hi"]
            )
        )
        print(f"H2 instruction-label sensitivity (post hoc, no verdict): {txt} (tables/{TABLE})")
    for k, why in res["skipped"].items():
        print(f"skip H2 instruction-label sensitivity {k}: {why}")
    return res


def status(res: dict) -> dict:
    """The scope.json record."""
    t = res.get("h2")
    return {
        "rows": 0 if t is None else len(t),
        "variants": [] if t is None else sorted(set(t["variant"])),
        "mapping": {k: v or "dropped" for k, v in INSTRUCTION_STRATUM.items()},
        "skipped": dict(res.get("skipped", {})),
    }


# --- numbers.tex ---------------------------------------------------------------------------------


def macros(res: dict | None, prefix: str = "") -> dict:
    """numbers.tex macros; the same names whatever the data hold, \\NA where not run."""
    from analysis.study import numbers as nb

    res = res or {}
    out: dict = {}

    def add(name, value, doc):
        nb._add(out, prefix + name, value, doc, SECTION)

    t = res.get("h2")
    for key in MACRO:
        for s in H2_STATS:
            row = None
            if t is not None:
                hit = t[
                    (t["variant"] == key)
                    & (t["scope"] == "all")
                    & (t["r"] == "pooled")
                    & (t["statistic"] == s)
                ]
                row = None if hit.empty or hit.iloc[0]["note"] == "not run" else hit.iloc[0]
            base, doc = MACRO[key] + STAT_MACRO[s], f"post hoc H2 {key} label: {s}, r-pooled"
            add(base + "Point", nb.NA if row is None else nb.pct(row["point"]), doc + ", pp")
            if s == "I":
                add(base, nb.NA if row is None else nb.pct(row["point"]), doc + ", pp (= Point)")
            add(
                base + "CI",
                nb.NA if row is None else nb.ci(row["ci_lo"], row["ci_hi"], nb.pct),
                doc + ": 95% CI",
            )
            add(base + "Lo", nb.NA if row is None else nb.pct(row["ci_lo"]), doc + ": CI low")
            add(base + "Hi", nb.NA if row is None else nb.pct(row["ci_hi"]), doc + ": CI high")
            add(
                base + "PRaw",
                nb.NA if row is None else nb.pval(row["p"]),
                doc + ": unadjusted two-sided p",
            )
            add(
                base + "Seeds",
                nb.NA
                if row is None or not isinstance(row["seeds"], str)
                else ", ".join(row["seeds"].split(",")),
                doc + ": seeds used",
            )

    e = res.get("echo")
    rows = {} if e is None else {r["scope"]: r for _, r in e.iterrows()}
    a = rows.get("all")

    def val(row, col, fmt):
        return nb.NA if row is None or pd.isna(row[col]) else fmt(row[col])

    add(
        "DialogueEchoShare",
        val(a, "echo_share", nb.pct),
        "share of L0 dialogue leaves (high-info) whose value is not in the instructions "
        "(instruction label tool), analysed seeds pooled, %",
    )
    for s in MACRO_SEEDS:
        add(
            nb.macro_name("DialogueEchoShareSeed", s),
            val(rows.get(f"seed {s}"), "echo_share", nb.pct),
            f"the same, seed {s} (n/a if not analysed), %",
        )
    add("DialogueEchoLeaves", val(a, "n_echo", nb.count), "L0 dialogue leaves with label tool")
    add("DialogueLeavesLZero", val(a, "n_l0_dialogue", nb.count), "L0 dialogue leaves")
    add(
        "ToolLeavesDialogueShare",
        val(a, "tool_dialogue_share", nb.pct),
        "L0 tool-label leaves labelled dialogue, %",
    )
    add(
        "ToolLeavesDialogueShareCorrect",
        val(a, "tool_dialogue_share_correct", nb.pct),
        "... among leaves of correct writes, %",
    )
    add(
        "ToolLeavesDialogueShareNotCorrect",
        val(a, "tool_dialogue_share_not_correct", nb.pct),
        "... among leaves of wrong-argument or missing writes, %",
    )
    add(
        "OwnLZeroAgreement",
        val(a, "own_l0_agreement", nb.pct),
        "own-trace label = L0-run label, non-L0 runs, high-info leaves, %",
    )
    add(
        "InstrLZeroAgreement",
        val(a, "instr_l0_agreement", nb.pct),
        "instruction stratum = L0-run stratum, L0 runs, non-derived high-info leaves, %",
    )
    return out
