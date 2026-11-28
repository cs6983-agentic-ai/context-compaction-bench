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
  strict       optional: the L0-run label with a stricter dialogue rule: a customer turn counts
               only if it comes before the value's first LIVE appearance in an agent message
               (text or tool-call arguments) or a tool output; the preload (every message
               before the first customer turn) does not count, since the customer never sees
               it. Otherwise the standard rule (record-only if in a successful read output
               before the cutoff, else derived). It needs the L0 histories, so it is computed
               from the logged sims by `python -m analysis.study.h2_instruction` into a CSV and
               passed to the analysis with --h2-strict-labels; without it the strict rows and
               macros are \\NA.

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
HTwoInstr{ERec,EDia,I}{Point,CI,Lo,Hi,PRaw,Seeds}, HTwoInstrI (= the point), the same with
HTwoStrict, DialogueEchoShare (pooled; and SeedOne … SeedThree), DialogueEchoLeaves,
DialogueLeavesLZero, ToolLeavesDialogueShare, ToolLeavesDialogueShareCorrect / NotCorrect,
OwnLZeroAgreement, InstrLZeroAgreement; scope.json "h2_instruction".
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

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
INSTRUCTION_STRATUM = {"user": "dialogue", "both": "dialogue", "tool": "record-only",
                       "derived": None}
ECHO_LABEL = "tool"
KEY = ["domain", "task", "seed", "gold_index", "leaf_index"]
STRICT_COLUMN = "provenance_l0_strict"
INSTR = ("wrong_rec_instr", "n_rec_instr", "wrong_dia_instr", "n_dia_instr")
STRICT = ("wrong_rec_strict", "n_rec_strict", "wrong_dia_strict", "n_dia_strict")
# (key, label, kind, (wrong_rec, n_rec, wrong_dia, n_dia))
VARIANTS = (
    ("primary", "reference: L0-run label (= e_rec, e_dia, I/A9 in hypotheses.json)",
     "primary (reference)", ("wrong_rec", "n_rec", "wrong_dia", "n_dia")),
    ("instruction", "instruction label: user/both = dialogue, tool = record-only "
                    "(run-independent)", "post-hoc sensitivity", INSTR),
    ("strict", "strict L0 label: a customer turn counts only before the value's first live "
               "agent/tool appearance", "post-hoc sensitivity", STRICT),
)
H2_STATS = ("e_rec", "e_dia", "I")
MACRO = {"instruction": "HTwoInstr", "strict": "HTwoStrict"}
STAT_MACRO = {"e_rec": "ERec", "e_dia": "EDia", "I": "I"}
MACRO_SEEDS = (1, 2, 3)
LEAF_NEEDS = ("episode_id", "gold_index", "leaf_index", "write_label", "right_primary",
              "low_info", "provenance_l0")


# --- per-episode columns -------------------------------------------------------------------------

def _counts(out: pd.DataFrame, hi: pd.DataFrame, stratum: pd.Series, suffix: str) -> None:
    """n_/wrong_{rec,dia}_<suffix>: high-information leaves per episode in each stratum."""
    for suf, label in fg.STRATA.items():
        part = hi[(stratum == label).to_numpy()]
        n = part.groupby("episode_id").size()
        w = (~part["right_primary"].astype(bool)).groupby(part["episode_id"]).sum()
        out[f"n_{suf}_{suffix}"] = sec._per_episode(out, n).astype(int)
        out[f"wrong_{suf}_{suffix}"] = sec._per_episode(out, w).astype(int)


def read_strict(path) -> pd.DataFrame:
    """The strict-labels CSV (KEY + provenance_l0_strict), task as text."""
    t = pd.read_csv(path, dtype={"task": str})
    absent = [c for c in (*KEY, STRICT_COLUMN) if c not in t.columns]
    if absent:
        raise ValueError(f"{path}: strict labels lack {', '.join(absent)}")
    bad = set(t[STRICT_COLUMN].dropna()) - set(fg._PROVENANCE)
    if bad:
        raise ValueError(f"{path}: unknown strict labels {sorted(bad)}")
    return t[[*KEY, STRICT_COLUMN]]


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


def prepare(df: pd.DataFrame, leaves: pd.DataFrame | None,
            strict: pd.DataFrame | None = None) -> tuple[pd.DataFrame, dict]:
    """df plus n_/wrong_{rec,dia}_instr (and _strict given strict labels), and {part: reason}
    for the parts that cannot run ("instruction", "strict", "echo")."""
    out = df.copy()
    skipped = {}
    if strict is None:
        skipped["strict"] = "no --h2-strict-labels file (python -m analysis.study.h2_instruction)"
    if leaves is None:
        return out, {**skipped, "instruction": "no eval/leaves.csv",
                     "strict": skipped.get("strict", "no eval/leaves.csv"),
                     "echo": "no eval/leaves.csv"}
    absent = [c for c in LEAF_NEEDS if c not in leaves.columns]
    if absent:
        why = f"leaves.csv lacks {', '.join(absent)}"
        return out, {"instruction": why, "strict": why, "echo": why}
    lv = _leaves(df, leaves)
    if "instruction_label" in lv.columns:
        bad = set(lv["instruction_label"].dropna()) - set(INSTRUCTION_STRATUM)
        if bad:
            raise ValueError(f"unknown instruction labels {sorted(bad)}")
        _counts(out, lv, lv["instruction_label"].map(INSTRUCTION_STRATUM), "instr")
    else:
        skipped["instruction"] = skipped["echo"] = "leaves.csv lacks instruction_label"
    if strict is not None:
        s = strict.copy()
        s["task"], s["seed"] = s["task"].astype(str), s["seed"].astype(int)
        j = lv.merge(s, on=KEY, how="left", validate="many_to_one")
        if j[STRICT_COLUMN].isna().any():
            n = int(j[STRICT_COLUMN].isna().sum())
            skipped["strict"] = f"strict labels miss {n} high-information leaves"
        else:
            _counts(out, j, j[STRICT_COLUMN], "strict")
    return out, skipped


# --- H2 statistics -------------------------------------------------------------------------------

H2_COLUMNS = ["variant", "analysis", "kind", "scope", "r", "statistic", "point", "ci_lo",
              "ci_hi", "p", "seeds", "n_leaves_rec", "n_leaves_dia", "note"]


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
                base = {"variant": key, "analysis": label, "kind": kind, "scope": scope,
                        "r": sec._r_label(r)}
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
                    rows.append({**base, "statistic": s, **sec._ci(b), "p": b.p_two_sided(),
                                 "seeds": seeds, **n, "note": note})
    return pd.DataFrame(rows, columns=H2_COLUMNS)


# --- echo diagnostics ----------------------------------------------------------------------------

ECHO_COLUMNS = ["scope", "n_l0_leaves", "n_l0_dialogue", "n_echo", "echo_share", "n_tool",
                "tool_dialogue_share", "n_tool_correct", "tool_dialogue_share_correct",
                "n_tool_not_correct", "tool_dialogue_share_not_correct", "own_l0_agreement",
                "n_own", "instr_l0_agreement", "n_instr"]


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
        row = {"scope": scope, "n_l0_leaves": len(l0), "n_l0_dialogue": int(dia.sum()),
               "n_echo": n_echo, "echo_share": n_echo / dia.sum() if dia.sum() else np.nan,
               "n_tool": len(tool), "tool_dialogue_share": _share(tdia),
               "n_tool_correct": int(ok.sum()), "tool_dialogue_share_correct": _share(tdia[ok]),
               "n_tool_not_correct": int((~ok).sum()),
               "tool_dialogue_share_not_correct": _share(tdia[~ok])}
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


# --- strict L0 label (from the logged histories) -------------------------------------------------

def strict_labels(history: list[dict], leaves, cutoffs: dict, write_tools) -> list[dict]:
    """Standard and strict per-episode labels of one episode's leaves.

    history: bridge dicts (provenance.history_of); leaves: (gold_index, leaf_index, value);
    cutoffs: {gold_index: message index of the matched agent call, or None = episode end}.
    label  = provenance.episode_labels' rule: dialogue if a customer turn before the cutoff
             holds the value (paraphrases included); else record-only if a successful read-tool
             output before the cutoff does (preload included); else derived.
    strict = the same, but a customer turn counts only if it comes before the value's first
             live appearance in any agent message (text or tool-call arguments) or tool
             output; live = from the first customer turn on (the preload does not count).
    """
    from harness.evaluation.provenance import MessageValues

    mv = [MessageValues(m) for m in history]
    roles = [m.get("role") for m in history]
    first_user = next((i for i, r in enumerate(roles) if r == "user"), len(history))
    users = [i for i, r in enumerate(roles) if r == "user"]
    agentish = [i for i, r in enumerate(roles) if i >= first_user and r in ("assistant", "tool")]
    records = [i for i, m in enumerate(history)
               if m.get("role") == "tool" and m.get("name") not in write_tools
               and not m.get("_error", m.get("error", False))]
    rows = []
    for g, k, value in leaves:
        cut = len(history) if cutoffs.get(g) is None else cutoffs[g]
        said = [i for i in users if i < cut and mv[i].holds(value)]
        rec = any(mv[i].holds(value) for i in records if i < cut)
        seen = next((i for i in agentish if mv[i].holds(value)), len(history))
        other = "record-only" if rec else "derived"
        rows.append({"gold_index": g, "leaf_index": k,
                     "label": "dialogue" if said else other,
                     "strict": "dialogue" if any(i < seen for i in said) else other})
    return rows


def _eval_csv(run: Path, name: str) -> pd.DataFrame:
    return pd.read_csv(run / "eval" / f"{name}.csv", dtype={"task": str}, low_memory=False)


def strict_run(run: Path) -> pd.DataFrame:
    """Strict labels of every L0 leaf of one run folder (needs episodes/<id>.sim.json.gz and
    eval/{leaves,gold_writes,agent_writes}.csv). Also checks that the standard label
    reproduces leaves.csv provenance on every leaf; columns KEY, provenance_l0_strict,
    provenance_check."""
    from harness.evaluation.provenance import history_of
    from harness.tau2_adapter import WRITE_TOOLS, load_simulation

    lv, gw, aw = (_eval_csv(run, n) for n in ("leaves", "gold_writes", "agent_writes"))
    lv, gw, aw = (t[t["policy"] == "L0"] for t in (lv, gw, aw))
    msg = {(e, int(c)): int(m) for e, c, m in
           zip(aw["episode_id"], aw["call_index"], aw["message_index"])}
    rows = []
    for eid, part in lv.groupby("episode_id", sort=True):
        g = gw[gw["episode_id"] == eid]
        cut = {int(gi): None if lab == "missing" else msg[(eid, int(ci))]
               for gi, lab, ci in zip(g["gold_index"], g["label"], g["agent_call_index"])}
        sim = load_simulation(str(run / "episodes" / f"{eid}.sim.json.gz"))
        first = part.iloc[0]
        got = strict_labels(history_of(sim),
                            [(int(a), int(b), json.loads(v)) for a, b, v in
                             zip(part["gold_index"], part["leaf_index"], part["gold_value"])],
                            cut, WRITE_TOOLS[first["domain"]])
        for (_, leaf), lab in zip(part.iterrows(), got):
            rows.append({"domain": leaf["domain"], "task": str(leaf["task"]),
                         "seed": int(leaf["seed"]), "gold_index": lab["gold_index"],
                         "leaf_index": lab["leaf_index"], STRICT_COLUMN: lab["strict"],
                         "provenance_check": lab["label"] == leaf["provenance"]})
    return pd.DataFrame(rows, columns=[*KEY, STRICT_COLUMN, "provenance_check"])


# --- tables, run, status -------------------------------------------------------------------------

def _pct(x) -> str:
    return "" if pd.isna(x) else f"{x * 100:.1f}"


def write_tables(res: dict, out_dir, label: str = "") -> None:
    tail = f" {label.rstrip('.')}." if label else ""
    t = res.get("h2")
    if t is not None:
        shown = pd.DataFrame({
            "Analysis": t["analysis"], "Scope": t["scope"], "r": t["r"],
            "Statistic": t["statistic"], "Estimate (pp)": t["point"].map(sec._pp),
            "95% CI (pp)": sec._ci_text(t), "p (unadj.)": t["p"].map(sec._pv),
            "Leaves rec": t["n_leaves_rec"], "Leaves dia": t["n_leaves_dia"],
            "Seeds": t["seeds"]})
        fg.write_table(t, out_dir, TABLE, display=shown,
                       caption="Post hoc H2 sensitivity (fp4-35k.24; written after seeds 1-2 "
                               "outcomes were seen, PREREG A4; no verdict, unadjusted p): H2 "
                               "strata by the run-independent instruction label (user/both = "
                               "dialogue, tool = record-only, derived dropped) and, if given, "
                               "a strict L0 label (a customer turn counts only before the "
                               "value's first live agent/tool appearance), beside the primary "
                               "L0-run label. e_rec = Err_rec(L2) - Err_rec(L3), e_dia = "
                               "Err_dia(L3) - Err_dia(L2), I = (e_rec + e_dia)/2; "
                               "high-information leaves, primary scoring, ratios of sums; "
                               "same bootstrap W, percentile 95% CIs." + tail)
    e = res.get("echo")
    if e is not None:
        shown = pd.DataFrame({
            "Scope": e["scope"], "L0 dialogue leaves": e["n_l0_dialogue"],
            "Echoes (tool label)": e["n_echo"], "Echo share (%)": e["echo_share"].map(_pct),
            "Tool-label leaves": e["n_tool"],
            "Dialogue share of tool (%)": e["tool_dialogue_share"].map(_pct),
            "... write correct (%)": e["tool_dialogue_share_correct"].map(_pct),
            "... wrong/missing (%)": e["tool_dialogue_share_not_correct"].map(_pct),
            "Own = L0 label (%)": e["own_l0_agreement"].map(_pct),
            "Instr. = L0 stratum (%)": e["instr_l0_agreement"].map(_pct)})
        fg.write_table(e, out_dir, ECHO_TABLE, display=shown,
                       caption="Post hoc diagnostics of the H2 dialogue stratum (fp4-35k.24; no "
                               "verdict): L0 runs, high-information leaves. Echoes are L0 "
                               "dialogue leaves whose value is not in the customer's "
                               "instructions (instruction label tool). Own = L0: non-L0 "
                               "runs." + tail)


def compute(df, leaves, W, strict: pd.DataFrame | None = None) -> dict:
    d, skipped = prepare(df, leaves, strict)
    out = {"skipped": skipped, "seeds": sorted(int(s) for s in df["seed"].unique())}
    out["h2"] = None if "instruction" in skipped else h2_table(d, W)
    out["echo"] = None if "echo" in skipped else echo_table(df, leaves)
    return out


def run(df, leaves, W, out_dir, label: str = "", strict_path=None) -> dict:
    """compute() and write the tables; prints the all-tasks r-pooled I of each variant."""
    res = compute(df, leaves, W, None if strict_path is None else read_strict(strict_path))
    write_tables(res, out_dir, label)
    t = res["h2"]
    if t is not None:
        pooled = t[(t["scope"] == "all") & (t["r"] == "pooled") & (t["statistic"] == "I")]
        txt = "; ".join(f"{v} I = {sec._pp(p)} pp [{sec._pp(lo)}, {sec._pp(hi)}]"
                        for v, p, lo, hi in zip(pooled["variant"], pooled["point"],
                                                pooled["ci_lo"], pooled["ci_hi"]))
        print(f"H2 instruction-label sensitivity (post hoc, no verdict): {txt} "
              f"(tables/{TABLE})")
    for k, why in res["skipped"].items():
        print(f"skip H2 instruction-label sensitivity {k}: {why}")
    return res


def status(res: dict) -> dict:
    """The scope.json record."""
    t = res.get("h2")
    return {"rows": 0 if t is None else len(t),
            "variants": [] if t is None else sorted(set(t["variant"])),
            "mapping": {k: v or "dropped" for k, v in INSTRUCTION_STRATUM.items()},
            "skipped": dict(res.get("skipped", {}))}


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
                hit = t[(t["variant"] == key) & (t["scope"] == "all") & (t["r"] == "pooled")
                        & (t["statistic"] == s)]
                row = None if hit.empty or hit.iloc[0]["note"] == "not run" else hit.iloc[0]
            base, doc = MACRO[key] + STAT_MACRO[s], f"post hoc H2 {key} label: {s}, r-pooled"
            add(base + "Point", nb.NA if row is None else nb.pct(row["point"]), doc + ", pp")
            if s == "I":
                add(base, nb.NA if row is None else nb.pct(row["point"]), doc + ", pp (= Point)")
            add(base + "CI", nb.NA if row is None else nb.ci(row["ci_lo"], row["ci_hi"], nb.pct),
                doc + ": 95% CI")
            add(base + "Lo", nb.NA if row is None else nb.pct(row["ci_lo"]), doc + ": CI low")
            add(base + "Hi", nb.NA if row is None else nb.pct(row["ci_hi"]), doc + ": CI high")
            add(base + "PRaw", nb.NA if row is None else nb.pval(row["p"]),
                doc + ": unadjusted two-sided p")
            add(base + "Seeds", nb.NA if row is None or not isinstance(row["seeds"], str)
                else ", ".join(row["seeds"].split(",")), doc + ": seeds used")

    e = res.get("echo")
    rows = {} if e is None else {r["scope"]: r for _, r in e.iterrows()}
    a = rows.get("all")

    def val(row, col, fmt):
        return nb.NA if row is None or pd.isna(row[col]) else fmt(row[col])

    add("DialogueEchoShare", val(a, "echo_share", nb.pct),
        "share of L0 dialogue leaves (high-info) whose value is not in the instructions "
        "(instruction label tool), analysed seeds pooled, %")
    for s in MACRO_SEEDS:
        add(nb.macro_name("DialogueEchoShareSeed", s), val(rows.get(f"seed {s}"), "echo_share",
                                                           nb.pct),
            f"the same, seed {s} (n/a if not analysed), %")
    add("DialogueEchoLeaves", val(a, "n_echo", nb.count), "L0 dialogue leaves with label tool")
    add("DialogueLeavesLZero", val(a, "n_l0_dialogue", nb.count), "L0 dialogue leaves")
    add("ToolLeavesDialogueShare", val(a, "tool_dialogue_share", nb.pct),
        "L0 tool-label leaves labelled dialogue, %")
    add("ToolLeavesDialogueShareCorrect", val(a, "tool_dialogue_share_correct", nb.pct),
        "... among leaves of correct writes, %")
    add("ToolLeavesDialogueShareNotCorrect", val(a, "tool_dialogue_share_not_correct", nb.pct),
        "... among leaves of wrong-argument or missing writes, %")
    add("OwnLZeroAgreement", val(a, "own_l0_agreement", nb.pct),
        "own-trace label = L0-run label, non-L0 runs, high-info leaves, %")
    add("InstrLZeroAgreement", val(a, "instr_l0_agreement", nb.pct),
        "instruction stratum = L0-run stratum, L0 runs, non-derived high-info leaves, %")
    return out


# --- CLI: strict labels from the logged sims -----------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m analysis.study.h2_instruction",
        description="Strict L0 provenance labels (fp4-35k.24) from the logged L0 sims, for "
                    "python -m analysis.study --h2-strict-labels.")
    ap.add_argument("--run", required=True, type=Path, action="append",
                    help="results/<run> with episodes/*.sim.json.gz and eval/*.csv; repeatable")
    ap.add_argument("--out", required=True, type=Path, help="output CSV")
    a = ap.parse_args(argv)
    t = pd.concat([strict_run(r) for r in a.run], ignore_index=True)
    bad = int((~t["provenance_check"]).sum())
    print(f"{len(t)} L0 leaves; standard label differs from leaves.csv provenance on {bad}")
    if bad:
        print("error: the standard rule does not reproduce the evaluator's label",
              file=sys.stderr)
        return 1
    a.out.parent.mkdir(parents=True, exist_ok=True)
    t.drop(columns="provenance_check").to_csv(a.out, index=False)
    print(a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
