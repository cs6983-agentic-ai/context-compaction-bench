"""Post-hoc label sensitivity: two sources of false wrong-argument labels (fp4-35k.26, D62).

Why. The evaluator (harness/evaluation/matching.py) labels a matched gold write wrong-argument
when any gold leaf disagrees or the agent passes a leaf with no gold counterpart. Two kinds of
disagreement cannot change τ²'s database:
  1. zero-charge payment_id. update_reservation_baggages charges 50 × (new − old non-free bags)
     (tau2bench/src/tau2/domains/airline/tools.py:548-589, _payment_for_update :145-184); the
     gold writes of airline 12, 17, 21, 22 and 33 charge $0, so payment_id is only validated
     (it must be a non-certificate method of the user) and no payment is recorded. Any matched
     agent call (which succeeded, so its method passed that check) leaves the DB as the gold
     does, whatever payment_id it names. ZERO_CHARGE lists those gold writes by (domain, task,
     gold_index in the effective gold); a replay of every airline study task's gold confirms
     they are the only payment-bearing writes that record no payment (tests/
     test_label_sensitivity_tau2.py).
  2. flight keys τ² drops. book_reservation and update_reservation_flights turn each flights
     dict into FlightInfo(**d) (tools.py:217-218, :619-620), a pydantic model with the fields
     flight_number and date only; extra keys (origin, destination, price) are silently dropped,
     yet the matcher counts them as extra agent leaves.
PREREG A4 lists two looks at seeds 1-2 outcomes, so changing the primary evaluator now would be
an outcome-informed change. This module is a SENSITIVITY ONLY, not pre-specified in A4
(DEVIATIONS D62): the eval CSVs, hypotheses.json and every other table are unchanged.

What. From the committed CSVs (gold_writes.csv, leaves.csv, agent_writes.csv; no τ² re-run):
the gold arguments are rebuilt from the leaf paths and gold values, the agent's from
agent_writes.canonical_arguments (the form the matcher compared), and every gold write of the
three tools is re-matched with the evaluator's own solver (matching.assign, compare_args,
primary_key) after (1) removing payment_id from both sides for ZERO_CHARGE writes and (2)
keeping only FlightInfo's keys in the agent's flights dicts. Without these two rules the
re-match must reproduce every CSV label, call and cost, and the episode columns recounted from
the CSVs must equal episodes.csv; otherwise run() skips T23 with the reason (its macros
are \\NA) and the rest of the analysis goes on. Zero-charge payment_id leaves become
non-leaves (dropped from the leaf counts, the H2 strata, pressure, in-context and leaf
confusion). If a write were re-matched to another call, or a list unit re-paired, its decision
call or leaf confusion could change, which the CSVs cannot recompute; such writes are counted
("rematched") and reported, and their context columns are kept as logged.

Then, with the analysis' own bootstrap W (same replicates, so primary and sensitivity are
paired): accuracy, share wrong-argument and share missing by condition, primary vs
sensitivity; every verdict-relevant statistic (hypotheses.evaluate on the relabelled table:
B1-B5 for H3a/H3b, the accuracy contrasts, H2's e_rec/e_dia/I, Π1/Π2) and whether any rule arm
or verdict would flip. Descriptive only: no verdict changes.

Outputs: tables/T23_label_sensitivity (.csv, .tex, .md); numbers.tex macros LabelSens*
(relabelled writes by reason and seed, largest accuracy and wrong-argument changes, B1-B5 under
the sensitivity, the descriptive statement); scope.json "label_sensitivity".
"""

from __future__ import annotations

import copy
import dataclasses
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.study import figures as fg
from analysis.study import hypotheses as hy
from analysis.study import stats
from harness.evaluation import matching

# (domain, task, gold_index in the effective gold) of the zero-charge baggage gold writes.
ZERO_CHARGE = frozenset(
    {
        ("airline", "12", 0),
        ("airline", "17", 2),
        ("airline", "21", 1),
        ("airline", "22", 2),
        ("airline", "33", 1),
    }
)
ZERO_CHARGE_TOOL = "update_reservation_baggages"
PAYMENT_KEY = "payment_id"
FLIGHT_TOOLS = frozenset({"book_reservation", "update_reservation_flights"})
FLIGHT_KEYS = ("flight_number", "date")  # tau2 airline data_model.FlightInfo
TOOLS = FLIGHT_TOOLS | {ZERO_CHARGE_TOOL}
REASON_ZERO_CHARGE = "zero-charge payment_id"
REASON_FLIGHT_KEYS = "flight keys FlightInfo drops"
TABLE = "T23_label_sensitivity"
SECTION = "Label sensitivity (post hoc, DEVIATIONS D62; fp4-35k.26)"
MACRO_SEEDS = (1, 2, 3)
SUCCESSFUL = ("matched", "extra")  # agent_writes labels the matcher pairs
# Episode columns that depend on the gold-write labels or the leaf set (run_eval.py).
LABEL_COLUMNS = (
    "n_correct",
    "n_wrong_argument",
    "n_missing",
    "accuracy",
    "n_leaves",
    "n_wrong_leaves_primary",
    "n_matched_leaves",
    "n_wrong_leaves_matched",
    "n_pressure",
    "n_in_context",
    "n_leaf_confusions",
    "confused",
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
)
# Evaluation keys reported, in order (rho, rho4, kappa read success and tokens: unchanged).
STAT_KEYS = (
    "B1",
    "B2",
    "B3",
    "B4",
    "B5",
    "A1",
    "A2",
    "A3",
    "A4",
    "A5",
    "A6",
    "A7",
    "A8",
    "S",
    "E1",
    "E2",
    "e_rec",
    "e_dia",
    "I",
    "pi1",
    "pi2",
)


# --- arguments -----------------------------------------------------------------------------------

_PATH = re.compile(r"([^.\[\]]+)|\[(\d+)\]")


def _tokens(path: str) -> list:
    return [int(i) if i else k for k, i in _PATH.findall(path)]


def _lists(node):
    if isinstance(node, dict):
        node = {k: _lists(v) for k, v in node.items()}
        if node and all(isinstance(k, int) for k in node):
            return [node[k] for k in sorted(node)]
    return node


def args_from_leaves(rows) -> dict:
    """Gold arguments from (leaf path, gold value JSON) pairs in leaf order, e.g.
    ("flights[1].date", '"2024-05-01"'). Lists are rebuilt from their indices."""
    root: dict = {}
    for path, value in rows:
        toks = _tokens(path)
        cur = root
        for t in toks[:-1]:
            cur = cur.setdefault(t, {})
        cur[toks[-1]] = json.loads(value)
    return _lists(root)


def strip_args(tool: str, args: dict, zero_charge: bool) -> dict:
    """The arguments as τ²'s DB sees them under the sensitivity: without payment_id for a
    zero-charge write, and with flights dicts reduced to FlightInfo's keys for the flight tools
    (τ² converts only when every unit is a dict). Returns a copy."""
    out = copy.deepcopy(args) if isinstance(args, dict) else {}
    if zero_charge:
        out.pop(PAYMENT_KEY, None)
    fl = out.get("flights")
    if tool in FLIGHT_TOOLS and isinstance(fl, list) and all(isinstance(u, dict) for u in fl):
        out["flights"] = [{k: v for k, v in u.items() if k in FLIGHT_KEYS} for u in fl]
    return out


# --- re-matching ---------------------------------------------------------------------------------


def rematch(gold: list, calls: list, sensitivity: bool = True) -> list[dict]:
    """Match one episode's gold writes of ONE tool to its successful calls of that tool, as
    matching.match_writes does per tool.

    gold:  [{"gold_index", "tool", "args", "zero_charge"}] in gold order.
    calls: [{"call_index", "args"}] (canonical arguments) in call order.
    Returns per gold write {"gold_index", "label", "call_index", "cost", "n_extra",
    "leaves": [(path, gold, agent, right)]}; right is False for a missing write.
    """

    def prep(args, g):
        return strip_args(g["tool"], args, g["zero_charge"]) if sensitivity else args

    pairs = {}
    for a, g in enumerate(gold):
        key = matching.primary_key(g["tool"], g["args"])
        ga = prep(g["args"], g)
        for b, c in enumerate(calls):
            if key is not None and not matching._eq(
                g["args"].get(key), c["args"].get(key, matching.MISSING)
            ):
                pairs[a, b] = None
                continue
            leaves, extra = matching.compare_args(ga, prep(c["args"], g))
            pairs[a, b] = (leaves, extra, sum(not l.right for l in leaves) + extra)
    m = matching.assign(
        len(gold), len(calls), lambda a, b: None if pairs[a, b] is None else pairs[a, b][2]
    )
    out = []
    for a, b in enumerate(m):
        g = gold[a]
        if b is None:
            leaves, _ = matching.compare_args(prep(g["args"], g), None)
            out.append(
                {
                    "gold_index": g["gold_index"],
                    "label": "missing",
                    "call_index": None,
                    "cost": None,
                    "n_extra": 0,
                    "leaves": [(l.path, l.gold, l.agent, False) for l in leaves],
                }
            )
            continue
        leaves, extra, cost = pairs[a, b]
        out.append(
            {
                "gold_index": g["gold_index"],
                "label": "correct" if cost == 0 else "wrong-argument",
                "call_index": calls[b]["call_index"],
                "cost": cost,
                "n_extra": extra,
                "leaves": [(l.path, l.gold, l.agent, l.right) for l in leaves],
            }
        )
    return out


def _null(x) -> bool:
    return x is None or (isinstance(x, float) and np.isnan(x))


def _agent_norm(cell):
    """Normalized agent value of a leaves.csv cell ("" / NaN = the agent passed nothing)."""
    if _null(cell) or cell == "":
        return None
    return matching.norm_scalar(json.loads(cell))


def _same(a, b) -> bool:
    if _null(a) and _null(b):
        return True
    if _null(a) or _null(b):
        return False
    return float(a) == float(b)


def relabel(
    gold_writes: pd.DataFrame,
    leaves: pd.DataFrame,
    agent_writes: pd.DataFrame,
    sensitivity: bool = True,
    zero_charge=ZERO_CHARGE,
):
    """Re-match every gold write of TOOLS from the CSV frames.

    Returns (gold_writes, leaves, changes): copies with label, agent_call_index, cost, n_leaves,
    n_wrong_leaves, n_extra_leaves (gold writes) and write_label, matched, right_primary,
    right_matched (leaves) re-derived, zero-charge payment_id leaves dropped (sensitivity), and
    one changes row per gold write whose label, call or cost changed: identity, gold_index,
    tool, label/cost/call before and after, reason, rematched (another call, or a leaf now
    compared with another agent value), relabelled (the label changed).
    """
    gw = gold_writes.copy()
    lv = leaves.copy()
    aw = agent_writes[agent_writes["tool"].isin(TOOLS) & agent_writes["label"].isin(SUCCESSFUL)]
    calls_by = {
        k: sorted(
            ((int(r.call_index), json.loads(r.canonical_arguments)) for r in grp.itertuples()),
            key=lambda x: x[0],
        )
        for k, grp in aw.groupby(["episode_id", "tool"])
    }
    hit = gw["tool"].isin(TOOLS)
    lv_hit = lv[lv["tool"].isin(TOOLS)]
    leaves_by = {
        k: grp.sort_values("leaf_index") for k, grp in lv_hit.groupby(["episode_id", "gold_index"])
    }
    gw_upd, lv_upd, drop, changes = {}, {}, [], []
    for (eid, tool), grp in gw[hit].groupby(["episode_id", "tool"]):
        grp = grp.sort_values("gold_index")
        gold = []
        for r in grp.itertuples():
            lrows = leaves_by.get((eid, r.gold_index))
            pairs = [] if lrows is None else list(zip(lrows["leaf"], lrows["gold_value"]))
            gold.append(
                {
                    "gold_index": int(r.gold_index),
                    "tool": tool,
                    "args": args_from_leaves(pairs),
                    "zero_charge": (
                        tool == ZERO_CHARGE_TOOL
                        and (r.domain, str(r.task), int(r.gold_index)) in zero_charge
                    ),
                }
            )
        calls = [{"call_index": c, "args": a} for c, a in calls_by.get((eid, tool), [])]
        res = rematch(gold, calls, sensitivity)
        for (idx, r), g, new in zip(grp.iterrows(), gold, res):
            matched = new["label"] != "missing"
            n_wrong = sum(not x[3] for x in new["leaves"]) if matched else len(new["leaves"])
            gw_upd[idx] = {
                "label": new["label"],
                "agent_call_index": np.nan if new["call_index"] is None else new["call_index"],
                "cost": np.nan if new["cost"] is None else new["cost"],
                "n_leaves": len(new["leaves"]),
                "n_wrong_leaves": n_wrong,
                "n_extra_leaves": new["n_extra"],
            }
            by_path = {p: (agent, right) for p, _, agent, right in new["leaves"]}
            lrows = leaves_by.get((eid, r.gold_index))
            repaired = False
            if lrows is not None:
                if not set(by_path) <= set(lrows["leaf"]):
                    raise ValueError(
                        f"{eid} gold {r.gold_index}: re-match produced leaves "
                        f"{sorted(set(by_path) - set(lrows['leaf']))} not in "
                        f"leaves.csv"
                    )
                for li, lr in lrows.iterrows():
                    if lr["leaf"] not in by_path:
                        drop.append(li)
                        continue
                    agent, right = by_path[lr["leaf"]]
                    if matched and matching.norm_scalar(agent) != _agent_norm(lr["agent_value"]):
                        repaired = True
                    lv_upd[li] = {
                        "write_label": new["label"],
                        "matched": matched,
                        "right_primary": bool(matched and right),
                        "right_matched": bool(right) if matched else None,
                    }
            moved = not _same(r["agent_call_index"], gw_upd[idx]["agent_call_index"])
            if new["label"] != r["label"] or moved or not _same(r["cost"], gw_upd[idx]["cost"]):
                reason = (
                    REASON_ZERO_CHARGE
                    if g["zero_charge"]
                    else REASON_FLIGHT_KEYS
                    if tool in FLIGHT_TOOLS
                    else "re-match"
                )
                changes.append(
                    {
                        "episode_id": eid,
                        "domain": r["domain"],
                        "task": str(r["task"]),
                        "seed": int(r["seed"]),
                        "policy": r["policy"],
                        "r": r["r"],
                        "gold_index": int(r["gold_index"]),
                        "tool": tool,
                        "label_before": r["label"],
                        "label_after": new["label"],
                        "cost_before": r["cost"],
                        "cost_after": gw_upd[idx]["cost"],
                        "call_before": r["agent_call_index"],
                        "call_after": gw_upd[idx]["agent_call_index"],
                        "reason": reason,
                        "rematched": bool(moved or repaired),
                        "relabelled": new["label"] != r["label"],
                    }
                )
    for col in (
        "label",
        "agent_call_index",
        "cost",
        "n_leaves",
        "n_wrong_leaves",
        "n_extra_leaves",
    ):
        if col in gw.columns and gw_upd:
            idx = list(gw_upd)
            vals = [gw_upd[i][col] for i in idx]
            if gw[col].dtype.kind in "iu" and not any(_null(v) for v in vals):
                vals = [int(v) for v in vals]
            gw[col] = gw[col].astype(object) if gw[col].dtype.kind not in "iufb" else gw[col]
            gw.loc[idx, col] = vals
    for col in ("write_label", "matched", "right_primary", "right_matched"):
        if col in lv.columns and lv_upd:
            idx = list(lv_upd)
            if col == "right_matched":
                lv[col] = lv[col].astype(object)
            lv.loc[idx, col] = [lv_upd[i][col] for i in idx]
    lv = lv.drop(index=drop)
    cols = [
        "episode_id",
        "domain",
        "task",
        "seed",
        "policy",
        "r",
        "gold_index",
        "tool",
        "label_before",
        "label_after",
        "cost_before",
        "cost_after",
        "call_before",
        "call_after",
        "reason",
        "rematched",
        "relabelled",
    ]
    return gw, lv, pd.DataFrame(changes, columns=cols)


# --- episode columns -----------------------------------------------------------------------------


def _flag(s: pd.Series) -> pd.Series:
    """True/False cells as read from a CSV ("True", True, 1, empty = False)."""
    if s.dtype == bool:
        return s
    return s.map(lambda v: (not _null(v)) and str(v).strip().lower() in ("true", "1", "1.0"))


def episode_columns(
    episodes: pd.DataFrame, gold_writes: pd.DataFrame, leaves: pd.DataFrame
) -> pd.DataFrame:
    """The LABEL_COLUMNS of every episode, recounted from gold_writes and leaves as
    harness/evaluation/run_eval.py counts them; indexed by episode_id."""
    ids = pd.Index(episodes["episode_id"], name="episode_id")
    out = pd.DataFrame(index=ids)

    def per_ep(series, how="sum"):
        g = series.groupby(level=0)
        v = g.sum() if how == "sum" else g.size()
        return v.reindex(ids).fillna(0).astype(int)

    gw = gold_writes.set_index("episode_id")
    lab = gw["label"]
    n_gold = per_ep(lab, "size")
    for col, name in (
        ("n_correct", "correct"),
        ("n_wrong_argument", "wrong-argument"),
        ("n_missing", "missing"),
    ):
        out[col] = per_ep(lab == name)
    out["accuracy"] = out["n_correct"] / n_gold.replace(0, np.nan)

    lv = leaves.set_index("episode_id")
    right = _flag(lv["right_primary"])
    matched = _flag(lv["matched"]) if "matched" in lv else lv["write_label"] != "missing"
    out["n_leaves"] = per_ep(right, "size")
    out["n_wrong_leaves_primary"] = per_ep(~right)
    out["n_matched_leaves"] = per_ep(matched)
    if "right_matched" in lv:
        out["n_wrong_leaves_matched"] = per_ep(matched & ~_flag(lv["right_matched"]))
    high = ~_flag(lv["low_info"])
    key = [lv.index, lv["gold_index"]]
    if "lost_before_decision" in lv:
        lost = (_flag(lv["lost_before_decision"]) & high).groupby(key).any()
        out["n_pressure"] = per_ep(lost.droplevel(1))
    if "value_in_context" in lv and "decision_call" in gw:
        n_hi = high.groupby(key).sum()
        n_ctx = (_flag(lv["value_in_context"]) & high).groupby(key).sum()
        dc = gw.set_index("gold_index", append=True)["decision_call"]
        dc = dc.reindex(n_hi.index)
        ok = (n_hi > 0) & dc.notna().to_numpy() & (n_ctx == n_hi)
        out["n_in_context"] = per_ep(ok.droplevel(1))
    if "leaf_confusion" in lv:
        out["n_leaf_confusions"] = per_ep(_flag(lv["leaf_confusion"]))
        rec = episodes.set_index("episode_id").get("n_record_confusions")
        rec = 0 if rec is None else rec.reindex(ids).fillna(0)
        out["confused"] = ((out["n_leaf_confusions"] + rec) > 0).astype(int)
    for suf, label in (("rec", "record-only"), ("dia", "dialogue")):
        for col, src in ((suf, "provenance_l0"), (f"{suf}_own", "provenance")):
            if src in lv:
                part = high & (lv[src] == label)
                out[f"n_{col}"] = per_ep(part)
                out[f"wrong_{col}"] = per_ep(part & ~right)
    if "dependence_l0" in lv:
        dep = high & _flag(lv["dependence_l0"])
        out["n_dependence"] = per_ep(dep)
        out["wrong_dependence"] = per_ep(dep & ~right)
    return out


def check_reproduces(df: pd.DataFrame, gold_writes, leaves, agent_writes) -> None:
    """Raise ValueError unless (a) the re-match without the sensitivity rules reproduces every
    gold-write label, call and cost, and (b) the episode columns recounted from the CSVs equal
    the table's (every LABEL_COLUMNS column it has)."""
    _, _, ch = relabel(gold_writes, leaves, agent_writes, sensitivity=False)
    if len(ch):
        raise ValueError(
            f"label sensitivity: the plain re-match differs from the CSVs on "
            f"{len(ch)} gold writes (e.g. {ch.iloc[0]['episode_id']} gold "
            f"{ch.iloc[0]['gold_index']})"
        )
    cols = episode_columns(df, gold_writes, leaves)
    mine = df.set_index("episode_id")
    for c in LABEL_COLUMNS:
        if c in mine and c in cols:
            a = pd.to_numeric(mine[c], errors="coerce").to_numpy(dtype=float)
            b = cols[c].reindex(mine.index).to_numpy(dtype=float)
            bad = ~np.isclose(a, b, equal_nan=True)
            if bad.any():
                raise ValueError(
                    f"label sensitivity: {c} recounted from the CSVs differs from "
                    f"episodes.csv for {int(bad.sum())} episodes (e.g. "
                    f"{mine.index[bad][0]})"
                )


# --- the sensitivity table -----------------------------------------------------------------------


def apply_columns(df: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """A copy of df with new's columns (indexed by episode_id) replacing df's for its rows."""
    out = df.copy()
    rows = out["episode_id"].isin(new.index).to_numpy()
    for c in new.columns:
        if c not in out.columns:
            continue
        vals = out.loc[rows, "episode_id"].map(new[c]).to_numpy()
        if out[c].dtype.kind in "iu":
            vals = vals.astype(out[c].dtype)
        out.loc[rows, c] = vals
    out["accuracy"] = out["n_correct"] / out["n_gold_writes"]
    return out


def _seeded(df, W, conds):
    seeds = stats.complete_seeds(df, conds, W.excluded, W.expected)
    return df[df["seed"].isin(seeds)], ",".join(str(int(s)) for s in seeds)


def _changed(df, df2) -> pd.Series:
    cols = [c for c in LABEL_COLUMNS if c in df.columns]
    a = df[cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    b = df2[cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    return pd.Series((~np.isclose(a, b, equal_nan=True)).any(axis=1), index=df.index)


def condition_table(df, df2, W, changes) -> pd.DataFrame:
    """Accuracy, share wrong-argument and share missing by condition, primary and sensitivity."""
    cond_of = df.set_index("episode_id")[["policy", "r"]]
    ch = changes[changes["relabelled"].astype(bool)][["episode_id"]].join(cond_of, on="episode_id")
    rows = []
    for c in fg.conditions(df):
        a, seeds = _seeded(df, W, [c])
        b = df2[df2["seed"].isin(a["seed"].unique())]
        row = {"policy": c.policy, "r": c.r if isinstance(c.r, float) else np.nan, "seeds": seeds}
        for name, num, den in (
            ("accuracy", "accuracy", None),
            ("wrong_arg", "n_wrong_argument", "n_gold_writes"),
            ("missing", "n_missing", "n_gold_writes"),
        ):
            for tag, d in (("primary", a), ("sens", b)):
                s = (
                    stats.boot_mean(d, num, c, W)
                    if den is None
                    else stats.boot_means(d, num, [c], W, den=den)[0]
                )
                row[f"{name}_{tag}"] = s.point
                row[f"{name}_{tag}_lo"], row[f"{name}_{tag}_hi"] = s.ci()
            row[f"{name}_change"] = row[f"{name}_sens"] - row[f"{name}_primary"]
        m = (ch["policy"] == c.policy) & (
            ch["r"].isna() if c.policy == "L0" else np.isclose(ch["r"], c.r)
        )
        row["n_relabelled"] = int(m.sum())
        rows.append(row)
    return pd.DataFrame(rows)


def _readers(rules) -> dict:
    out = {}
    for h, keys in hy.key_contrasts(rules).items():
        for k in keys:
            out.setdefault(k, []).append(h)
    out.setdefault("pi1", []).append("precondition")
    out.setdefault("pi2", []).append("precondition")
    out["A9"] = out.get("I", [])
    return {k: ", ".join(v) for k, v in out.items()}


def statistic_table(ev: hy.Evaluation, ev2: hy.Evaluation, rules) -> pd.DataFrame:
    readers = _readers(rules)
    rows = []
    for key in STAT_KEYS:
        row = {"key": key, "read_by": readers.get(key, "Holm family A")}
        for tag, e in (("primary", ev), ("sens", ev2)):
            est = e.contrasts.get(key)
            row[tag] = np.nan if est is None else est.point
            row[f"{tag}_lo"] = np.nan if est is None else est.lo
            row[f"{tag}_hi"] = np.nan if est is None else est.hi
            row[f"{tag}_p"] = np.nan if est is None or est.p is None else est.p
            row[f"seeds_{tag}"] = ",".join(str(s) for s in e.seeds.get(key, ()))
        row["change"] = row["sens"] - row["primary"]
        rows.append(row)
    return pd.DataFrame(rows)


def arm_table(ev: hy.Evaluation, ev2: hy.Evaluation) -> pd.DataFrame:
    """Every rule arm and verdict (and the precondition), primary vs sensitivity."""
    rows = []
    for name, a, b in [("precondition", ev.precondition, ev2.precondition)] + [
        (h, ev.results[h], ev2.results[h]) for h in ev.results
    ]:
        for arm in list(a.arms) + [x for x in b.arms if x not in a.arms]:
            pa, pb = a.arms.get(arm), b.arms.get(arm)
            rows.append(
                {
                    "hypothesis": name,
                    "arm": arm,
                    "primary": pa,
                    "sens": pb,
                    "flips": pa is not None and pb is not None and pa != pb,
                }
            )
        va = a.met if name == "precondition" else a.verdict.value
        vb = b.met if name == "precondition" else b.verdict.value
        rows.append(
            {
                "hypothesis": name,
                "arm": "verdict" if name != "precondition" else "met",
                "primary": va,
                "sens": vb,
                "flips": va != vb,
            }
        )
    return pd.DataFrame(rows)


def verdict_text(stats_: pd.DataFrame | None, arms: pd.DataFrame | None, cond: pd.DataFrame) -> str:
    """One sentence: which rule arms and verdicts would flip (or none); B1-B5 under the
    sensitivity (primary in brackets); the largest change of accuracy in any condition."""

    def pp(x):
        return "n/a" if pd.isna(x) else f"{x * 100:+.1f} pp"

    def state(v):
        return {True: "holds", False: "fails"}.get(v, str(v))

    ch = cond["accuracy_change"].abs()
    tail = (
        f"accuracy changes by at most {ch.max() * 100:.1f} pp in any condition"
        if ch.notna().any()
        else "accuracy change n/a"
    )
    if stats_ is None or arms is None:
        return f"statistics not run; {tail}"
    st = stats_.set_index("key")
    vals = "; ".join(
        f"{k} {pp(st.loc[k, 'sens'])} (primary {pp(st.loc[k, 'primary'])})"
        for k in ("B1", "B2", "B3", "B4", "B5")
        if k in st.index
    )
    top = arms["arm"].isin(["verdict", "met"])
    flips, verdicts = arms[arms["flips"] & ~top], arms[arms["flips"] & top]
    if flips.empty and verdicts.empty:
        return f"no verdict-relevant threshold is crossed: {vals}; {tail}"
    arm_s = "; ".join(
        f"{r.hypothesis} {r.arm} {state(r.primary)} -> {state(r.sens)}" for r in flips.itertuples()
    )
    head = (
        f"{len(flips)} rule arm(s) cross their threshold ({arm_s})"
        if len(flips)
        else "no rule arm crosses its threshold"
    )
    ver = (
        "no verdict or precondition changes"
        if verdicts.empty
        else "verdicts that would change: "
        + "; ".join(f"{r.hypothesis} {r.primary} -> {r.sens}" for r in verdicts.itertuples())
    )
    return f"{head}; {ver} (descriptive only, PREREG A4); {vals}; {tail}"


def compute(
    df: pd.DataFrame,
    W: stats.BootWeights,
    ev: hy.Evaluation | None,
    new: pd.DataFrame,
    changes: pd.DataFrame,
    rules: hy.Rules = hy.DEFAULT_RULES,
) -> dict:
    """The sensitivity results. new: LABEL_COLUMNS under the sensitivity, indexed by
    episode_id (rows absent = unchanged); changes: relabel()'s changes rows."""
    df2 = apply_columns(df, new)
    changed = _changed(df, df2)
    cond = condition_table(df, df2, W, changes)
    skipped, stats_, arms = {}, None, None
    missing = [c for c in dataclasses.astuple(hy.Columns()) if c not in df.columns]
    if missing:
        skipped["statistics"] = "episodes.csv lacks " + ", ".join(missing)
    else:
        ev = hy.evaluate(df, W, rules) if ev is None else ev
        ev2 = hy.evaluate(df2, W, rules)
        stats_, arms = statistic_table(ev, ev2, rules), arm_table(ev, ev2)
    low = {}
    if "db_reward" in df.columns:
        for tag, d in (("before", df), ("after", df2)):
            low[tag] = int(((d["accuracy"] < 1) & (d["db_reward"] == 1)).sum())
    return {
        "conditions": cond,
        "statistics": stats_,
        "arms": arms,
        "changes": changes,
        "changed_episodes": int(changed.sum()),
        "changed_episode_ids": sorted(df.loc[changed.to_numpy(), "episode_id"]),
        "acc_low_db_one": low,
        "verdict": verdict_text(stats_, arms, cond),
        "seeds": sorted(int(s) for s in df["seed"].unique()),
        "skipped": skipped,
    }


# --- outputs -------------------------------------------------------------------------------------


def write_table(res: dict, out_dir, label: str = "") -> None:
    """T23_label_sensitivity: by-condition rows (pp), then the statistics; raw in the .csv."""

    def pct(x):
        return "" if pd.isna(x) else f"{x * 100:.1f}"

    def cond_name(p, r):
        return p if pd.isna(r) else f"{p} r={r:g}"

    c = res["conditions"]
    raw = [c.assign(block="condition", statistic=[cond_name(p, r) for p, r in zip(c.policy, c.r)])]
    shown = []
    for r in c.itertuples():
        for name, unit in (
            ("accuracy", "accuracy (%)"),
            ("wrong_arg", "share wrong-arg (%)"),
            ("missing", "share missing (%)"),
        ):
            g = lambda s: getattr(r, f"{name}_{s}")  # noqa: E731
            shown.append(
                [
                    cond_name(r.policy, r.r),
                    unit,
                    f"{pct(g('primary'))} [{pct(g('primary_lo'))}, {pct(g('primary_hi'))}]",
                    f"{pct(g('sens'))} [{pct(g('sens_lo'))}, {pct(g('sens_hi'))}]",
                    f"{g('change') * 100:+.1f}",
                    str(r.n_relabelled) if name == "accuracy" else "",
                    r.seeds,
                ]
            )
    t = res.get("statistics")
    if t is not None:
        raw.append(t.assign(block="statistic", statistic=t["key"]))
        for r in t.itertuples():
            p = lambda v: "" if pd.isna(v) else f" p={v:.3f}"  # noqa: E731
            unit = "%" if r.key == "pi2" else "pp"
            shown.append(
                [
                    f"{r.key} ({r.read_by})",
                    unit,
                    f"{pct(r.primary)} [{pct(r.primary_lo)}, {pct(r.primary_hi)}]{p(r.primary_p)}",
                    f"{pct(r.sens)} [{pct(r.sens_lo)}, {pct(r.sens_hi)}]{p(r.sens_p)}",
                    "" if pd.isna(r.change) else f"{r.change * 100:+.1f}",
                    "",
                    r.seeds_primary,
                ]
            )
    display = pd.DataFrame(
        shown,
        columns=[
            "Statistic",
            "Unit",
            "Primary [95% CI]",
            "Sensitivity [95% CI]",
            "Change (pp)",
            "Relabelled writes",
            "Seeds",
        ],
    )
    tail = f" {label.rstrip('.')}." if label else ""
    fg.write_table(
        pd.concat(raw, ignore_index=True),
        out_dir,
        TABLE,
        display=display,
        caption="Label sensitivity (post hoc, not pre-specified; DEVIATIONS D62; "
        "descriptive, no verdict): gold-write labels with the payment_id "
        "leaf of zero-charge update_reservation_baggages gold writes "
        "(airline 12, 17, 21, 22, 33) treated as a non-leaf and the flight "
        "keys tau2's FlightInfo drops ignored, re-matched from the eval "
        "CSVs. Same bootstrap W, percentile 95% CIs, Holm-adjusted p as in "
        f"the primary analysis. {res['verdict']}." + tail,
    )


def _by(changes: pd.DataFrame, reason: str | None = None) -> dict:
    """Relabelled writes (label changed) per seed and in total, of one reason or all."""
    ch = changes[changes["relabelled"].astype(bool)]
    ch = ch if reason is None else ch[ch["reason"] == reason]
    out = {str(s): int((ch["seed"] == s).sum()) for s in ch["seed"].unique()}
    out["total"] = len(ch)
    return out


def _load_csv(runs, name) -> pd.DataFrame | None:
    frames = []
    for run in runs:
        p = Path(run) / "eval" / name
        if not p.exists():
            return None
        frames.append(pd.read_csv(p, dtype={"task": str}))
    return pd.concat(frames, ignore_index=True)


def run(df, leaves, W, ev, runs, out_dir, label: str = "") -> dict | None:
    """Load gold_writes.csv and agent_writes.csv of every run folder, check that the plain
    re-match reproduces the CSVs, relabel, compute and write T23. None (printed) when a CSV
    is absent or the check fails (the CSVs disagree with each other or with the re-match)."""
    gw = _load_csv(runs, "gold_writes.csv")
    aw = _load_csv(runs, "agent_writes.csv")
    if leaves is None or gw is None or aw is None:
        print(
            "skip label sensitivity (T23): eval/gold_writes.csv, agent_writes.csv and "
            "leaves.csv are needed in every run folder"
        )
        return None
    ids = set(df["episode_id"])
    gw, aw = gw[gw["episode_id"].isin(ids)], aw[aw["episode_id"].isin(ids)]
    lv = leaves[leaves["episode_id"].isin(ids)]
    try:
        check_reproduces(df, gw, lv, aw)
    except ValueError as e:  # never let the post-hoc sensitivity stop the primary analysis
        print(f"skip label sensitivity (T23): {e}")
        return None
    gw2, lv2, changes = relabel(gw, lv, aw, sensitivity=True)
    new = episode_columns(df, gw2, lv2)
    new = new[[c for c in new.columns if c in df.columns]]
    res = compute(df, W, ev, new, changes)
    res["n_leaves_dropped"] = len(lv) - len(lv2)
    write_table(res, out_dir, label)
    n_re = int(changes["rematched"].sum())
    print(
        f"label sensitivity (post hoc, D62): {_by(changes)['total']} gold writes relabelled "
        f"({_by(changes, REASON_ZERO_CHARGE)['total']} zero-charge payment_id, "
        f"{_by(changes, REASON_FLIGHT_KEYS)['total']} flight keys; {n_re} re-matched), "
        f"{res['changed_episodes']} episodes change; {res['verdict']} (tables/{TABLE})"
    )
    if n_re:
        print(
            f"WARNING: label sensitivity: {n_re} writes moved to another call or list "
            f"pairing; their decision-call and confusion columns are kept as logged"
        )
    for k, why in res["skipped"].items():
        print(f"skip label sensitivity {k}: {why}")
    return res


def status(res: dict | None) -> dict:
    """The scope.json record."""
    if res is None:
        return {"skipped": "eval CSVs absent, or they do not reproduce (printed reason)"}
    ch = res["changes"]
    arms = res.get("arms")
    return {
        "relabelled": _by(ch),
        "zero_charge": _by(ch, REASON_ZERO_CHARGE),
        "flight_keys": _by(ch, REASON_FLIGHT_KEYS),
        "rematched": int(ch["rematched"].sum()),
        "relabelled_writes": [
            f"{r.episode_id}#{r.gold_index}" for r in ch.itertuples() if r.relabelled
        ],
        "cost_only_writes": [
            f"{r.episode_id}#{r.gold_index}" for r in ch.itertuples() if not r.relabelled
        ],
        "changed_episodes": res["changed_episodes"],
        "leaves_dropped": res.get("n_leaves_dropped"),
        "acc_below_1_db_reward_1": res.get("acc_low_db_one"),
        "flips": []
        if arms is None
        else [f"{r.hypothesis} {r.arm}" for r in arms.itertuples() if r.flips],
        "verdict": res["verdict"],
        "skipped": dict(res["skipped"]),
    }


def macros(res: dict | None, prefix: str = "") -> dict:
    """numbers.tex macros; the same names whatever the data hold, \\NA where not run."""
    from analysis.study import numbers as nb

    out: dict = {}

    def add(name, value, doc):
        nb._add(out, prefix + name, value, doc, SECTION)

    ch = None if res is None else res["changes"]
    for base, reason, what in (
        ("LabelSensRelabelled", None, "all reasons"),
        ("LabelSensZeroCharge", REASON_ZERO_CHARGE, "zero-charge payment_id leaf"),
        ("LabelSensFlightKeys", REASON_FLIGHT_KEYS, "flight keys FlightInfo drops"),
    ):
        counts = None if ch is None else _by(ch, reason)
        add(
            base,
            nb.NA if counts is None else nb.count(counts["total"]),
            f"gold writes whose label changes under the label sensitivity ({what}), analysed seeds",
        )
        for s in MACRO_SEEDS:
            v = (
                None
                if counts is None
                else counts.get(str(s), 0 if str(s) in map(str, res["seeds"]) else None)
            )
            add(
                nb.macro_name(base, "Seed", s),
                nb.NA if v is None else nb.count(v),
                f"{base}, seed {s} (n/a if not analysed)",
            )
    add(
        "LabelSensRematched",
        nb.NA if ch is None else nb.count(int(ch["rematched"].sum())),
        "relabelled writes matched to another call or list pairing (context columns kept)",
    )
    add(
        "LabelSensEpisodesChanged",
        nb.NA if res is None else nb.count(res["changed_episodes"]),
        "episodes with any label-dependent column changed",
    )
    low = {} if res is None else res.get("acc_low_db_one") or {}
    add(
        "LabelSensAccLowDbOneBefore",
        nb.count(low["before"]) if "before" in low else nb.NA,
        "episodes with accuracy < 1 and db_reward 1, primary labels",
    )
    add(
        "LabelSensAccLowDbOneAfter",
        nb.count(low["after"]) if "after" in low else nb.NA,
        "the same under the label sensitivity",
    )
    c = None if res is None else res["conditions"]
    add(
        "LabelSensAccDiffMax",
        nb.NA if c is None else nb.pct(c["accuracy_change"].abs().max()),
        "largest |accuracy change| over conditions, pp",
    )
    add(
        "LabelSensWrongArgDiffMax",
        nb.NA if c is None else nb.pct(c["wrong_arg_change"].abs().max()),
        "largest |share wrong-argument change| over conditions, pp",
    )
    t = None if res is None else res.get("statistics")
    st = None if t is None else t.set_index("key")
    for k in ("B1", "B2", "B3", "B4", "B5"):
        row = None if st is None else st.loc[k]
        base = nb.macro_name("LabelSens", k)
        add(
            base + "Point",
            nb.NA if row is None else nb.pct(row["sens"]),
            f"{k} under the label sensitivity, pp",
        )
        add(
            base + "CI",
            nb.NA if row is None else nb.ci(row["sens_lo"], row["sens_hi"], nb.pct),
            f"{k} under the label sensitivity: 95% CI",
        )
        add(
            base + "P",
            nb.NA if row is None else nb.pval(row["sens_p"]),
            f"{k} under the label sensitivity: Holm-adjusted p (RQ3 family)",
        )
    a = None if res is None else res.get("arms")
    add(
        "LabelSensArmsFlipped",
        nb.NA if a is None else nb.count(int(a["flips"].sum())),
        "rule arms, verdicts or precondition flags that differ under the label sensitivity",
    )
    add(
        "LabelSensVerdict",
        nb.NA if res is None else nb.tex_text(res["verdict"]),
        "label sensitivity, descriptive: does any verdict-relevant threshold flip",
    )
    return out
