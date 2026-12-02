"""Compaction regime per episode, from the traces (fp4-35k.7; PREREG §5.4 "overshoot counts").

Descriptive only: no verdict, no Holm family. PREREG §5.4 lists overshoot counts among the
descriptives, but no code computed them, and the review (R1-1, V5) found that the airline
budgets put compaction in another regime than retail: a round often cannot reach r·B because
the units no policy may compact (D11: the newest unit and the newest tool unit, e.g. a large
search_onestop_flight result or a 2,048-token agent reply) exceed r·B on their own. Masking
then falls back to truncation and the customer's request leaves the view.

Per round (one `compaction` record of a trace; every fired round, noop rounds included):
  overshoot       tokens_after > target (= int(r·B); tokens are integers, so the same as
                  > r·B). Checked against the logged `overshoot` flag.
  above_b         tokens_after > B: the view is still over the trigger, so the next call
                  fires again unless the episode ends.
  refire          a round also fired at the previous model call (back-to-back firing).
  next_fire       a round fires at the next model call; later_fire: at any later call.
  rule            the event's rule: mask, mask+truncate, truncate, summarize,
                  summarize+truncate, summarize_failed[+truncate], none. truncating = the
                  rule contains "truncate"; pure_mask = the rule is "mask".
  stub            the view after the round holds no customer turn, so the user-query guard put
                  the stub in front (the customer's request was replaced by the stub).
  protected_tokens  tokens (harness.tokens.count_tokens, as the trigger counts them) of the
                  protected units alone at that round: history cut to the round's
                  history_len, harness.context_manager.units / protected (the stub and the
                  summary block not counted). protected_over: protected_tokens > target.
                  floor_over: protected_tokens + the summary block's tokens > target (the
                  summary block counts toward the budget, FP2 §2.3). view_floor: the view
                  after the round holds exactly the protected units (nothing compactable
                  was left).
Per episode: counts of the above (n_rounds, n_overshoot, n_above_b, n_refire,
  n_overshoot_refired (overshoots followed by a later round), n_above_b_next, n_truncating,
  n_pure_mask, n_stub, n_rule_<rule>; n_protected_over, n_floor_over and n_view_floor count
  among the overshoot rounds) and
  first_fire_call (the model call of the first compacting round). Cached in
  <out>/cache/regime_episodes.csv while the trace's sha256 and CACHE_VERSION are unchanged;
  the τ² sim (for the history) is read only for episodes with a round.
Shares (T26): ratio of sums over the analysed episodes (A2 blocks and every other exclusion
  already applied by the caller), e.g. Σ overshoot rounds / Σ rounds, per domain × policy
  (L1–L4 and pooled "L1-L4") × r (each and pooled "all"); protected_over is a share of the
  overshoot rounds. 95% CIs from the registered task-clustered bootstrap W (stats.py: seed
  20261207, 2000 replicates); replicates whose denominator is 0 are dropped and counted.
  Per-seed points are in regime.json ("by_seed").
Also two paper numbers that need no new data: FirstFireCall (median first_fire_call over the
  L1–L4 episodes that compacted) and LZeroMedianTokensSinceVisible (median
  tokens_since_visible_l0 over the leaves of T15's denominator: high-information, non-derived
  gold-write leaves of L0 episodes, with a value).

Writes <out>/regime.json, <out>/tables/T26_compaction_regime.{csv,tex,md} and numbers.tex
macros (macros(); \\NA when skipped with --no-regime or when a trace is missing).
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.study import numbers as nb
from analysis.study import stats
from analysis.study.simulator_noise import SEED_NAMES
from harness.runlog import sha256_file

TABLE = "T26_compaction_regime"
JSON = "regime.json"
CACHE_FILE = "regime_episodes.csv"
CACHE_VERSION = 1
SECTION = "Compaction regime (fp4-35k.7; PREREG 5.4 overshoot counts, descriptive)"
POLICIES = ("L1", "L2", "L3", "L4")
POOLED = "L1-L4"
ALL_R = "all"
RULES = (
    "mask",
    "mask+truncate",
    "truncate",
    "summarize",
    "summarize+truncate",
    "summarize_failed",
    "summarize_failed+truncate",
    "none",
)
DOMAINS = ("airline", "retail")


def rule_column(rule: str) -> str:
    return "n_rule_" + rule.replace("+", "_")


FLAGS = {  # per-episode count column: the round flag it sums
    "n_overshoot": "overshoot",
    "n_above_b": "above_b",
    "n_refire": "refire",
    "n_truncating": "truncating",
    "n_pure_mask": "pure_mask",
    "n_stub": "stub",
    "n_protected_over": "protected_over",
    "n_floor_over": "floor_over",
    "n_view_floor": "view_floor",
}
OVERSHOOT_ONLY = ("n_protected_over", "n_floor_over", "n_view_floor")
COUNT_COLUMNS = (
    "n_rounds",
    "n_noop",
    *FLAGS,
    "n_overshoot_refired",
    "n_above_b_next",
    *(rule_column(r) for r in RULES),
)
# T26 shares: name -> (numerator, denominator, label)
SHARES = {
    "overshoot": ("n_overshoot", "n_rounds", "Over r*B"),
    "above_b": ("n_above_b", "n_rounds", "Over B"),
    "refire": ("n_refire", "n_rounds", "Back-to-back"),
    "truncating": ("n_truncating", "n_rounds", "Truncates"),
    "pure_mask": ("n_pure_mask", "n_rounds", "Pure mask"),
    "stub": ("n_stub", "n_rounds", "Stub"),
    "protected_over": ("n_protected_over", "n_overshoot", "Protected > r*B (of over)"),
    "floor_over": ("n_floor_over", "n_overshoot", "Protected+summary > r*B (of over)"),
}


# --- rounds of one episode -----------------------------------------------------------------------


def round_rows(
    records: list[dict],
    protected: Callable[[int], tuple[int, list]] | None,
    summary_tokens: Callable[[str], int] | None = None,
) -> list[dict]:
    """One row per compaction record. protected(history_len) -> (tokens of the protected
    units, their history indices), or None when the history is not available (the protected
    columns are then None). summary_tokens(block) counts the snapshot's summary block as the
    budget does (SUMMARY_SEP included)."""
    comps = [r for r in records if r.get("kind") == "compaction"]
    calls = [r["call"] for r in comps]
    fired = set(calls)
    out = []
    for i, r in enumerate(comps):
        e, snap = r["event"], r.get("snapshot") or {}
        after, target, B = int(e["tokens_after"]), int(e["target"]), int(e["B"])
        over = after > target
        if "overshoot" in e and bool(e["overshoot"]) != over:
            raise ValueError(
                f"call {r['call']}: logged overshoot {e['overshoot']} but "
                f"tokens_after {after} vs target {target}"
            )
        rule = e["rule"]
        block = snap.get("summary")
        st = (summary_tokens(block) if summary_tokens else 0) if block else 0
        row = {
            "call": r["call"],
            "rule": rule,
            "B": B,
            "target": target,
            "tokens_before": int(e["tokens_before"]),
            "tokens_after": after,
            "overshoot": over,
            "above_b": after > B,
            "refire": r["call"] - 1 in fired,
            "next_fire": r["call"] + 1 in fired,
            "later_fire": i < len(comps) - 1,
            "stub": bool(e.get("stub")),
            "compacted": bool(e.get("compacted", True)),
            "truncating": "truncate" in rule,
            "pure_mask": rule == "mask",
            "summary_tokens": st,
            "protected_tokens": None,
            "protected_over": None,
            "floor_over": None,
            "view_floor": None,
        }
        if protected is not None:
            hl = int(e.get("history_len", snap.get("history_len")))
            pt, idx = protected(hl)
            row.update(
                protected_tokens=int(pt),
                protected_over=pt > target,
                floor_over=pt + st > target,
                view_floor=sorted(snap.get("view_idx", [])) == sorted(idx),
            )
        out.append(row)
    return out


def episode_counts(rows: list[dict]) -> dict:
    """Per-episode counts (COUNT_COLUMNS) and first_fire_call from round_rows."""
    c = dict.fromkeys(COUNT_COLUMNS, 0)
    c["n_rounds"] = len(rows)
    for r in rows:
        if r["rule"] not in RULES:
            raise ValueError(f"unknown compaction rule {r['rule']!r} at call {r['call']}")
        c[rule_column(r["rule"])] += 1
        c["n_noop"] += not r["compacted"]
        for col, flag in FLAGS.items():
            # the protected-unit flags count among the overshoot rounds only
            c[col] += bool(r[flag]) and (col not in OVERSHOOT_ONLY or r["overshoot"])
        c["n_overshoot_refired"] += r["overshoot"] and r["later_fire"]
        c["n_above_b_next"] += r["above_b"] and r["next_fire"]
    first = [r["call"] for r in rows if r["compacted"]]
    c["first_fire_call"] = first[0] if first else np.nan
    return c


def protected_view(history: list[dict], history_len: int, count=None) -> tuple[int, list]:
    """(tokens, indices) of the protected units of history[:history_len] (D11)."""
    from harness.context_manager import protected, units

    if count is None:
        from harness.tokens import count_tokens as count
    h = history[:history_len]
    idx = sorted(protected(h, units(h)))
    return count([h[i] for i in idx]), idx


# --- traces on disk ------------------------------------------------------------------------------


def episode_row(trace_path: str) -> dict:
    """Counts of one episode from its trace (and its sim, when it has a round)."""
    from harness import tokens
    from harness.context_manager import SUMMARY_SEP
    from harness.trace import read_trace

    records = read_trace(trace_path)
    meta = records[0]
    prot = summ = None
    if any(r.get("kind") == "compaction" for r in records):
        from harness.tau2_adapter import load_simulation, to_dicts

        tokens.configure(meta["tokenizer"])
        if meta.get("tokenizer_sha256") not in (None, tokens.tokenizer_sha256()):
            raise ValueError(f"{trace_path}: tokenizer sha256 differs from the run's")
        sim = load_simulation(trace_path.replace(".trace.jsonl.gz", ".sim.json.gz"))
        history = to_dicts(sim.messages)
        prot = lambda hl: protected_view(history, hl)  # noqa: E731
        summ = lambda block: tokens.count_text(SUMMARY_SEP + block)  # noqa: E731
    return {"episode_id": meta["episode_id"], **episode_counts(round_rows(records, prot, summ))}


def compute(
    runs: Sequence[Path], episode_ids, cache_dir: Path | None = None, log=print
) -> pd.DataFrame:
    """Per-episode counts for every episode id, reusing <cache_dir>/CACHE_FILE rows whose
    trace sha256 and CACHE_VERSION match (cache_cost's per-trace cache)."""
    from analysis.study import cache_cost as cc

    paths = cc.trace_paths(runs, list(episode_ids))
    shas = {eid: sha256_file(p) for eid, p in paths.items()}
    cached = pd.DataFrame()
    cache_path = None if cache_dir is None else Path(cache_dir) / CACHE_FILE
    if cache_path is not None and cache_path.exists():
        old = pd.read_csv(cache_path)
        ok = old["episode_id"].map(shas).eq(old["trace_sha256"]) & old["cache_version"].eq(
            CACHE_VERSION
        )
        cached = old[ok].drop_duplicates("episode_id")
    have = set(cached.get("episode_id", []))
    todo = [e for e in paths if e not in have]
    rows = []
    if todo:
        from harness.config import quiet_logs

        quiet_logs("ERROR")
        log(f"compaction regime: reading {len(todo)} traces ({len(paths) - len(todo)} cached)")
        rows = [
            {**episode_row(paths[e]), "trace_sha256": shas[e], "cache_version": CACHE_VERSION}
            for e in todo
        ]
    table = pd.concat([cached, pd.DataFrame(rows)], ignore_index=True)
    if cache_path is not None and rows:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(cache_path, index=False)
    return table.set_index("episode_id").loc[list(paths)].reset_index()


# --- estimates -----------------------------------------------------------------------------------


def attach(df: pd.DataFrame, counts: pd.DataFrame) -> pd.DataFrame:
    """df with the per-episode counts (a copy)."""
    cols = ["episode_id", *COUNT_COLUMNS, "first_fire_call"]
    out = df.merge(counts[cols], on="episode_id", how="left", validate="one_to_one")
    if out[list(COUNT_COLUMNS)].isna().any().any():
        raise ValueError("compaction regime: an analysed episode has no counts")
    return out


def _num(x):
    return None if x is None or not np.isfinite(x) else float(x)


def _r_label(r) -> str:
    return ALL_R if r == ALL_R else f"{float(r):g}"


def _rows(d: pd.DataFrame, domain: str, policy: str, r) -> pd.DataFrame:
    sub = d[d["domain"] == domain]
    sub = sub[sub["policy"].isin(POLICIES)] if policy == POOLED else sub[sub["policy"] == policy]
    if r != ALL_R:
        sub = sub[np.isclose(sub["r"].to_numpy(dtype=float), float(r), atol=1e-9)]
    return sub


def _share(rows: pd.DataFrame, num: str, den: str, W: stats.BootWeights) -> dict:
    """Ratio of sums Σnum/Σden with the task-clustered bootstrap (replicates with Σden = 0
    dropped)."""
    num_t, den_t = stats._task_sums(rows, num, den, W)
    total = den_t.sum()
    point = float(num_t.sum() / total) if total else np.nan
    with np.errstate(divide="ignore", invalid="ignore"):
        dist = (W.matrix @ num_t) / (W.matrix @ den_t)
    ok = np.isfinite(dist)
    lo, hi = stats.percentile_ci(dist[ok]) if ok.any() else (np.nan, np.nan)
    return {"point": point, "lo": lo, "hi": hi, "defined": int(ok.sum())}


def estimates(d: pd.DataFrame, W: stats.BootWeights) -> dict:
    """T26 rows: per domain × policy (and pooled) × r (and pooled), every share with its CI."""
    from analysis.study import figures as fg

    d = fg.figure_frame(d, W.excluded, W.expected)
    rs = fg.r_values(d[d["policy"].isin(POLICIES)])
    rows = []
    for dom in DOMAINS:
        Wd = W.subset([dom])
        for p in (*POLICIES, POOLED):
            for r in (*rs, ALL_R):
                sub = _rows(d, dom, p, r)
                row = {
                    "domain": dom,
                    "policy": p,
                    "r": _r_label(r),
                    "seeds": ",".join(str(int(s)) for s in sorted(sub["seed"].unique())),
                    "n_episodes": int(len(sub)),
                }
                for col in COUNT_COLUMNS:
                    row[col] = int(sub[col].sum())
                for name, (num, den, _) in SHARES.items():
                    s = (
                        _share(sub, num, den, Wd)
                        if len(sub)
                        else {"point": np.nan, "lo": np.nan, "hi": np.nan, "defined": 0}
                    )
                    row[name] = _num(s["point"])
                    row[f"{name}_lo"], row[f"{name}_hi"] = _num(s["lo"]), _num(s["hi"])
                    if s["defined"] < W.n_boot:
                        row[f"{name}_boot_defined"] = s["defined"]
                rows.append(row)
    return {
        "rows": rows,
        "rs": [float(r) for r in rs],
        "seeds": sorted(int(s) for s in d["seed"].unique()),
    }


def by_seed(d: pd.DataFrame) -> list[dict]:
    """Per-seed counts and point shares, per domain × policy (and pooled) × r (and pooled)."""
    rs = sorted(float(r) for r in d.loc[d["policy"].isin(POLICIES), "r"].dropna().unique())
    out = []
    for seed in sorted(int(s) for s in d["seed"].unique()):
        ds = d[d["seed"] == seed]
        for dom in DOMAINS:
            for p in (*POLICIES, POOLED):
                for r in (*rs, ALL_R):
                    sub = _rows(ds, dom, p, r)
                    row = {
                        "seed": seed,
                        "domain": dom,
                        "policy": p,
                        "r": _r_label(r),
                        "n_episodes": int(len(sub)),
                    }
                    for col in COUNT_COLUMNS:
                        row[col] = int(sub[col].sum())
                    for name, (num, den, _) in SHARES.items():
                        row[name] = float(row[num] / row[den]) if row[den] else None
                    out.append(row)
    return out


def first_fire_median(d: pd.DataFrame) -> float | None:
    """Median model call of the first compacting round, L1–L4 episodes that compacted."""
    x = d.loc[d["policy"].isin(POLICIES), "first_fire_call"].dropna()
    return float(np.median(x)) if len(x) else None


def l0_median_tokens_since_visible(df: pd.DataFrame, leaves: pd.DataFrame | None):
    """Median tokens_since_visible_l0 over the leaves of T15's denominator (secondary.prepare:
    high-information, not derived by the L0-run label) in the analysed L0 episodes."""
    from analysis.study import secondary as sec

    need = ("episode_id", "low_info", "provenance_l0", "tokens_since_visible_l0")
    if leaves is None or any(c not in leaves.columns for c in need):
        return None
    l0 = set(df.loc[df["policy"] == "L0", "episode_id"])
    lv = leaves[leaves["episode_id"].isin(l0)]
    hi = lv[~sec._bool(lv["low_info"]).fillna(False).astype(bool)]
    hi = hi[hi["provenance_l0"] != "derived"]
    x = pd.to_numeric(hi["tokens_since_visible_l0"], errors="coerce").dropna()
    return float(np.median(x)) if len(x) else None


def validation(counts: pd.DataFrame, df: pd.DataFrame) -> dict:
    """The trace counts against episodes.csv: fired rounds = rounds + noop_rounds, and the
    first compacting call = first_round_call."""
    m = df[["episode_id", "rounds", "noop_rounds", "first_round_call"]].merge(
        counts[["episode_id", "n_rounds", "first_fire_call"]], on="episode_id"
    )
    rounds_bad = (m["n_rounds"] != m["rounds"] + m["noop_rounds"]).sum()
    a = pd.to_numeric(m["first_round_call"], errors="coerce")
    b = pd.to_numeric(m["first_fire_call"], errors="coerce")
    first_bad = (~((a == b) | (a.isna() & b.isna()))).sum()
    return {
        "n_episodes": int(len(counts)),
        "n_rounds": int(counts["n_rounds"].sum()),
        "round_mismatch_episodes": int(rounds_bad),
        "first_call_mismatch_episodes": int(first_bad),
    }


def document(d: pd.DataFrame, counts: pd.DataFrame, leaves, W: stats.BootWeights) -> dict:
    return {
        "description": "Descriptive (fp4-35k.7; PREREG 5.4 overshoot counts), not a "
        "verdict: per-round compaction outcomes rebuilt from the traces. "
        "See analysis/study/regime.py for the definitions.",
        "validation": validation(counts, d),
        "estimates": estimates(d, W),
        "by_seed": by_seed(d),
        "first_fire_call_median": first_fire_median(d),
        "l0_median_tokens_since_visible": l0_median_tokens_since_visible(d, leaves),
        "bootstrap": {"n_boot": W.n_boot, "seed": W.seed},
        "runtime_s": None,
    }


def run(
    df: pd.DataFrame,
    leaves,
    runs: Sequence[Path],
    W: stats.BootWeights,
    cache_dir: Path | None,
    log=print,
) -> dict | None:
    """The regime document, or None (printed reason) when the traces cannot be read."""
    t0 = time.perf_counter()
    try:
        counts = compute(runs, df["episode_id"].tolist(), cache_dir, log)
    except (OSError, ImportError) as e:
        log(f"skip T26 (compaction regime): {type(e).__name__}: {e}")
        return None
    doc = document(attach(df, counts), counts, leaves, W)
    doc["runtime_s"] = round(time.perf_counter() - t0, 1)
    v = doc["validation"]
    log(
        f"compaction regime: {v['n_episodes']} episodes, {v['n_rounds']} rounds; "
        f"{v['round_mismatch_episodes']} episodes whose round count differs from episodes.csv, "
        f"{v['first_call_mismatch_episodes']} whose first round call differs; "
        f"{doc['runtime_s']} s"
    )
    return doc


# --- outputs -------------------------------------------------------------------------------------


def _pct_ci(p, lo, hi) -> str:
    if p is None or pd.isna(p):
        return ""
    s = f"{100 * p:.1f}"
    if lo is None or pd.isna(lo):
        return s
    return f"{s} [{100 * lo:.1f}, {100 * hi:.1f}]"


def table(doc: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = pd.DataFrame(doc["estimates"]["rows"])
    shown = pd.DataFrame(
        {
            "domain": raw["domain"],
            "policy": raw["policy"],
            "r": raw["r"],
            "episodes": raw["n_episodes"],
            "rounds": raw["n_rounds"],
        }
    )
    for name, (_, _, label) in SHARES.items():
        shown[label] = [
            _pct_ci(p, a, b) for p, a, b in zip(raw[name], raw[f"{name}_lo"], raw[f"{name}_hi"])
        ]
    shown.loc[~raw["policy"].isin(["L2"]), "Pure mask"] = ""
    return raw, shown


def write(doc: dict | None, out, tabs) -> list[Path]:
    """<out>/regime.json and tables/T26_compaction_regime; nothing when doc is None."""
    if doc is None:
        return []
    import json

    from analysis.study import figures as fg

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / JSON
    path.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
    raw, shown = table(doc)
    b = doc["bootstrap"]
    cap = (
        "Compaction regime per round (descriptive, PREREG 5.4 overshoot counts; no verdict). "
        "Share of fired rounds, in percent: view after the round above r*B (Over r*B) or "
        "above B (Over B, so the next call fires again); round fired at the call right "
        "after another round (Back-to-back); rule includes truncation (Truncates); L2 rule "
        "is masking alone (Pure mask); no customer turn left in view, stub in front (Stub); "
        "and, of the Over r*B rounds, those whose protected units (newest unit and newest "
        "tool unit, D11) alone exceed r*B, or do so with the summary block (L3/L4), which "
        "counts toward the budget. Ratio of sums; 95% CIs from the task-clustered "
        f"bootstrap (seed {b['seed']}, {b['n_boot']} replicates). L1-L4: policies pooled; "
        "r all: r pooled."
    )
    return [path, *fg.write_table(raw, tabs, TABLE, caption=cap, display=shown)]


# count macros per domain (L1-L4, r pooled): (column, name suffix, what)
COUNT_MACROS = (
    ("n_rounds", "Rounds", "rounds"),
    ("n_overshoot", "OvershootRounds", "rounds ending above r*B"),
    ("n_above_b", "AboveBRounds", "rounds ending above B"),
    ("n_overshoot_refired", "OvershootRefiredRounds", "overshoot rounds followed by another round"),
    (
        "n_protected_over",
        "ProtectedOverRounds",
        "overshoot rounds whose protected units alone exceed r*B",
    ),
    (
        "n_floor_over",
        "FloorOverRounds",
        "overshoot rounds whose protected units plus the summary block exceed r*B",
    ),
    (
        "n_view_floor",
        "ViewFloorRounds",
        "overshoot rounds whose view after the round held only the protected units",
    ),
)


def macros(doc: dict | None, prefix: str = "") -> dict:
    """numbers.tex macros; the same names whatever the data, \\NA without a document.

    Shares in percent, policies L1–L4 pooled unless named, analysed seeds pooled:
      Airline/RetailOvershootR<r> (+CI, +SeedOne/SeedTwo/SeedThree points), RetailOvershootMax
      (max over r; +SeedOne/SeedTwo/SeedThree), AirlineAboveBShare (+CI), AirlineAboveBRounds,
      AirlineRefireShare (+CI), AirlineOvershootRounds, AirlineProtectedOverRounds,
      AirlineProtectedOverShare (of the overshoot rounds; +CI), AirlineFloorOverShare and
      AirlineFloorOverRounds (protected + summary block > r·B), AirlineViewFloorRounds
      (overshoots that left only the protected units), and the same Retail ones;
      L2 (masking): AirlineMaskTruncShare, RetailMaskPureShare, Airline/RetailMaskStubShare
      (+CI, +R<r>); FirstFireCall; LZeroMedianTokensSinceVisible.
    """
    out: dict = {}
    est = (
        {}
        if doc is None
        else {(x["domain"], x["policy"], x["r"]): x for x in doc["estimates"]["rows"]}
    )
    seeds = (
        {}
        if doc is None
        else {(x["seed"], x["domain"], x["policy"], x["r"]): x for x in doc["by_seed"]}
    )
    rs = ("0.3", "0.5", "0.7")

    def add(name, value, what):
        nb._add(out, prefix + name, value, what, SECTION)

    def get(dom, p, r):
        return est.get((dom, p, r)) or {}

    def share(name, dom, p, r, key, what, with_ci=True):
        x = get(dom, p, r)
        add(name, nb.pct(x.get(key)), what)
        if with_ci:
            add(
                name + "CI",
                nb.ci(x.get(f"{key}_lo"), x.get(f"{key}_hi"), nb.pct),
                what + ", 95% CI",
            )

    for dom in DOMAINS:
        D = nb.macro_name(dom)
        for r in rs:
            share(
                nb.macro_name(D, "Overshoot", "r" + r),
                dom,
                POOLED,
                r,
                "overshoot",
                f"{dom} rounds (L1-L4) at r={r} ending above r*B, %",
            )
            for s, S in SEED_NAMES.items():
                x = seeds.get((s, dom, POOLED, r)) or {}
                add(
                    nb.macro_name(D, "Overshoot", "r" + r, S),
                    nb.pct(x.get("overshoot")),
                    f"{dom} rounds (L1-L4) at r={r} ending above r*B, seed {s}, %",
                )
        vals = [get(dom, POOLED, r).get("overshoot") for r in rs]
        vals = [v for v in vals if v is not None]
        add(
            f"{D}OvershootMax",
            nb.pct(max(vals)) if vals else nb.NA,
            f"{dom}: largest share over r of rounds (L1-L4) ending above r*B, %",
        )
        for s, S in SEED_NAMES.items():
            v = [(seeds.get((s, dom, POOLED, r)) or {}).get("overshoot") for r in rs]
            v = [x for x in v if x is not None]
            add(
                f"{D}OvershootMax{S}",
                nb.pct(max(v)) if v else nb.NA,
                f"{dom}: largest share over r of rounds ending above r*B, seed {s}, %",
            )
        a = get(dom, POOLED, ALL_R)
        share(
            f"{D}AboveBShare",
            dom,
            POOLED,
            ALL_R,
            "above_b",
            f"{dom} rounds (L1-L4, r pooled) ending above B, %",
        )
        share(
            f"{D}RefireShare",
            dom,
            POOLED,
            ALL_R,
            "refire",
            f"{dom} rounds (L1-L4, r pooled) fired at the call right after another round, %",
        )
        share(
            f"{D}ProtectedOverShare",
            dom,
            POOLED,
            ALL_R,
            "protected_over",
            f"{dom} overshoot rounds whose protected units alone exceed r*B, %",
        )
        share(
            f"{D}FloorOverShare",
            dom,
            POOLED,
            ALL_R,
            "floor_over",
            f"{dom} overshoot rounds whose protected units plus the summary block exceed r*B, %",
        )
        for col, name, what in COUNT_MACROS:
            add(f"{D}{name}", nb.count(a.get(col)), f"{dom} (L1-L4, r pooled): {what}")
        share(
            f"{D}MaskTruncShare",
            dom,
            "L2",
            ALL_R,
            "truncating",
            f"{dom} L2 rounds whose rule includes truncation, %",
        )
        share(
            f"{D}MaskPureShare",
            dom,
            "L2",
            ALL_R,
            "pure_mask",
            f"{dom} L2 rounds that only masked, %",
        )
        share(
            f"{D}MaskStubShare",
            dom,
            "L2",
            ALL_R,
            "stub",
            f"{dom} L2 rounds leaving no customer turn in view (stub), %",
        )
        for r in rs:
            share(
                nb.macro_name(D, "MaskStubShare", "r" + r),
                dom,
                "L2",
                r,
                "stub",
                f"{dom} L2 rounds at r={r} leaving no customer turn in view, %",
                with_ci=False,
            )
    ff = None if doc is None else doc.get("first_fire_call_median")
    add(
        "FirstFireCall",
        nb.NA if ff is None else f"{ff:g}",
        "median model call of the first compacting round, L1-L4 episodes that compacted",
    )
    tv = None if doc is None else doc.get("l0_median_tokens_since_visible")
    add(
        "LZeroMedianTokensSinceVisible",
        nb.count(tv),
        "L0: median tokens between a high-information value's last visible copy and its "
        "write (T15 leaves)",
    )
    return out
