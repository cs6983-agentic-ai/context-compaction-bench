"""PREREG amendment A5: the airline compaction effect at step caps 44 and 88, paired.

    python -m analysis.study.cap_compare --cap44 <eval dir> [...] --cap88 <eval dir> [...]
                                         --reference <eval dir> [...] --out <dir>
                                         [--exclusions <file>]

--cap88: the eval/ folder(s) of the cap-88 run (manifests/airline-cap88-qwen3.5-9b.json);
--cap44: the same episodes re-scored truncated at step 44 (<run>/eval-cap44/, same CSV schema);
--reference: the seeds 1–3 eval/ folders (consistency check only; never pooled).
Each --cap44/--cap88 folder also needs agent_writes.csv and gold_writes.csv (late writes).
Airline rows only. Exclusions as in the main analysis: episode-level entries (rule A2 included)
are applied and a seed rule A2 never scanned is refused. --exclusions (seeds 4–6:
analysis/study/exclusions-cap88.json) applies to --cap44/--cap88; the reference always uses the
registered analysis/study/exclusions.json.

Input checks (no step column is exported, so the caps are checked through their outcomes):
both caps hold the same episode ids; every episode ending at the cap at 88 also ends at the cap
at 44; every episode that does not end at the cap at 44 has the same termination and write counts
at both caps (it ended before step 44, so the cap cannot matter). Swapped or mismatched inputs
fail these. Seeds: a seed counts only if complete in all 13 conditions over the 26 airline study
tasks (harness.episode.task_ids) apart from excluded blocks; an incomplete seed is dropped with
a warning and named in the output; fewer than 2 complete seeds is an error.

Quantities (PREREG §4 machinery: one task-clustered bootstrap W over the 26 tasks, 2,000
replicates, seed 20261207, shared by every input, so all differences are paired by task):
  D           Acc(L0) − mean accuracy over L1–L4, r-pooled (T19's D1, domains._drop)
  headroom    mean of capped · n_missing / n_gold: the accuracy a larger cap could add at most
              if every missing write of a capped episode were made correctly (L0; L1–L4 pooled)
  G           recovery fraction (D(44) − D(88)) / (headroom_comp(44) − headroom_L0(44)): the share
              of the drop's recoverable part that cap 88 recovered (1 = as far as it can close)
  late_excess wrong-argument rate among LATE writes of L1–L4 (gold writes the cap-88 scoring
              matches to a write call made after the cap-44 cut: agent_call_index >= the
              episode's write calls at 44) minus L0's rate among all its writes at 88
  bound_88    D(88) − headroom_comp(88), D(88) + headroom_L0(88): the drop at any larger cap if
              capped episodes only ever fill missing writes
  delta       D(88) − 0.5 · D(44), D(88)/D(44), D(88) − D(44), and the pooled wrong-argument
              rise R (T20 wrong_given_matched, 88 − 44): descriptive only
  l3_gap      Acc(L3) − mean accuracy over L1 and L2, r-pooled
  capped      share of episodes ending at the cap, per policy (r-pooled), L1–L4 and L1+L2
  termination share of each termination reason per policy (point only); timeouts counted
Verdict (95% bounds): inconclusive if D(44) lower <= 0; recovers with more steps if G lower >
0.5 and late_excess lower <= 5 pp; loss persists at 2x steps if G upper < 0.5; otherwise mixed
(analysis/study/a5_sim.py gives the rule's operating characteristics). Consistency check: the CIs
of cap-44 minus reference, for D and the L1+L2 cap rate, both contain 0 (detects only large
drift; PREREG-A5-DRAFT).
Writes <out>/cap_compare.csv and <out>/cap_compare.md.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from analysis.study import descriptives as ds
from analysis.study import domains as dm
from analysis.study import exclusions as ex
from analysis.study import figures as fg
from analysis.study import stats

C = stats.Cond
DOMAIN = "airline"
RS = (0.3, 0.5, 0.7)
COMP = [C(p, RS) for p in fg.POLICIES]
L12 = [C("L1", RS), C("L2", RS)]
DESIGN = [C("L0")] + [C(p, r) for p in fg.POLICIES for r in RS]
HALF = 0.5  # recovers: G lower > HALF; persists: G upper < HALF
LATE_EXCESS_MAX = 0.05  # recovers also needs late_excess's lower 95% bound <= 5 pp
CAP, TIMEOUT = "max_steps", "timeout"
RECOVERS, PERSISTS = "recovers with more steps", "loss persists at 2x steps"
SAME = ["termination", "n_correct", "n_wrong_argument", "n_missing"]
COLUMNS = ["quantity", "policy", "cap", "point", "ci_lo", "ci_hi"]


def expected_tasks(excl: ex.Exclusions) -> frozenset:
    """{(airline, task)}: the study's airline tasks minus whole-task exclusions."""
    from harness.episode import task_ids  # τ² is needed only here

    whole = {e["task"] for e in excl.entries if e["scope"] == "task" and e["domain"] == DOMAIN}
    return frozenset((DOMAIN, t) for t in task_ids(DOMAIN) if t not in whole)


def load(dirs, excl: ex.Exclusions) -> pd.DataFrame:
    """Airline episodes of the eval folders, exclusions applied, with accuracy, n_matched,
    capped (0/1) and headroom."""
    eps = pd.concat(
        [pd.read_csv(Path(d) / "episodes.csv", dtype={"task": str}) for d in dirs],
        ignore_index=True,
    )
    twice = eps["episode_id"][eps["episode_id"].duplicated()]
    if len(twice):
        sys.exit(f"error: episode {twice.iloc[0]} is in more than one folder of {dirs}")
    eps = eps[eps["domain"] == DOMAIN]
    if eps.empty:
        sys.exit(f"error: no {DOMAIN} episodes in {dirs}")
    try:
        ex.check_a2_scanned(excl, eps["seed"].astype(int).value_counts().to_dict(), dirs)
    except ValueError as e:
        sys.exit(f"error: {e}")
    eps, _ = ex.filter_episodes(eps, excl)
    df = ds.derive(fg.prepare(eps))
    capped = (df["termination"] == CAP).astype(int)
    return df.assign(capped=capped, headroom=capped * df["n_missing"] / df["n_gold_writes"])


def _read(dirs, name, cols) -> pd.DataFrame:
    try:
        return pd.concat(
            [pd.read_csv(Path(d) / name, usecols=cols) for d in dirs], ignore_index=True
        )
    except FileNotFoundError as e:
        sys.exit(f"error: {e.filename} is missing (late writes need it)")


def late_writes(dirs44, dirs88) -> pd.DataFrame:
    """n_late_matched, n_late_wrong per episode id: gold writes the cap-88 scoring matches to a
    write call made after the cap-44 cut. The cut keeps a prefix of the write calls, so a call is
    late iff its index >= the episode's write-call count at 44."""
    at44 = _read(dirs44, "agent_writes.csv", ["episode_id"])["episode_id"].value_counts()
    g = _read(dirs88, "gold_writes.csv", ["episode_id", "label", "agent_call_index"])
    g = g[g["label"] != "missing"]
    late = g[g["agent_call_index"] >= g["episode_id"].map(at44).fillna(0)]
    by = late.groupby("episode_id")
    return pd.DataFrame(
        {
            "n_late_matched": by.size(),
            "n_late_wrong": by["label"].agg(lambda x: (x == "wrong-argument").sum()),
        }
    )


def with_late(df88, late) -> pd.DataFrame:
    return df88.assign(**{c: df88["episode_id"].map(late[c]).fillna(0) for c in late.columns})


def check_caps(df44, df88) -> None:
    """Exit unless the two inputs are one run scored at cap 44 and at cap 88 (module doc)."""
    a, b = df44.set_index("episode_id"), df88.set_index("episode_id")
    if set(a.index) != set(b.index):
        sys.exit(
            f"error: the caps hold different episodes ({len(set(a.index) ^ set(b.index))} "
            f"unmatched)"
        )
    b = b.loc[a.index]
    late = b.index[(b["capped"] == 1) & (a["capped"] == 0)]
    if len(late):
        sys.exit(
            f"error: {len(late)} episodes end at the cap at 88 but not at 44 (e.g. "
            f"{late[0]}): --cap44 and --cap88 are swapped or not the same run"
        )
    early = a["capped"] == 0
    diff = (a.loc[early, SAME] != b.loc[early, SAME]).any(axis=1)
    if diff.any():
        sys.exit(
            f"error: {int(diff.sum())} episodes that end before step 44 differ between the "
            f"caps (e.g. {diff.index[diff][0]}): not the same run"
        )


def complete(df, excl, expected, what) -> tuple[pd.DataFrame, list, dict]:
    """(rows of complete seeds, those seeds, {dropped seed: missing cells}); exits below 2."""
    outside = set(zip(df["domain"], df["task"])) - expected
    if outside:
        sys.exit(f"error: {what}: tasks outside the airline study set, e.g. {sorted(outside)[0]}")
    keep, gaps = stats.whole_seeds(df, DESIGN, excl.blocks(), expected)
    for s, g in gaps.items():
        print(
            f"WARNING: {what}: seed {s} dropped (incomplete: {g} (task, condition) cells missing)"
        )
    if len(keep) < 2:
        sys.exit(f"error: {what}: {len(keep)} complete seed(s) {keep}; A5 needs at least 2")
    return df[df["seed"].isin(keep)], keep, gaps


def _row(q, pol, cap, b: stats.Boot) -> dict:
    lo, hi = b.ci()
    return dict(zip(COLUMNS, (q, pol, cap, b.point, lo, hi)))


def per_cap(df, W, cap) -> tuple[dict, list[dict]]:
    """The A5 statistics of one input ({name: Boot}) and its rows."""
    b = {
        "drop": dm._drop(df, W, RS),
        "wrong": ds.pooled(df, "n_wrong_argument", "n_matched", COMP, W),
        "l3_gap": stats.boot_mean(df, "accuracy", C("L3", RS), W)
        - ds.pooled(df, "accuracy", None, L12, W),
        "capped_L1L2": ds.pooled(df, "capped", None, L12, W),
        "capped_comp": ds.pooled(df, "capped", None, COMP, W),
        "headroom_L0": stats.boot_mean(df, "headroom", C("L0"), W),
        "headroom_comp": ds.pooled(df, "headroom", None, COMP, W),
    }
    rows = [
        _row("drop", "L0 - L1-L4", cap, b["drop"]),
        _row("wrong_given_matched", "L1-L4", cap, b["wrong"]),
        _row("l3_gap", "L3 - mean(L1,L2)", cap, b["l3_gap"]),
        _row("capped", "L1+L2", cap, b["capped_L1L2"]),
        _row("capped", "L1-L4", cap, b["capped_comp"]),
        _row("headroom", "L0", cap, b["headroom_L0"]),
        _row("headroom", "L1-L4", cap, b["headroom_comp"]),
    ]
    for c in [C("L0")] + COMP:
        rows.append(_row("capped", c.policy, cap, stats.boot_mean(df, "capped", c, W)))
    share = pd.crosstab(df["policy"], df["termination"], normalize="index")
    rows += [
        dict(zip(COLUMNS, (f"termination:{t}", p, cap, share.at[p, t], None, None)))
        for p in share.index
        for t in share.columns
    ]
    rows.append(
        dict(
            zip(
                COLUMNS,
                ("timeouts", "all", cap, int((df["termination"] == TIMEOUT).sum()), None, None),
            )
        )
    )
    return b, rows


def decide(d44: stats.Boot, g: stats.Boot, excess: stats.Boot) -> str:
    """The A5 verdict from 95% bounds (a NaN bound never satisfies a condition)."""
    if not d44.ci()[0] > 0:
        return "inconclusive"
    lo, hi = g.ci()
    if lo > HALF and excess.ci()[0] <= LATE_EXCESS_MAX:
        return RECOVERS
    return PERSISTS if hi < HALF else "mixed"


def compare(df44, df88, ref, W) -> tuple[pd.DataFrame, dict]:
    """(every row, verdict record); df88 carries the late-write columns (with_late)."""
    b44, rows44 = per_cap(df44, W, "44")
    b88, rows88 = per_cap(df88, W, "88")
    bref, rowsref = per_cap(ref, W, "reference")
    delta = b88["drop"] - b44["drop"] * HALF
    g = (b44["drop"] - b88["drop"]) / (b44["headroom_comp"] - b44["headroom_L0"])
    late = ds.pooled(df88, "n_late_wrong", "n_late_matched", COMP, W)
    l0 = stats.boot_ratio(df88, "n_wrong_argument", "n_matched", C("L0"), W)
    v = {
        "b44": b44,
        "b88": b88,
        "delta": delta,
        "ratio": b88["drop"] / b44["drop"],
        "diff": b88["drop"] - b44["drop"],
        "rise": b88["wrong"] - b44["wrong"],
        "g": g,
        "late": late,
        "l0_wrong": l0,
        "excess": late - l0,
        "n_late": int(df88.loc[df88["policy"] != "L0", "n_late_matched"].sum()),
        "bound": (b88["drop"] - b88["headroom_comp"], b88["drop"] + b88["headroom_L0"]),
        "check": {k: b44[k] - bref[k] for k in ("drop", "capped_L1L2")},
        "timeouts": {
            c: int((d["termination"] == TIMEOUT).sum()) for c, d in (("44", df44), ("88", df88))
        },
        **{
            f"l0_capped{c}": stats.boot_mean(d, "capped", C("L0"), W)
            for c, d in (("44", df44), ("88", df88))
        },
    }
    v["verdict"] = decide(b44["drop"], g, v["excess"])
    v["consistent"] = {k: b.ci()[0] <= 0 <= b.ci()[1] for k, b in v["check"].items()}
    rows = (
        rows44
        + rows88
        + rowsref
        + [
            _row("drop", "L0 - L1-L4", "88/44", v["ratio"]),
            _row("drop", "L0 - L1-L4", "88-44", v["diff"]),
            _row("delta", "D88 - 0.5*D44", "88 vs 44", delta),
            _row("recovery_G", "(D44 - D88) / headroom gap at 44", "88 vs 44", g),
            _row("wrong_late", "L1-L4 late writes", "88", late),
            _row("wrong_given_matched", "L0", "88", l0),
            _row("late_excess", "L1-L4 late - L0", "88", v["excess"]),
            _row("drop_bound_lo", "D88 - headroom_comp(88)", "88", v["bound"][0]),
            _row("drop_bound_hi", "D88 + headroom_L0(88)", "88", v["bound"][1]),
            _row("wrong_given_matched", "L1-L4", "88-44", v["rise"]),
            _row("l3_gap", "L3 - mean(L1,L2)", "88-44", b88["l3_gap"] - b44["l3_gap"]),
            _row("drop", "L0 - L1-L4", "44-reference", v["check"]["drop"]),
            _row("capped", "L1+L2", "44-reference", v["check"]["capped_L1L2"]),
        ]
    )
    return pd.DataFrame(rows, columns=COLUMNS), v


def _pp(b: stats.Boot) -> str:
    lo, hi = b.ci()
    return f"{100 * b.point:.1f} [{100 * lo:.1f}, {100 * hi:.1f}]"


def verdict_md(v: dict, seeds, dropped: dict, n: int, inputs: dict) -> str:
    b44, b88, ratio, g = v["b44"], v["b88"], v["ratio"], v["g"]
    lo, hi = ratio.ci()
    glo, ghi = g.ci()
    ok = all(v["consistent"].values())
    return "\n".join(
        [
            "# PREREG A5: airline compaction effect at step caps 44 and 88",
            "",
            *[f"- {k}: {', '.join(map(str, p))}" for k, p in inputs.items()],
            f"- Seeds {', '.join(map(str, seeds))}; {n} airline episodes per cap"
            + (f"; dropped as incomplete: {dropped}" if dropped else "")
            + "; paired task-clustered "
            f"bootstrap ({b44['drop'].dist.size} replicates).",
            "",
            "| % (difference: pp), 95% CI | cap 44 | cap 88 | 88 − 44 |",
            "|---|---|---|---|",
            f"| Drop D, L0 − mean(L1–L4) | {_pp(b44['drop'])} | {_pp(b88['drop'])} "
            f"| {_pp(v['diff'])} |",
            f"| Wrong argument among writes made, L1–L4 | {_pp(b44['wrong'])} | {_pp(b88['wrong'])} "
            f"| {_pp(v['rise'])} |",
            f"| L3 − mean(L1, L2) accuracy | {_pp(b44['l3_gap'])} | {_pp(b88['l3_gap'])} "
            f"| {_pp(b88['l3_gap'] - b44['l3_gap'])} |",
            f"| L1+L2 episodes ending at the cap | {_pp(b44['capped_L1L2'])} "
            f"| {_pp(b88['capped_L1L2'])} | |",
            f"| L1–L4 episodes ending at the cap | {_pp(b44['capped_comp'])} "
            f"| {_pp(b88['capped_comp'])} | |",
            f"| L0 episodes ending at the cap | {_pp(v['l0_capped44'])} "
            f"| {_pp(v['l0_capped88'])} | |",
            f"| Headroom (missing writes of capped episodes), L1–L4 | {_pp(b44['headroom_comp'])} "
            f"| {_pp(b88['headroom_comp'])} | |",
            f"| Headroom, L0 | {_pp(b44['headroom_L0'])} | {_pp(b88['headroom_L0'])} | |",
            "",
            f"Recovery fraction G = (D(44) − D(88)) / (headroom L1–L4 − headroom L0 at 44): "
            f"{g.point:.3f} [{glo:.3f}, {ghi:.3f}]. Wrong argument among the {v['n_late']} late "
            f"L1–L4 writes (made after the cap-44 cut): {_pp(v['late'])}; L0 at 88: "
            f"{_pp(v['l0_wrong'])}; excess {_pp(v['excess'])} pp. Drop at any larger cap if capped "
            f"episodes only fill missing writes: {100 * v['bound'][0].point:.1f} to "
            f"{100 * v['bound'][1].point:.1f} pp.",
            "",
            f"Descriptive: D(88)/D(44) {ratio.point:.3f} [{lo:.3f}, {hi:.3f}]; D(88) − 0.5 · D(44) "
            f"{_pp(v['delta'])} pp. Wall-clock timeouts: {v['timeouts']['44']} at 44, "
            f"{v['timeouts']['88']} at 88.",
            "",
            f"**Verdict: {v['verdict']}.** (inconclusive: D(44) lower bound <= 0; {RECOVERS}: G "
            f"lower bound > {HALF} and late-write excess lower bound <= "
            f"{100 * LATE_EXCESS_MAX:.0f} pp; {PERSISTS}: G upper bound < {HALF}; otherwise "
            f"mixed. A loss that persists at 88 may need more than 88 steps or never recover: "
            f"this run cannot tell which.)",
            "",
            f"Consistency check (cap 44 − seeds 1–3: drop {_pp(v['check']['drop'])} pp, L1+L2 cap "
            f"rate {_pp(v['check']['capped_L1L2'])} pp; each CI must contain 0; it detects only "
            f"large drift): "
            + (
                "consistent."
                if ok
                else "INCONSISTENT ("
                + ", ".join(k for k, x in v["consistent"].items() if not x)
                + "): the verdict is a within-run, exploratory result only (A5)."
            ),
            "",
        ]
    )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cap44", type=Path, nargs="+", required=True, help="eval folder(s), cap 44")
    ap.add_argument("--cap88", type=Path, nargs="+", required=True, help="eval folder(s), cap 88")
    ap.add_argument(
        "--reference",
        type=Path,
        nargs="+",
        required=True,
        help="seeds 1-3 eval folders (consistency check)",
    )
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--exclusions",
        type=Path,
        default=None,
        help="exclusions file of --cap44/--cap88 (default analysis/study/exclusions.json)",
    )
    a = ap.parse_args(argv)
    excl, ref_excl = ex.load(a.exclusions), ex.load()
    df44, df88 = load(a.cap44, excl), load(a.cap88, excl)
    check_caps(df44, df88)
    df88 = with_late(df88, late_writes(a.cap44, a.cap88))
    expected = expected_tasks(excl)
    if expected_tasks(ref_excl) != expected:
        sys.exit("error: the two exclusions files exclude different whole tasks")
    df88, seeds, dropped = complete(df88, excl, expected, "cap 88")
    df44 = df44[df44["seed"].isin(seeds)]
    ref, _, _ = complete(load(a.reference, ref_excl), ref_excl, expected, "reference")
    W = stats.weights(
        {DOMAIN: sorted(t for _, t in expected)},
        excluded=excl.blocks() | ref_excl.blocks(),
        expected=expected,
    )
    table, v = compare(df44, df88, ref, W)
    a.out.mkdir(parents=True, exist_ok=True)
    table.to_csv(a.out / "cap_compare.csv", index=False)
    md = verdict_md(
        v,
        seeds,
        dropped,
        len(df88),
        {"cap 44": a.cap44, "cap 88": a.cap88, "reference": a.reference},
    )
    (a.out / "cap_compare.md").write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
