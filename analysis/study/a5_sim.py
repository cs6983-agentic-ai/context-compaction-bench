"""A5 operating characteristics: P(each verdict) under simulated cap-88 runs built from seeds 1–3.

    python -m analysis.study.a5_sim --reference <seed 1–3 eval dirs> [--sims 400] [--out <csv>]

One simulated run:
- cap 44: seeds 4–6 drawn as whole (task, seed) blocks, with replacement, from the seeds 1–3
  airline episodes (registered exclusions): seed-level resampling noise;
- cap 88: in every episode capped at 44, in both arms, each missing gold write is made correctly
  with probability f and wrongly with probability min(1 − f, f·q/(1 − q)), so late writes misfill
  at rate q (less at f near 1); an episode with no write left missing ends normally. q is L0's
  wrong-argument rate among writes made ("clean") or L1–L4's ("misfill"), from seeds 1–3 at
  cap 44. Recovery is drawn per write ("write": independent, the narrowest case) or per task
  ("task": each task recovers fully with probability f, else not at all: the widest case).
cap_compare.compare then gives the verdict (seeds 1–3 as the reference), under the shared W.
Also reported: the verdict of the earlier draft rule (Δ = D(88) − 0.5 · D(44), pooled wrong rise R)
and G's mean CI half-width. (The consistency check is not simulated: resampled seeds share
blocks with the reference, which would understate its CI.)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.study import cap_compare as cc
from analysis.study import exclusions as ex
from analysis.study import stats

FS = (0.0, 0.25, 0.5, 0.75, 1.0)
VERDICTS = ["inconclusive", cc.RECOVERS, cc.PERSISTS, "mixed"]
OLD = {cc.RECOVERS: "step budget", cc.PERSISTS: "lost state"}


def old_rule(v) -> str:
    """The earlier draft: Δ = D(88) − 0.5 · D(44) and the pooled wrong rise R (5 pp)."""
    if not v["b44"]["drop"].ci()[0] > 0:
        return "inconclusive"
    lo, hi = v["delta"].ci()
    if hi < 0 and v["rise"].ci()[1] < cc.LATE_EXCESS_MAX:
        return cc.RECOVERS
    return cc.PERSISTS if lo > 0 else "mixed"


def resample(ref, rng) -> pd.DataFrame:
    """Seeds 4–6: per (task, new seed) one (task, seed) block of ref, drawn with replacement."""
    blocks = {k: g for k, g in ref.groupby(["task", "seed"])}
    by_task = {}
    for t, s in blocks:
        by_task.setdefault(t, []).append(s)
    out = []
    for t, seeds in by_task.items():
        for new in (4, 5, 6):
            b = blocks[(t, seeds[rng.integers(len(seeds))])]
            out.append(b.assign(seed=new, episode_id=b["episode_id"] + f"_n{new}"))
    return pd.concat(out, ignore_index=True)


def at88(df44, f, q, rng) -> pd.DataFrame:
    """The cap-88 view: capped episodes fill missing writes (module doc), with late counts."""
    f = np.broadcast_to(np.asarray(f, dtype=float), (len(df44),))[:, None]  # scalar or per row
    w = np.minimum(1 - f, f * q / (1 - q))
    m = (df44["capped"] * df44["n_missing"]).to_numpy()
    u = rng.random((len(df44), int(m.max()) if len(m) else 0))
    live = np.arange(u.shape[1]) < m[:, None]
    ok = ((u < f) & live).sum(1)
    bad = ((u >= f) & (u < f + w) & live).sum(1)
    d = df44.assign(
        n_correct=df44["n_correct"] + ok,
        n_wrong_argument=df44["n_wrong_argument"] + bad,
        n_missing=df44["n_missing"] - ok - bad,
        n_late_matched=ok + bad,
        n_late_wrong=bad,
    )
    d["n_matched"] = d["n_gold_writes"] - d["n_missing"]
    d["accuracy"] = d["n_correct"] / d["n_gold_writes"]
    d["capped"] = ((d["capped"] == 1) & (d["n_missing"] > 0)).astype(int)
    d["headroom"] = d["capped"] * d["n_missing"] / d["n_gold_writes"]
    return d


def simulate(ref, W, sims, seed=20261130) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    comp = ref["policy"] != "L0"
    qs = {
        "clean": ref.loc[~comp, "n_wrong_argument"].sum() / ref.loc[~comp, "n_matched"].sum(),
        "misfill": ref.loc[comp, "n_wrong_argument"].sum() / ref.loc[comp, "n_matched"].sum(),
    }
    rows = []
    tasks = ref["task"].unique()
    for mode, label, q in [(m, k, q) for m in ("write", "task") for k, q in qs.items()]:
        for f in FS:
            for _ in range(sims):
                d44 = resample(ref, rng)
                fr = (
                    f
                    if mode == "write"
                    else d44["task"].map(dict(zip(tasks, rng.random(len(tasks)) < f))).to_numpy()
                )
                _, v = cc.compare(d44, at88(d44, fr, q, rng), ref, W)
                rows.append(
                    {
                        "mode": mode,
                        "late": label,
                        "q": q,
                        "f": f,
                        "new": v["verdict"],
                        "old": old_rule(v),
                        "g_halfwidth": np.subtract(*v["g"].ci()[::-1]) / 2,
                    }
                )
    return pd.DataFrame(rows)


def table(sim: pd.DataFrame) -> pd.DataFrame:
    """P(verdict) per (mode, late, f) for the new and the old rule (%), mean CI half-widths."""
    out = []
    for (mode, late, f), g in sim.groupby(["mode", "late", "f"], sort=False):
        r = {"mode": mode, "late": late, "q": round(100 * g["q"].iloc[0], 1), "f": f}
        for rule in ("new", "old"):
            r.update({f"{rule}:{x}": round(100 * (g[rule] == x).mean()) for x in VERDICTS})
        r["G_halfwidth"] = round(g["g_halfwidth"].mean(), 3)
        out.append(r)
    return pd.DataFrame(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--reference", type=Path, nargs="+", required=True)
    ap.add_argument("--sims", type=int, default=400)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    excl = ex.load()
    expected = cc.expected_tasks(excl)
    ref, _, _ = cc.complete(cc.load(a.reference, excl), excl, expected, "reference")
    W = stats.weights(
        {cc.DOMAIN: sorted(t for _, t in expected)}, excluded=excl.blocks(), expected=expected
    )
    t = table(simulate(ref, W, a.sims))
    if a.out:
        t.to_csv(a.out, index=False)
    print(t.to_markdown(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
