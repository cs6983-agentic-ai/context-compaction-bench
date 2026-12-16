"""Monte Carlo error of every Holm-deciding p (PREREG §14 A4 Change 3; fp4-35k.9).

Descriptive only: no verdict, no Holm family, no decision rule changes. The verdicts keep the
registered bootstrap (seed 20261207, 2,000 replicates); this module only reports how much each
p that a verdict reads would move with another bootstrap seed.

Holm-deciding p: every adjusted p a verdict rule reads (hypotheses.key_contrasts ∩ the tested
keys of numbers.contrast_specs): A2 and E1 (H1a), A7 (H1b), I (H2), B1 and B2 (H3a), B3–B5
(H3b), S and E2 (H4). E1 and E2 are the margin p, Holm-adjusted across E1/E2 (α = 0.025);
the others are Holm-adjusted in family A or RQ3 (α = 0.05).

For each one:
  p, p_raw    the registered values (the Evaluation the verdicts used; not recomputed).
  mc_se       analytic Monte Carlo SE of the adjusted p at the registered B (mc_se below): the
              binomial SE of the tail count behind p_raw, scaled by the Holm multiplier
              p / p_raw. Two-sided p = 2(1 + k)/(B + 1) with k ~ Bin(B, p_raw/2), so
              SE(p_raw) = sqrt(p_raw (2 − p_raw) / B); one-sided (E1, E2):
              sqrt(p_raw (1 − p_raw) / B). It is 0 where Holm caps p at 1. A plain
              sqrt(p (1 − p) / B) on the adjusted p would ignore both the factor 2 and the Holm
              multiplier and understate the error (B2 at seeds 1+2: 0.005 instead of 0.015).
  p_by_seed   the same adjusted p from hypotheses.evaluate with bootstrap seeds 1–10 (same B,
              same clusters, same excluded blocks and task set; only the seed differs).
  min, max    over seeds 1–10; sd over seeds 1–10 (sample SD, an empirical check on mc_se).
  n_below     how many of the 11 p (registered + seeds 1–10) are below the key's α;
              n_below_mc the same over seeds 1–10 only.

Writes  <out>/mc_error.json, <out>/tables/T17_mc_error.{csv,tex,md}, and numbers.tex macros per
        key K: KHolmSeedsBelow ("4 of 11"), KHolmRange ("0.015--0.080", seeds 1–10), KHolmMin,
        KHolmMax, KMCSE; and MCBootSeeds ("1--10"). Without an Evaluation (or with
        python -m analysis.study --no-mc-error) the macros are \\NA and no file is written.
Cost    one extra hypotheses.evaluate per seed (10 for the default seeds).
"""

from __future__ import annotations

import json
import math
import statistics
import warnings
from pathlib import Path

import pandas as pd

from analysis.study import hypotheses as hy
from analysis.study import numbers as nb
from analysis.study import stats

SEEDS = tuple(range(1, 11))
TABLE = "T17_mc_error"
JSON = "mc_error.json"
MARGIN_KEYS = ("E1", "E2")
SECTION = "Monte Carlo error of Holm-deciding p (PREREG A4 Change 3; fp4-35k.9; descriptive)"
SUFFIXES = ("HolmSeedsBelow", "HolmRange", "HolmMin", "HolmMax", "MCSE")


def deciding(rules: hy.Rules = hy.DEFAULT_RULES) -> list[tuple[str, str]]:
    """(hypothesis, contrast key) of every Holm-adjusted p a verdict rule reads, in T9 order."""
    tested = {k for k, t, _ in nb.contrast_specs(rules) if t}
    return [(h, k) for h, keys in hy.key_contrasts(rules).items() for k in keys if k in tested]


def _undefined(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


def mc_se(p: float | None, p_raw: float | None, n_boot: int, *, two_sided: bool) -> float | None:
    """Analytic Monte Carlo SE of a Holm-adjusted bootstrap p (module docstring)."""
    if _undefined(p) or _undefined(p_raw):
        return None
    if p >= 1.0:
        return 0.0
    se_raw = math.sqrt(p_raw * ((2.0 if two_sided else 1.0) - p_raw) / n_boot)
    return (p / p_raw) * se_raw


def reweight(W: stats.BootWeights, seed: int) -> stats.BootWeights:
    """W drawn again with another seed: same clusters, B, excluded blocks and task set."""
    by_domain: dict = {}
    for d, t in W.tasks:
        by_domain.setdefault(d, []).append(t)
    return stats.weights(
        by_domain, n_boot=W.n_boot, seed=seed, excluded=W.excluded, expected=W.expected
    )


def run(
    df,
    W: stats.BootWeights,
    ev: hy.Evaluation | None,
    seeds=SEEDS,
    rules: hy.Rules = hy.DEFAULT_RULES,
    cols: hy.Columns = hy.Columns(),
) -> dict | None:
    """The MC-error document (strict-JSON-ready), or None without a registered Evaluation."""
    if ev is None:
        return None
    seeds = tuple(int(s) for s in seeds)
    with warnings.catch_warnings():  # evaluate's small-B warning was already given once
        warnings.filterwarnings("ignore", message="n_boot=.* too small")
        others = {s: hy.evaluate(df, reweight(W, s), rules, cols) for s in seeds}
    rows = []
    for h, key in deciding(rules):
        e = ev.contrasts.get(key)
        margin = key in MARGIN_KEYS
        alpha = rules.margin_alpha if margin else rules.alpha
        p, p_raw = (None, None) if e is None else (e.p, e.p_raw)
        by_seed = {}
        for s in seeds:
            es = others[s].contrasts.get(key)
            by_seed[str(s)] = None if es is None or _undefined(es.p) else float(es.p)
        vals = [v for v in by_seed.values() if v is not None]
        every = vals + ([] if _undefined(p) else [float(p)])
        rows.append(
            {
                "hypothesis": h,
                "key": key,
                "alpha": alpha,
                "test": "margin one-sided (Holm over E1, E2)" if margin else "two-sided (Holm)",
                "p": None if _undefined(p) else float(p),
                "p_raw": None if _undefined(p_raw) else float(p_raw),
                "mc_se": mc_se(p, p_raw, W.n_boot, two_sided=not margin),
                "p_by_seed": by_seed,
                "min": min(vals) if vals else None,
                "max": max(vals) if vals else None,
                "sd": statistics.stdev(vals) if len(vals) > 1 else None,
                "n_below": sum(v < alpha for v in every),
                "n_seeds": len(every),
                "n_below_mc": sum(v < alpha for v in vals),
                "n_seeds_mc": len(vals),
            }
        )
    return {
        "rule": "PREREG §14 A4 Change 3 (fp4-35k.9): descriptive, no verdict",
        "n_boot": W.n_boot,
        "registered_seed": W.seed,
        "mc_seeds": list(seeds),
        "se_method": "binomial SE of the tail count behind p_raw (two-sided: "
        "sqrt(p_raw(2-p_raw)/B); one-sided: sqrt(p_raw(1-p_raw)/B)) times the "
        "Holm multiplier p/p_raw; 0 where p is capped at 1",
        "contrasts": rows,
    }


def _seed_span(seeds) -> str:
    seeds = list(seeds)
    if seeds == list(range(seeds[0], seeds[-1] + 1)) and len(seeds) > 1:
        return f"{seeds[0]}--{seeds[-1]}"
    return ", ".join(str(s) for s in seeds)


def table(doc: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(raw, display) T17 rows: one per Holm-deciding p."""
    raw = pd.DataFrame(
        [
            {
                k: r[k]
                for k in (
                    "hypothesis",
                    "key",
                    "test",
                    "alpha",
                    "p",
                    "p_raw",
                    "mc_se",
                    "min",
                    "max",
                    "sd",
                    "n_below",
                    "n_seeds",
                    "n_below_mc",
                    "n_seeds_mc",
                )
            }
            | {f"p_seed_{s}": r["p_by_seed"][s] for s in r["p_by_seed"]}
            for r in doc["contrasts"]
        ]
    )
    span = _seed_span(doc["mc_seeds"])
    shown = pd.DataFrame(
        {
            "Hypothesis": raw["hypothesis"],
            "Contrast": raw["key"],
            "alpha": [nb.plain(float(a)) for a in raw["alpha"]],
            f"p (seed {doc['registered_seed']})": [_p(v) for v in raw["p"]],
            "MC SE": [_se(v) for v in raw["mc_se"]],
            f"Range, seeds {span}": [f"{_p(a)}-{_p(b)}" for a, b in zip(raw["min"], raw["max"])],
            "Below alpha": [f"{n} of {m}" for n, m in zip(raw["n_below"], raw["n_seeds"])],
        }
    )
    return raw, shown


def _p(x) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    return "<0.001" if x < 0.001 else f"{x:.3f}"


def _se(x) -> str:
    return "0" if x == 0 else _p(x)


def write(doc: dict | None, out, tabs) -> list[Path]:
    """<out>/mc_error.json and tables/T17_mc_error; nothing when doc is None."""
    if doc is None:
        return []
    path = Path(out) / JSON
    path.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
    from analysis.study import figures as fg

    raw, shown = table(doc)
    span = _seed_span(doc["mc_seeds"])
    cap = (
        f"Monte Carlo error of every Holm-deciding p (PREREG A4; descriptive, no verdict). "
        f"p at the registered bootstrap seed {doc['registered_seed']} with "
        f"{doc['n_boot']} replicates (the verdicts use it); MC SE = binomial SE of the tail "
        f"count behind the raw p times the Holm multiplier; range over bootstrap seeds "
        f"{span}; below alpha counts the registered seed and seeds {span}."
    )
    return [path, *fg.write_table(raw, tabs, TABLE, caption=cap, display=shown)]


def macros(doc: dict | None, prefix: str = "") -> dict:
    """numbers.tex macros (module docstring); the same names whatever the data, \\NA if none."""
    out: dict = {}
    rows = {} if doc is None else {r["key"]: r for r in doc["contrasts"]}

    def add(name, value, what):
        nb._add(out, prefix + name, value, what, SECTION)

    add(
        "MCBootSeeds",
        nb.NA if doc is None else _seed_span(doc["mc_seeds"]),
        "bootstrap seeds of the Monte Carlo error check",
    )
    for h, key in deciding():
        r = rows.get(key)
        ok = r is not None and r["min"] is not None
        vals = {
            "HolmSeedsBelow": (
                f"{r['n_below']} of {r['n_seeds']}" if ok else nb.NA,
                f"{h} {key}: p below its alpha, of registered + MC seeds",
            ),
            "HolmRange": (
                f"{nb.pval(r['min'])}--{nb.pval(r['max'])}" if ok else nb.NA,
                f"{h} {key}: range of the adjusted p over the MC seeds",
            ),
            "HolmMin": (nb.pval(r["min"]) if ok else nb.NA, f"{h} {key}: min p, MC seeds"),
            "HolmMax": (nb.pval(r["max"]) if ok else nb.NA, f"{h} {key}: max p, MC seeds"),
            "MCSE": (
                nb.NA
                if r is None or r["mc_se"] is None
                else "0"
                if r["mc_se"] == 0
                else nb.pval(r["mc_se"]),
                f"{h} {key}: analytic MC SE of the registered adjusted p",
            ),
        }
        for suffix in SUFFIXES:
            value, what = vals[suffix]
            add(nb.macro_name(key, suffix), value, what)
    return out
