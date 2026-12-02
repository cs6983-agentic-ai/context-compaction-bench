"""numbers.tex: every number the paper quotes, as a LaTeX macro (spec §1, §6.11; fp4-i6k.5).

The paper is written outside this repo and never holds a hand-typed result: it does
\\input{numbers.tex} and writes \\AOnePoint, \\HOneAVerdict, \\QwenThreeEightBMedianBRetail, ...

Sources
  results  an hypotheses.Evaluation (verdicts, precondition, every contrast's Est and seeds);
           None → every result macro is \\NA, so the paper always compiles.
  design   committed artefacts, no run needed: budgets/<model>.json, results/replay/<model>.json,
           preflight/<model>.json, and the PREREG thresholds in hypotheses.DEFAULT_RULES.
  exclusions  ExclusionEntries, ExcludedTasks, ExcludedEpisodes, ExcludedGoldWrites from
           analysis/study/exclusions.json and <run>/eval/exclusions.json (exclusion_numbers).
  run      descriptives the paper quotes that no other module emits (run_numbers; fp4-35k.31):
           best single policy, Pi2 per policy, user restatements, termination of episodes with a
           missing write, T12 cut shares, accuracy loss by kept tokens r*B, seed-to-seed noise.

Macro names (macro_name): the parts are CamelCased; letters are kept with the first upper-cased,
each digit is spelled (1 → One), "." between digits becomes Point, anything else is dropped.
A1 → AOne, H1a → HOneA, e_rec → ERec, qwen3.5-9b → QwenThreePointFiveNineB, r 0.3 → RZeroPointThree.
Every name is checked against ^[A-Za-z]+$ and for duplicates.

Formats: percentages and percentage points with 1 decimal (no % sign), cost ratios with 2
decimals, p-values with 3 (\\ensuremath{<}0.001 below), CIs as [lo, hi], token counts as integers
with {,} thousands separators, minus as \\ensuremath{-}. Not run / missing: \\NA, defined with
\\providecommand so the paper may define it first.

Run:  python -m analysis.study.numbers --design-only --out numbers-design.tex
      (python -m analysis.study --run results/<run> also writes <out>/numbers.tex)
"""

from __future__ import annotations

import json
import math
import re
import statistics
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

NA = r"\NA"
MINUS = r"\ensuremath{-}"
INF = r"\ensuremath{\infty}"

_DIGITS = ("Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine")
_TOKEN = re.compile(r"[A-Za-z]+|\d|\.")
_VALID = re.compile(r"^[A-Za-z]+$")


class Macro(NamedTuple):
    value: str
    doc: str
    section: str = ""


# --- names ---------------------------------------------------------------------------------------


def macro_name(*parts) -> str:
    """CamelCase LaTeX macro name from parts (see module docstring)."""
    first = str(parts[0]) if parts else ""
    if not first[:1].isalpha():
        raise ValueError(f"macro name must start with a letter: {parts!r}")
    out = []
    for part in parts:
        toks = _TOKEN.findall(str(part))
        for i, t in enumerate(toks):
            if t.isdigit():
                out.append(_DIGITS[int(t)])
            elif t == ".":
                if 0 < i < len(toks) - 1 and toks[i - 1].isdigit() and toks[i + 1].isdigit():
                    out.append("Point")
            else:
                out.append(t[0].upper() + t[1:])
    name = "".join(out)
    if not _VALID.match(name):
        raise ValueError(f"invalid macro name {name!r} from {parts!r}")
    return name


# --- formatters ----------------------------------------------------------------------------------


def _missing(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


def _signed(x: float, body) -> str:
    if math.isinf(x):
        return (MINUS if x < 0 else "") + INF
    s = body(abs(x))
    zero = s.strip("0.{,}") == ""
    return (MINUS if x < 0 and not zero else "") + s


def pct(x) -> str:
    """A share or a difference of shares, in percent / pp, 1 decimal."""
    return NA if _missing(x) else _signed(float(x), lambda v: f"{v * 100:.1f}")


def ratio(x) -> str:
    """A cost ratio, 2 decimals."""
    return NA if _missing(x) else _signed(float(x), lambda v: f"{v:.2f}")


def pval(x) -> str:
    """A p-value, 3 decimals; below 0.001 as <0.001."""
    if _missing(x):
        return NA
    return r"\ensuremath{<}0.001" if x < 0.001 else f"{x:.3f}"


def count(x) -> str:
    """A token (or other) count with {,} thousands separators; 1 decimal if not integral."""
    if _missing(x):
        return NA

    def body(v):
        s = f"{v:,.0f}" if float(v).is_integer() else f"{v:,.1f}"
        return s.replace(",", "{,}")

    return _signed(float(x), body)


def plain(x) -> str:
    """A number as written (e.g. a threshold 0.25), or text."""
    if _missing(x):
        return NA
    if isinstance(x, float):
        return _signed(x, lambda v: f"{v:g}")
    return str(x)


def ci(lo, hi, fmt) -> str:
    if _missing(lo) or _missing(hi):
        return NA
    return f"[{fmt(lo)}, {fmt(hi)}]"


def tex_text(s) -> str:
    """Free text (verdict reasons) escaped for LaTeX."""
    from analysis.study.figures import tex_escape

    return tex_escape(s)


# --- collection ----------------------------------------------------------------------------------


def _add(out: dict, name: str, value: str, doc: str, section: str) -> None:
    if not _VALID.match(name):
        raise ValueError(f"invalid macro name {name!r}")
    if name in out:
        raise ValueError(f"duplicate macro name {name!r}")
    out[name] = Macro(value, doc, section)


def merge(*parts: dict) -> dict:
    """Concatenate macro dicts in order; a name may appear only once."""
    out: dict = {}
    for p in parts:
        for name, m in p.items():
            _add(out, name, m.value, m.doc, m.section)
    return out


# --- results (an Evaluation) ---------------------------------------------------------------------

HYPOTHESES = ("H1a", "H1b", "H2", "H3a", "H3b", "H4")
RATIOS = ("rho", "rho4", "kappa")


def contrast_specs(rules=None) -> list[tuple[str, bool, str]]:
    """(key, tested, description) of every Evaluation.contrasts key, in output order.

    tested: the key carries a family / margin p (P = Holm-adjusted or margin p, PRaw = unadjusted).
    """
    from analysis.study.hypotheses import DEFAULT_RULES

    R = rules or DEFAULT_RULES
    lo, hi = R.h1b_r_lo, R.h1b_r_hi
    specs = [
        (f"A{k}", True, f"A{k}: Acc(L3) - Acc(L2) at r = {r}, pp")
        for k, r in enumerate(R.rs, start=1)
    ]
    specs += [
        (f"A{k}", True, f"A{k}: best - worst accuracy over L1-L4 at r = {r}, pp")
        for k, r in enumerate(R.rs, start=4)
    ]
    specs += [
        ("A7", True, f"A7: gap G({lo}) - G({hi}), pp"),
        ("A8", True, "A8: Acc(L4) - Acc(best single), r-pooled, pp"),
        ("A9", True, "A9: H2 interaction I, leaf error by L0-run stratum, pp"),
        (
            "E1",
            True,
            f"E1: H1a margin test; point/CI of A{R.rs.index(R.h1a_r) + 1}, "
            "P = one-sided margin p (Holm over E1, E2), pp",
        ),
        (
            "E2",
            True,
            "E2: H4 margin test; point/CI of S, P = one-sided margin p (Holm over E1, E2), pp",
        ),
        ("B1", True, "B1: share missing L1 - L2, r-pooled, pp"),
        ("B2", True, "B2: share missing L3 - L2, r-pooled, pp"),
    ]
    specs += [
        (f"B{3 + i}", True, f"B{3 + i}: confusion rate L3 - {rv}, r-pooled, pp")
        for i, rv in enumerate(R.h3b_rivals)
    ]
    specs += [
        ("S", True, "S: shortfall Acc(best single) - Acc(L4) (= -A8), P = A8's, pp"),
        ("I", True, "I: H2 interaction (= A9), pp"),
        ("e_rec", False, "e_rec: Err_rec(L2) - Err_rec(L3), r-pooled, pp"),
        ("e_dia", False, "e_dia: Err_dia(L3) - Err_dia(L2), r-pooled, pp"),
        ("rho", False, f"rho: TPS(L2) / TPS(L3) at r = {R.h1a_r}, ratio"),
        ("rho4", False, "rho4: TPS(L4) / TPS(best single), r-pooled, ratio"),
        ("kappa", False, "kappa: TPS(L4) / TPS(L2), r-pooled, ratio"),
        ("pi1", False, f"pi1: Acc(L0) - Acc(L1 at r = {R.pi1_r}), pp"),
        ("pi2", False, "pi2: share of gold-write decisions under pressure, L1-L4, r-pooled, %"),
    ]
    return specs


def evaluation_numbers(ev=None, rules=None, boot: tuple[int, int] | None = None) -> dict:
    """Result macros from an hypotheses.Evaluation; ev None → every value is \\NA.

    boot: (n_boot, seed) of the bootstrap weights the Evaluation used.
    """
    specs = contrast_specs(rules)
    sec = "Results (hypotheses.Evaluation)"
    out: dict = {}
    if ev is not None:
        unknown = sorted(set(ev.contrasts) - {k for k, *_ in specs})
        unknown += sorted(set(ev.results) - set(HYPOTHESES))
        if unknown:
            raise ValueError(f"numbers.py has no format for {unknown}; add them to the specs")

    n_boot, seed = boot if boot else (None, None)
    _add(out, "BootReplicates", count(n_boot), "bootstrap replicates", sec)
    _add(out, "BootSeed", plain(seed), "bootstrap seed", sec)

    pre = None if ev is None else ev.precondition
    _add(
        out,
        "PreconditionMet",
        NA if pre is None else ("met" if pre.met else "not met"),
        "assay-sensitivity precondition (PREREG 6): met / not met",
        sec,
    )
    _add(
        out,
        "PreconditionReason",
        NA if pre is None else tex_text(pre.reason),
        "precondition reason",
        sec,
    )
    for h in HYPOTHESES:
        res = None if ev is None else ev.results.get(h)
        _add(
            out,
            macro_name(h, "Verdict"),
            NA if res is None else res.verdict.value,
            f"{h} verdict",
            sec,
        )
        _add(
            out,
            macro_name(h, "Reason"),
            NA if res is None else tex_text(res.reason),
            f"{h} verdict reason",
            sec,
        )

    for key, tested, doc in specs:
        e = None if ev is None else ev.contrasts.get(key)
        fmt = ratio if key in RATIOS else pct
        _add(out, macro_name(key, "Point"), NA if e is None else fmt(e.point), doc, sec)
        _add(
            out,
            macro_name(key, "CI"),
            NA if e is None else ci(e.lo, e.hi, fmt),
            f"{key}: 95% CI [lo, hi]",
            sec,
        )
        _add(out, macro_name(key, "Lo"), NA if e is None else fmt(e.lo), f"{key}: CI low", sec)
        _add(out, macro_name(key, "Hi"), NA if e is None else fmt(e.hi), f"{key}: CI high", sec)
        if tested:
            _add(
                out,
                macro_name(key, "P"),
                NA if e is None else pval(e.p),
                f"{key}: adjusted p (Holm in its family; margin p for E1, E2)",
                sec,
            )
            _add(
                out,
                macro_name(key, "PRaw"),
                NA if e is None else pval(e.p_raw),
                f"{key}: unadjusted p",
                sec,
            )
        seeds = None if (ev is None or e is None) else ev.seeds.get(key)
        _add(
            out,
            macro_name(key, "Seeds"),
            NA if not seeds else ", ".join(str(s) for s in seeds),
            f"{key}: seeds used",
            sec,
        )
        _add(
            out,
            macro_name(key, "NSeeds"),
            NA if not seeds else str(len(seeds)),
            f"{key}: number of seeds used",
            sec,
        )
    return out


# --- design (committed artefacts) ---------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]
DESIGN = "Design: study (model-independent)"


def _load(path: Path) -> dict:
    return json.loads(path.read_text())


def _same(values: dict, what: str):
    """The one value all models share, else ValueError."""
    distinct = {json.dumps(v, sort_keys=True) for v in values.values()}
    if len(distinct) != 1:
        raise ValueError(f"{what} differ across models: {values}")
    return next(iter(values.values()))


def _rules_numbers(rules) -> dict:
    out: dict = {}
    R = rules
    for name, value, doc in [
        ("RGrid", ", ".join(plain(float(r)) for r in R.rs), "kept fractions r (PREREG 1)"),
        ("Alpha", plain(R.alpha), "family-wise alpha, Holm per family (PREREG 4.2)"),
        ("MarginPP", pct(R.margin), "equivalence margin, pp (PREREG 5.2)"),
        ("MarginAlpha", plain(R.margin_alpha), "one-sided alpha of the margin tests E1, E2"),
        ("HOneACostMax", ratio(R.h1a_cost_max), "H1a cost arm: TPS(L2)/TPS(L3) at most"),
        ("HFourCostMax", ratio(R.h4_cost_max), "H4 cost arm: TPS(L4)/TPS(best) at most"),
        ("HFourShortfallMax", pct(R.h4_shortfall_max), "H4 disconfirmed if S exceeds, pp"),
        ("HTwoSimpleMin", pct(R.h2_simple_min), "H2 supported: both simple effects at least, pp"),
        ("HTwoPartialMin", pct(R.h2_partial_min), "H2 partial: interaction at least, pp"),
        ("PiOneMin", pct(R.pi1_min), "precondition pi1: Acc(L0) - Acc(L1) at least, pp"),
        ("PiTwoMin", pct(R.pi2_min), "precondition pi2: under-pressure share at least, %"),
    ]:
        _add(out, name, value, doc, DESIGN)
    return out


def design_numbers(root=ROOT, rules=None) -> dict:
    """Design macros from budgets/, results/replay/ and preflight/ (one JSON per model slug).

    Every model with a budgets file needs its replay and preflight report.
    """
    from analysis.study.hypotheses import DEFAULT_RULES

    root = Path(root)
    slugs = sorted(p.stem for p in (root / "budgets").glob("*.json"))
    if not slugs:
        raise FileNotFoundError(f"no budgets/*.json under {root}")
    bud = {s: _load(root / "budgets" / f"{s}.json") for s in slugs}
    rep = {s: _load(root / "results" / "replay" / f"{s}.json") for s in slugs}
    pre = {s: _load(root / "preflight" / f"{s}.json") for s in slugs}

    out: dict = {}
    counts = _same({s: p["counts"] for s, p in pre.items()}, "preflight task / gold-write counts")
    domains = sorted(counts)
    for dom in domains:
        _add(
            out, macro_name("NTasks", dom), str(counts[dom]["tasks"]), f"{dom} study tasks", DESIGN
        )
        _add(
            out,
            macro_name("NGoldWrites", dom),
            str(counts[dom]["writes"]),
            f"{dom} effective gold writes",
            DESIGN,
        )
    _add(out, "NTasksTotal", str(sum(c["tasks"] for c in counts.values())), "study tasks", DESIGN)
    _add(
        out,
        "NGoldWritesTotal",
        str(sum(c["writes"] for c in counts.values())),
        "effective gold writes",
        DESIGN,
    )
    window = _same({s: p["overflow"]["window"] for s, p in pre.items()}, "context windows")
    _add(
        out, "ContextWindow", count(window), "context window, tokens (vLLM --max-model-len)", DESIGN
    )
    _add(
        out,
        "BudgetFactor",
        plain(_same({s: b["header"]["factor"] for s, b in bud.items()}, "budget factors")),
        "B = P + factor * D_ref",
        DESIGN,
    )
    _add(
        out,
        "FiringThreshold",
        pct(_same({s: r["firing_threshold"] for s, r in rep.items()}, "firing thresholds")),
        "replay firing-rate gate, %",
        DESIGN,
    )
    out = merge(out, _rules_numbers(rules or DEFAULT_RULES))

    for s in slugs:
        out = merge(out, _model_numbers(s, bud[s], rep[s], pre[s]))
    return out


def summary_cap(B: int, r: float) -> int:
    """C = min(512, floor(0.25 r B)): harness.summarizer.summary_cap, restated here so the analysis
    does not import the harness (tests check that the two agree)."""
    return min(512, int(0.25 * r * B + 1e-9))


def _model_numbers(slug: str, bud: dict, rep: dict, pre: dict) -> dict:
    sec = f"Design: {slug} (budgets/, results/replay/, preflight/)"
    out: dict = {}

    def add(parts, value, doc):
        _add(out, macro_name(slug, *parts), value, f"{slug}: {doc}", sec)

    h = bud["header"]
    add(["MaxSteps"], str(h["max_steps"]), "agent step cap (max_steps)")
    add(["StepsMedian"], count(h["steps"]["median"]), "median steps, reference replay")
    add(["StepsPNinetyNine"], count(h["steps"]["p99"]), "99th percentile steps, reference replay")
    every = []
    for dom in sorted(bud["tasks"]):
        tasks = bud["tasks"][dom].values()
        for key, field, doc in (
            ("MedianB", "B", "median budget B"),
            ("MedianP", "P", "median preload tokens P"),
            ("MedianDRef", "D_ref", "median reference dialogue tokens D_ref"),
        ):
            add(
                [key, dom],
                count(statistics.median(t[field] for t in tasks)),
                f"{doc}, {dom}, tokens",
            )
        every += [t["B"] for t in tasks]
    add(["MedianB", "all"], count(statistics.median(every)), "median budget B, all tasks, tokens")

    variant = h["dialogue_variant"]
    rates = []
    for r in sorted(rep["results"][variant], key=float):
        by_dom = rep["results"][variant][r]
        for dom in sorted(by_dom):
            row = by_dom[dom]
            rates.append(row["firing_rate"])
            where = f"{dom}, r = {r}, replay {variant}"
            add(["FiringRate", dom, "r", r], pct(row["firing_rate"]), f"firing rate, {where}, %")
            add(
                ["RequestAnyBeforeFire", dom, "r", r],
                pct(row["request_any_before_first_fire"]),
                f"request stated before first firing, {where}, %",
            )
            add(
                ["RequestGoldBeforeFire", dom, "r", r],
                pct(row["request_gold_before_first_fire"]),
                f"gold-write request stated before first firing, {where}, %",
            )
    add(["FiringRateMin"], pct(min(rates)), "lowest firing rate over r and domain, %")

    for dom in sorted(bud["tasks"]):
        tasks = bud["tasks"][dom].values()
        for r in h["rs"]:
            add(
                ["SummaryCap", dom, "r", r],
                count(statistics.median(summary_cap(t["B"], r) for t in tasks)),
                f"median L3/L4 summary cap C = min(512, floor(0.25 r B)), {dom}, r = {r}, tokens",
            )

    ov = pre["overflow"]
    add(
        ["OverflowMaxTotal"],
        count(ov["max_total"]),
        "worst case P + pinned prompt + 2 D_ref, tokens",
    )
    add(["OverflowHeadroom"], count(ov["headroom"]), "window - worst case, tokens")
    add(["OverflowHeadroomPct"], pct(ov["headroom"] / ov["window"]), "headroom, % of window")
    add(["MaxPreload"], count(ov["max_P"]["P"]), "largest preload P, tokens")
    add(
        ["MaxPreloadTask"],
        f"{ov['max_P']['domain']} {ov['max_P']['task_id']}",
        "task with the largest preload",
    )
    for dom in sorted(pre["pinned_prompt_tokens"]):
        add(
            ["PinnedPrompt", dom],
            count(pre["pinned_prompt_tokens"][dom]),
            f"pinned system prompt, {dom}, tokens",
        )
    return out


# --- run descriptives the paper quotes (fp4-35k.31) ---------------------------------------------

RUN_SEC = "Run descriptives the paper quotes (fp4-35k.31; exploratory, no verdicts)"
RUN_DOMAINS = ("airline", "retail")
# kept tokens r*B (the budget's per-task target): (lower, upper] bounds, name part
KEPT_BINS = (
    (0, 1000, "LeOneK"),
    (1000, 2000, "OneTwoK"),
    (2000, 3000, "TwoThreeK"),
    (3000, 5000, "ThreeFiveK"),
    (5000, math.inf, "GtFiveK"),
)
TERMINATIONS = (("max_steps", "MaxSteps"), ("user_stop", "UserStop"))


def dec2(x) -> str:
    """A per-episode mean count or a correlation, 2 decimals."""
    return NA if _missing(x) else _signed(float(x), lambda v: f"{v:.2f}")


def _has(df, *cols) -> bool:
    return df is not None and all(c in df.columns for c in cols)


def _budget_targets(root, model) -> dict | None:
    """{(domain, task): {r: r*B target}} from budgets/<slug>.json of the run's agent model."""
    if not model:
        return None
    p = Path(root) / "budgets" / f"{str(model).lower()}.json"
    if not p.exists():
        return None
    tasks = _load(p)["tasks"]
    return {
        (d, str(t)): {float(r): v for r, v in row["targets"].items()}
        for d, by_task in tasks.items()
        for t, row in by_task.items()
    }


def run_numbers(df=None, W=None, rules=None, targets: dict | None = None) -> dict:
    """Descriptive macros the paper quotes that no other module emits (fixed names; \\NA when df
    is None or lacks the columns). df: the analysed episode table (seeds complete, exclusions
    applied); W its bootstrap weights; targets: _budget_targets(...) for the kept-token bins.
    No verdict reads them.

      BestSinglePolicy        r-pooled most accurate of hypotheses' single policies (point; the
                              policy A8 / S / rho4 compare with)
      PiTwo<Lk>Point / CI     Pi2 (under-pressure share of gold-write decisions) per policy,
                              r-pooled, ratio of sums, paired bootstrap
      Restatements*           user restatements (n_reasks) per episode: L0 mean, share of L0
                              episodes with >= 1, L1-L4 mean, and L1-L4 minus L0 with 95% CI
      MissingEnd<T><Dom>      of the L1-L4 episodes with >= 1 missing gold write in a domain,
                              the share that ended by termination T (max_steps, user_stop), %
      SummaryCut<Dom><Lk>R<r> L3/L4 summaries stopped at the cap C, "cut of calls" (T12);
                              SummaryCutShare<Dom><Lk> r-pooled, %
      LossKept<bin>           accuracy loss vs L0 (same task and seed) of L1-L4 episodes whose
                              kept tokens r*B fall in the bin, pp; ...AirlineShare, ...Episodes
      LZeroSeedCorr           Pearson correlation of L0 per-task accuracy between seeds (mean of
                              the pairwise correlations with more than two seeds)
      SeedResidualShare       share of the variance (sum of squares) of episode accuracy that lies
                              within (domain, task, condition) cells, i.e. between seeds, %
    """
    from analysis.study import descriptives as ds
    from analysis.study import figures as fg
    from analysis.study import stats
    from analysis.study.hypotheses import DEFAULT_RULES

    R = rules or DEFAULT_RULES
    C = stats.Cond
    rs = tuple(R.rs)
    comp = tuple(R.compacting_policies)
    out: dict = {}

    def add(name, value, doc):
        _add(out, name, value, doc, RUN_SEC)

    ok = df is not None and W is not None and len(df) > 0
    d = None
    if ok:
        try:
            d = fg.figure_frame(df, W.excluded, W.expected)
        except stats.PairingError:
            d = None

    def boot(fn):
        """fn() -> stats.Boot, or None when the frame cannot pair the conditions."""
        if d is None:
            return None
        try:
            return fn()
        except (stats.PairingError, KeyError):
            return None

    # best single policy
    best = None
    if _has(d, "accuracy"):
        b = boot(lambda: stats.boot_means(d, "accuracy", [C(p, rs) for p in R.single_policies], W))
        if b is not None:
            best = R.single_policies[int(np.argmax([x.point for x in b]))]
    add(
        "BestSinglePolicy",
        NA if best is None else best,
        "most accurate single policy, r-pooled (point; hypotheses.Rules.single_policies)",
    )

    # Pi2 per policy
    for p in comp:
        b = (
            boot(lambda: stats.boot_ratio(d, "n_pressure", "n_gold_writes", C(p, rs), W))
            if _has(d, "n_pressure", "n_gold_writes")
            else None
        )
        add(
            macro_name("PiTwo", p, "Point"),
            NA if b is None else pct(b.point),
            f"Pi2 under {p}, r-pooled, %",
        )
        add(
            macro_name("PiTwo", p, "CI"),
            NA if b is None else ci(*b.ci(), pct),
            f"Pi2 under {p}, r-pooled, 95% CI",
        )

    # user restatements (n_reasks)
    l0 = comp_b = diff = share = None
    if _has(d, "n_reasks"):
        dd = d.assign(reasked=(d["n_reasks"] >= 1).astype(int))
        conds = [C(p, rs) for p in comp]
        l0 = boot(lambda: stats.boot_mean(dd, "n_reasks", C("L0"), W))
        share = boot(lambda: stats.boot_mean(dd, "reasked", C("L0"), W))
        comp_b = boot(lambda: ds.pooled(dd, "n_reasks", None, conds, W))
        diff = None if l0 is None or comp_b is None else comp_b - l0
    add(
        "RestatementsLZero",
        NA if l0 is None else dec2(l0.point),
        "user restatements (n_reasks) per episode, L0",
    )
    add(
        "RestatementsLZeroShare",
        NA if share is None else pct(share.point),
        "L0 episodes with >= 1 user restatement, %",
    )
    add(
        "RestatementsCompacted",
        NA if comp_b is None else dec2(comp_b.point),
        "user restatements per episode over L1-L4 and r",
    )
    add(
        "RestatementsDiff",
        NA if diff is None else dec2(diff.point),
        "user restatements per episode, L1-L4 (r-pooled) minus L0",
    )
    add(
        "RestatementsDiffCI",
        NA if diff is None else ci(*diff.ci(), dec2),
        "user restatements L1-L4 minus L0, paired bootstrap 95% CI",
    )

    # termination of compacted episodes with a missing write
    for dom in RUN_DOMAINS:
        sub = None
        if _has(df, "termination", "n_missing", "domain", "policy"):
            sub = df[(df["domain"] == dom) & df["policy"].isin(comp) & (df["n_missing"] > 0)]
        for term, part in TERMINATIONS:
            v = None if sub is None or sub.empty else float((sub["termination"] == term).mean())
            add(
                macro_name("MissingEnd", part, dom),
                pct(v),
                f"L1-L4 episodes with a missing write, {dom}: share ending by {term}, %",
            )
        add(
            macro_name("MissingEndEpisodes", dom),
            NA if sub is None else count(len(sub)),
            f"L1-L4 episodes with a missing write, {dom}",
        )

    # T12 length cuts
    t = fg.length_cut_table(df) if _has(df, "agent_length_cuts", "n_model_calls") else None
    for dom in RUN_DOMAINS:
        for p in ("L3", "L4"):
            rows = None if t is None else t[(t["domain"] == dom) & (t["policy"] == p)]
            for r in rs:
                row = None if rows is None else rows[np.isclose(rows["r"].astype(float), r)]
                val = NA
                if row is not None and len(row) == 1 and row["summaries"].iloc[0] > 0:
                    val = f"{int(row['summary_cuts'].iloc[0])} of {int(row['summaries'].iloc[0])}"
                add(
                    macro_name("SummaryCut", dom, p, "r", r),
                    val,
                    f"{p} summaries stopped at the cap C, {dom}, r = {r}: cut of calls (T12)",
                )
            tot = None if rows is None or rows.empty else rows["summaries"].sum()
            add(
                macro_name("SummaryCutShare", dom, p),
                NA if not tot else pct(rows["summary_cuts"].sum() / tot),
                f"{p} summaries stopped at the cap C, {dom}, r-pooled, % (T12)",
            )

    # accuracy loss by absolute kept tokens
    paired = None
    if targets and _has(df, "accuracy", "domain", "task", "seed", "policy", "r"):
        key = ["domain", "task", "seed"]
        base = df[df["policy"] == "L0"].assign(task=lambda x: x["task"].astype(str))
        base = base.set_index(key)["accuracy"]
        c = df[df["policy"].isin(comp)].assign(task=lambda x: x["task"].astype(str))
        kept = [
            targets.get((dm, tk), {}).get(float(r))
            for dm, tk, r in zip(c["domain"], c["task"], c["r"])
        ]
        l0acc = base.reindex(pd.MultiIndex.from_frame(c[key])).to_numpy()
        paired = c.assign(kept=kept, loss=l0acc - c["accuracy"].to_numpy())
        paired = paired.dropna(subset=["kept", "loss"])
    for lo, hi, part in KEPT_BINS:
        sub = None if paired is None else paired[(paired["kept"] > lo) & (paired["kept"] <= hi)]
        empty = sub is None or sub.empty
        where = f"r*B in ({lo:g}, {hi:g}] tokens"
        add(
            macro_name("LossKept", part),
            NA if empty else pct(sub["loss"].mean()),
            f"Acc(L0) - Acc(L1-L4), same task and seed, {where}, pp",
        )
        add(
            macro_name("LossKept", part, "AirlineShare"),
            NA if empty else pct((sub["domain"] == "airline").mean()),
            f"airline share of the L1-L4 episodes with {where}, %",
        )
        add(
            macro_name("LossKept", part, "Episodes"),
            NA if sub is None else count(len(sub)),
            f"L1-L4 episodes with {where}",
        )

    # seed-to-seed noise
    corr = None
    if _has(df, "accuracy", "domain", "task", "seed", "policy"):
        piv = (
            df[df["policy"] == "L0"]
            .pivot_table(index=["domain", "task"], columns="seed", values="accuracy")
            .dropna()
        )
        if piv.shape[1] >= 2 and len(piv) > 2:
            cm = piv.corr().to_numpy()
            corr = float(cm[np.triu_indices_from(cm, k=1)].mean())
    add(
        "LZeroSeedCorr",
        dec2(corr),
        "Pearson correlation of L0 per-task accuracy between seeds (mean pairwise)",
    )
    resid = None
    if _has(df, "accuracy", "domain", "task", "seed", "policy", "r") and df["seed"].nunique() > 1:
        cell = (
            df.assign(rr=df["r"].fillna(-1.0))
            .groupby(["domain", "task", "policy", "rr"])["accuracy"]
            .transform("mean")
        )
        ss = float(((df["accuracy"] - df["accuracy"].mean()) ** 2).sum())
        resid = float(((df["accuracy"] - cell) ** 2).sum()) / ss if ss > 0 else None
    add(
        "SeedResidualShare",
        pct(resid),
        "share of episode-accuracy sum of squares within (domain, task, condition), i.e. "
        "between seeds, %",
    )
    return out


# --- rendering -----------------------------------------------------------------------------------

HEADER = r"""% numbers.tex -- generated by analysis/study/numbers.py. Do not edit: regenerate.
%
% Every number the paper quotes, as a macro. Use: \input{numbers.tex}, then e.g. \AOnePoint.
% Names: the parts CamelCased; letters kept (first upper-cased), each digit spelled
% (1 -> One), "." between digits -> Point, everything else dropped.
%   A1 -> AOne, H1a -> HOneA, e_rec -> ERec, rho4 -> RhoFour, pi1 -> PiOne,
%   qwen3-8b -> QwenThreeEightB, qwen3.5-9b -> QwenThreePointFiveNineB, r 0.3 -> RZeroPointThree.
% Per contrast K: KPoint, KCI ([lo, hi]), KLo, KHi, KSeeds, KNSeeds; tested contrasts also
%   KP (Holm-adjusted in its family; one-sided margin p for E1, E2) and KPRaw (unadjusted).
% Per hypothesis H: HVerdict, HReason. Precondition: PreconditionMet, PreconditionReason.
% Units: shares and differences in percent / percentage points, 1 decimal, no % sign;
%   cost ratios 2 decimals; p 3 decimals; token counts with {,} thousands separators.
% \NA marks a number that is not available (contrast not run, or no run yet).
% Sources: results from hypotheses.Evaluation (python -m analysis.study --run results/<run>);
%   design from budgets/<model>.json, results/replay/<model>.json, preflight/<model>.json and
%   hypotheses.DEFAULT_RULES (PREREG thresholds). Design macros of a model start with its slug.
"""


def render(numbers: dict) -> str:
    lines = [HEADER, r"\providecommand{\NA}{n/a}", ""]
    section = None
    for name, m in numbers.items():
        if not _VALID.match(name):
            raise ValueError(f"invalid macro name {name!r}")
        if m.section != section:
            if section is not None:
                lines.append("")
            lines.append(f"% --- {m.section} ---")
            section = m.section
        lines.append(f"\\newcommand{{\\{name}}}{{{m.value}}}  % {m.doc}")
    return "\n".join(lines) + "\n"


def write(numbers: dict, path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(render(numbers))
    return p


# --- entry points --------------------------------------------------------------------------------


def from_table(df, W, rules=None):
    """hypotheses.evaluate(df, W) if df has every hypotheses.Columns column, else None (printed)."""
    import dataclasses

    from analysis.study import hypotheses as hy

    cols = hy.Columns()
    missing = [c for c in dataclasses.astuple(cols) if c not in df.columns]
    if missing:
        print(f"numbers.tex: results left as \\NA, episode table lacks {', '.join(missing)}")
        return None
    return hy.evaluate(df, W, rules or hy.DEFAULT_RULES, cols)


_UNSET = object()


def exclusion_numbers(
    entries: int,
    tasks: int,
    episodes: int,
    gold_writes: int,
    blocks: int = 0,
    a2_blocks: int = 0,
    a2_episodes: int = 0,
    variant: str = "primary",
) -> dict:
    """Exclusion macros (PREREG §11, U14/U17, amendment A2): entries applied from
    exclusions.json, whole tasks excluded, (task, seed) blocks excluded, episodes excluded (all
    conditions), gold writes removed from evaluated episodes, the A2 blocks and episodes, and
    which analysis this is (variant: "primary" = A2 applied, or the sensitivity analysis)."""
    sec = "Exclusions (PREREG 11; analysis/study/exclusions.json)"
    out: dict = {}
    for name, v, doc in [
        ("ExclusionEntries", entries, "entries applied from exclusions.json"),
        ("ExcludedTasks", tasks, "tasks excluded from every condition and seed"),
        ("ExcludedBlocks", blocks, "(task, seed) blocks excluded from every condition (U14, A2)"),
        ("ExcludedEpisodes", episodes, "episodes excluded, all conditions"),
        ("ExcludedGoldWrites", gold_writes, "gold writes removed from evaluated episodes (U17)"),
        (
            "ExcludedBlocksAtwo",
            a2_blocks,
            "zero-call blocks excluded by rule A2 (0 when A2 blocks are kept)",
        ),
        ("ExcludedEpisodesAtwo", a2_episodes, "episodes in those A2 blocks, all conditions"),
    ]:
        _add(out, name, count(v), doc, sec)
    _add(out, "AnalysisVariant", variant, "primary (A2 applied) or sensitivity (A2 kept)", sec)
    return out


def write_run_numbers(
    df,
    W,
    path,
    root=ROOT,
    ev=_UNSET,
    exclusions: dict | None = None,
    prefix: str = "",
    extra: dict | None = None,
    secondary: dict | None = None,
    model: str | None = None,
) -> Path:
    """numbers.tex for a run: design macros + results of hypotheses.evaluate (or \\NA).
    ev: an Evaluation already computed from (df, W), or None (results \\NA).
    exclusions: exclusion_numbers(...) keyword values (macros \\NA if None).
    prefix: prepended to every macro name (letters only), so that a sensitivity analysis'
    numbers.tex can be \\input next to the primary one (e.g. KeepAtwo → \\KeepAtwoAOnePoint).
    extra: further macros (e.g. compare.macros), appended without the prefix.
    secondary: the PREREG §8 macros (secondary.macros), prefixed like the results; None →
    secondary.macros(None), every value \\NA.
    model: the agent model (its budgets/<model>.json gives the kept-token bins of run_numbers);
    None → the "model" of the scope.json beside path (python -m analysis.study writes it first),
    else those macros are \\NA."""
    if prefix and not _VALID.match(prefix):
        raise ValueError(f"invalid macro prefix {prefix!r}")
    ev = from_table(df, W) if ev is _UNSET else ev
    ex = (
        exclusion_numbers(**exclusions)
        if exclusions is not None
        else {k: Macro(NA, m.doc, m.section) for k, m in exclusion_numbers(0, 0, 0, 0).items()}
    )
    if secondary is None:
        from analysis.study import secondary as sec

        secondary = sec.macros(None)
    if model is None:
        scope = Path(path).parent / "scope.json"
        model = json.loads(scope.read_text()).get("model") if scope.exists() else None
    out = merge(
        design_numbers(root),
        evaluation_numbers(ev, boot=(W.n_boot, W.seed)),
        ex,
        run_numbers(df, W, targets=_budget_targets(root, model)),
        secondary,
    )
    return write(merge({prefix + k: m for k, m in out.items()}, extra or {}), path)


def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(
        prog="python -m analysis.study.numbers",
        description="Write numbers.tex (LaTeX macros for the paper).",
    )
    ap.add_argument(
        "--design-only",
        action="store_true",
        help="design numbers from the committed artefacts; results as \\NA",
    )
    ap.add_argument("--out", type=Path, default=Path("numbers-design.tex"))
    ap.add_argument("--root", type=Path, default=ROOT, help="repo root (budgets/, preflight/, ...)")
    a = ap.parse_args(argv)
    if not a.design_only:
        ap.error(
            "only --design-only is supported here; "
            "python -m analysis.study --run results/<run> writes the full numbers.tex"
        )
    numbers = merge(design_numbers(a.root), evaluation_numbers(None))
    p = write(numbers, a.out)
    print(f"{p}: {len(numbers)} macros")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
