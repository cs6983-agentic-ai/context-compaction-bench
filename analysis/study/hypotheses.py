"""Hypothesis verdicts and the assay-sensitivity precondition (spec §6.11; PREREG §6–§7).

The defaults in DEFAULT_RULES are the values of the approved analysis/study/PREREG.md (U1–U17
as recommended, U7 the FP2-literal rule; approved 2026-11-20, frozen before the pilot). A change
needs a dated PREREG §14 amendment and a DEVIATIONS entry.

One pure function per hypothesis (h1a, h1b, h2, h3a, h3b, h4) and one for the precondition. They
take Est values (point, 95% CI, and the p-value the rule reads), never data, and return a Result:
a Verdict, a reason string, and the truth value of every arm. evaluate() computes those Est values
from the per-episode table with stats.py, applies Holm per family and calls the functions.

Readings chosen where PREREG.md is ambiguous (the most conservative one each time):
 1. "Holm-adjusted p < 0.05" is strict (PREREG §4.2), although statsmodels rejects at ≤.
 2. A NaN anywhere in an arm (e.g. a cost ratio with inf/inf replicates, PREREG §3 TPS) makes
    that arm false: NaN never supports and never disconfirms.
 3. A contrast that is not run (its cells are missing; PREREG §9.4), or whose p is undefined (NaN
    replicates), counts as p = 1 in its Holm family, so the family size never shrinks. A hypothesis missing ANY of its inputs is
    inconclusive ("not run"), even if the inputs it has would already disconfirm it.
 4. A precondition input that is not run means the precondition is not met.
 5. Precedence (§7.0): untestable → precondition failed → not run → disconfirmed → supported →
    partial → inconclusive. So H1a/H4 are inconclusive when the precondition fails even if their
    disconfirmation arm holds (as §7.0 states).
 6. Each contrast uses the seeds in which ALL conditions of that contrast are complete (U15);
    for H4 and H1b that means every condition the rule reads (accuracy and TPS, all r).
 7. Π2 pools L1–L4 and all r into one ratio of sums (Σ under pressure ÷ Σ effective gold writes);
    so if any L1–L4 cell is dropped (PREREG §9.4 cuts), Π2 is not run and H1a/H4 are inconclusive.
 8. H4's disconfirmation (b) (κ, hybrid vs masking) and its supported arms can both hold when the
    best single policy is not L2; U1 then makes H4 disconfirmed. Likewise H3a with one difference
    significantly above 0 and the other below is disconfirmed, not partial.
 9. Family contrasts (A, RQ3) need Holm-significance for "below 0" as well as "above 0" (§4.2),
    including the disconfirmation arms; H2's simple effects and the cost ratios are CI-only.
10. E1/E2 carry the margin p; their point and CI are A2's and S's (the margin arm reads the 95%
    two-sided CI upper bound, §5.2).

Bootstrap size: the smallest two-sided p is 2/(B+1), so Holm over the 9 family-A contrasts can
only reject if 18/(B+1) < α, i.e. B ≥ 360 at α = 0.05; evaluate() warns below that.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum

from analysis.study import stats

# --- rules ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Rules:
    """Every threshold, α, comparison set and tie-break the verdicts use (approved PREREG.md)."""

    # §1, §4.2: family-wise α for Holm families A and RQ3; "adjusted p < alpha" is strict.
    alpha: float = 0.05
    # §1, §4.2: CIs are 95% percentile intervals.
    ci_alpha: float = 0.05
    # §1, §5.2 (FP2 §2.1): equivalence margin, 10 pp.
    margin: float = 0.10
    # §5.2 [U9]: one-sided α of the margin tests E1 (H1a) and E2 (H4).
    margin_alpha: float = 0.025
    # §5.2 [U9]: Holm across E1 and E2 (False: unadjusted one-sided p).
    margin_holm: bool = True
    # §7.0 [U1]: when disconfirmed and supported conditions both hold, disconfirmed wins.
    disconfirmed_wins: bool = True
    # §4.1, §1: the r grid; r-pooled contrasts pool all of these (§4.4).
    rs: tuple[float, ...] = (0.3, 0.5, 0.7)
    # §7.1: H1a is decided at r = 0.5.
    h1a_r: float = 0.5
    # §7.1 [U2]: cost arm, point ρ = TPS(L2)/TPS(L3) ≤ 0.75 ("≥25% fewer").
    h1a_cost_max: float = 0.75
    # §7.1, §7.6 [U2]: cost arms also need the 95% CI upper bound of the cost ratio < 1.00.
    cost_ci_hi_max: float = 1.00
    # §7.2: H1b compares the best − worst gap at r = 0.3 with r = 0.7.
    h1b_r_lo: float = 0.3
    h1b_r_hi: float = 0.7
    # §7.3 [U4]: supported needs both simple effects ≥ 10 pp (point).
    h2_simple_min: float = 0.10
    # §7.3 [U4]: partial needs the interaction I ≥ 5 pp (point).
    h2_partial_min: float = 0.05
    # §7.3: disconfirmed (a) when I's 95% CI upper bound < 5 pp.
    h2_disconfirm_ci_hi: float = 0.05
    # §7.5 [U6]: "every other policy" for H3b (L3 − L0 is descriptive only).
    h3b_rivals: tuple[str, ...] = ("L1", "L2", "L4")
    # §7.6 [U2]: cost arm, point ρ₄ = TPS(L4)/TPS(best) ≤ 0.90 ("≥10% fewer").
    h4_cost_max: float = 0.90
    # §7.6 [U7]: disconfirmed (a) when the shortfall S trails by more than 10 pp …
    h4_shortfall_max: float = 0.10
    # … judged on the point (False, FP2 literal) or on S's CI lower bound (True, the alternative).
    h4_strict_disconfirm: bool = False
    # §7.6: disconfirmed (b) when κ = TPS(L4)/TPS(L2) has 95% CI lower bound > 1.00.
    h4_masking_cost_max: float = 1.00
    # §7.6, §4.1: single policies for "best single"; order is the tie-break (first wins,
    # stats.select), so a tie goes to L1, then L2.
    single_policies: tuple[str, ...] = ("L1", "L2", "L3")
    # §5.1 A4–A6, §6 Π2: the compacting policies.
    compacting_policies: tuple[str, ...] = ("L1", "L2", "L3", "L4")
    # §6 Π1: Acc(L0) − Acc(L1 at r = 0.3): point ≥ 10 pp and 95% CI lower bound > 0.
    pi1_r: float = 0.3
    pi1_min: float = 0.10
    # §6 Π2 [U10]: under-pressure share, L1–L4, r-pooled, point ≥ 25%.
    pi2_min: float = 0.25


DEFAULT_RULES = Rules()

FULL, TRUNC, MASK, SUMM, HYBRID = "L0", "L1", "L2", "L3", "L4"


# --- values and results --------------------------------------------------------------------------


@dataclass(frozen=True)
class Est:
    """A quantity as a rule sees it: point, 95% CI, and the p-value the rule reads.

    p is the Holm-adjusted p for a contrast in a family (A, RQ3), None for CI-only quantities.
    p_raw (unadjusted) is carried for reporting only.
    """

    point: float
    lo: float
    hi: float
    p: float | None = None
    p_raw: float | None = None

    @classmethod
    def from_boot(
        cls,
        boot: stats.Boot,
        p: float | None = None,
        p_raw: float | None = None,
        ci_alpha: float = stats.DEFAULT_ALPHA,
    ) -> Est:
        lo, hi = boot.ci(ci_alpha)
        return cls(float(boot.point), lo, hi, p, p_raw)


class Verdict(str, Enum):
    SUPPORTED = "supported"
    DISCONFIRMED = "disconfirmed"
    PARTIAL = "partial"
    INCONCLUSIVE = "inconclusive"


@dataclass(frozen=True)
class Result:
    name: str
    verdict: Verdict
    reason: str
    arms: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Precondition:
    met: bool
    reason: str
    arms: dict = field(default_factory=dict)


# --- common checks -------------------------------------------------------------------------------


def _p_ok(e: Est, rules: Rules) -> bool:
    if e.p is None:
        raise ValueError("a contrast in a Holm family needs its adjusted p (Est.p)")
    return e.p < rules.alpha


def sig_above(e: Est, rules: Rules = DEFAULT_RULES) -> bool:
    """PREREG §4.2 "CI above 0" in a Holm family: lower bound > 0 and adjusted p < α."""
    return _p_ok(e, rules) and e.lo > 0


def sig_below(e: Est, rules: Rules = DEFAULT_RULES) -> bool:
    """PREREG §4.2 "CI below 0" in a Holm family: upper bound < 0 and adjusted p < α."""
    return _p_ok(e, rules) and e.hi < 0


def ci_above(e: Est) -> bool:
    """CI-only check (no family): lower bound > 0."""
    return e.lo > 0


def ci_below(e: Est) -> bool:
    """CI-only check (no family): upper bound < 0."""
    return e.hi < 0


def holm_family(pvals: Mapping[str, float | None]) -> dict[str, float | None]:
    """Holm-adjust one family. A contrast not run (None) counts as p = 1 and stays None; one
    whose p is undefined (NaN: its bootstrap distribution has NaN replicates, e.g. a stratum
    with no leaves in some resamples) also counts as p = 1 and stays NaN (reading 3)."""
    names = list(pvals)

    def undefined(p):
        return p is None or p != p

    if not names or all(undefined(pvals[n]) for n in names):
        return {n: pvals[n] for n in names}
    adj = stats.holm([1.0 if undefined(pvals[n]) else pvals[n] for n in names])
    return {n: pvals[n] if undefined(pvals[n]) else float(a) for n, a in zip(names, adj)}


def _missing(**inputs) -> list[str]:
    return [k for k, v in inputs.items() if v is None]


def _decide(
    name: str,
    dis: bool,
    sup: bool,
    par: bool,
    arms: dict,
    rules: Rules,
    *,
    untestable: bool = False,
    pre_met: bool = True,
    missing: Sequence[str] = (),
) -> Result:
    """PREREG §7.0 precedence. arms are reported as given."""
    if untestable:
        return Result(name, Verdict.INCONCLUSIVE, "untestable: model floor not met", arms)
    if not pre_met:
        return Result(name, Verdict.INCONCLUSIVE, "assay sensitivity not shown", arms)
    if missing:
        return Result(name, Verdict.INCONCLUSIVE, f"not run: {', '.join(missing)}", arms)
    order = (
        [(dis, Verdict.DISCONFIRMED), (sup, Verdict.SUPPORTED)]
        if rules.disconfirmed_wins
        else [(sup, Verdict.SUPPORTED), (dis, Verdict.DISCONFIRMED)]
    )
    order.append((par, Verdict.PARTIAL))
    held = ", ".join(k for k, v in arms.items() if v) or "none"
    for cond, verdict in order:
        if cond:
            return Result(name, verdict, f"arms holding: {held}", arms)
    return Result(name, Verdict.INCONCLUSIVE, f"arms holding: {held}", arms)


# --- precondition --------------------------------------------------------------------------------


def precondition(pi1: Est | None, pi2: Est | None, rules: Rules = DEFAULT_RULES) -> Precondition:
    """PREREG §6 assay sensitivity. Both must hold, else H1a and H4 are inconclusive.

    pi1: Acc(L0) − Acc(L1 at r = 0.3), CI-only (unadjusted, "a check, not a claim").
    pi2: under-pressure share over L1–L4 episodes, r-pooled; point criterion.
    """
    miss = _missing(pi1=pi1, pi2=pi2)
    if miss:
        return Precondition(False, f"not run: {', '.join(miss)}", {})
    arms = {"pi1": pi1.point >= rules.pi1_min and ci_above(pi1), "pi2": pi2.point >= rules.pi2_min}
    if all(arms.values()):
        return Precondition(True, "met", arms)
    return Precondition(False, "failed: " + ", ".join(k for k, v in arms.items() if not v), arms)


# --- H1a and H4: margin + cost arms, gated by the precondition ----------------------------------


def _margin_arm(e: Est, margin_p: float, rules: Rules) -> bool:
    """PREREG §5.2: adjusted one-sided p (H0: δ ≥ +m) < margin_alpha and 95% CI hi < m."""
    return margin_p < rules.margin_alpha and e.hi < rules.margin


def _cost_arm(ratio: Est, point_max: float, rules: Rules) -> bool:
    """PREREG §4.3 [U2]: point ratio ≤ threshold and its 95% CI upper bound < 1.00."""
    return ratio.point <= point_max and ratio.hi < rules.cost_ci_hi_max


def h1a(
    delta: Est | None,
    margin_p: float | None,
    rho: Est | None,
    pre: Precondition,
    rules: Rules = DEFAULT_RULES,
    *,
    untestable: bool = False,
) -> Result:
    """PREREG §7.1, r = 0.5.

    delta: A2 = Acc(L3) − Acc(L2), p = Holm-adjusted (family A) two-sided p.
    margin_p: E1's one-sided p for H0: A2 ≥ +10 pp, Holm-adjusted across E1/E2 (U9).
    rho: TPS(L2) ÷ TPS(L3), CI-only.
    """
    miss = _missing(delta=delta, margin_p=margin_p, rho=rho)
    arms = (
        {}
        if miss
        else {
            "disconfirm": sig_above(delta, rules),
            "margin": _margin_arm(delta, margin_p, rules),
            "cost": _cost_arm(rho, rules.h1a_cost_max, rules),
        }
    )
    return _decide(
        "H1a",
        arms.get("disconfirm", False),
        arms.get("margin", False) and arms.get("cost", False),
        False,
        arms,
        rules,
        untestable=untestable,
        pre_met=pre.met,
        missing=miss,
    )


def h4(
    short: Est | None,
    margin_p: float | None,
    rho4: Est | None,
    kappa: Est | None,
    pre: Precondition,
    rules: Rules = DEFAULT_RULES,
    *,
    untestable: bool = False,
) -> Result:
    """PREREG §7.6, r-pooled.

    short: S = Acc(best single) − Acc(L4) (= −A8), best re-selected per replicate;
           p = Holm-adjusted (family A) two-sided p of A8.
    margin_p: E2's one-sided p for H0: S ≥ +10 pp, Holm-adjusted across E1/E2 (U9).
    rho4: TPS(L4) ÷ TPS(best), the same selected policy per replicate; CI-only.
    kappa: TPS(L4) ÷ TPS(L2); CI-only.
    """
    miss = _missing(short=short, margin_p=margin_p, rho4=rho4, kappa=kappa)
    arms = {}
    if not miss:
        trails = (
            short.lo > rules.h4_shortfall_max
            if rules.h4_strict_disconfirm
            else short.point > rules.h4_shortfall_max
        )
        arms = {
            "disconfirm_accuracy": trails and sig_above(short, rules),
            "disconfirm_cost": kappa.lo > rules.h4_masking_cost_max,
            "margin": _margin_arm(short, margin_p, rules),
            "cost": _cost_arm(rho4, rules.h4_cost_max, rules),
        }
    dis = arms.get("disconfirm_accuracy", False) or arms.get("disconfirm_cost", False)
    sup = arms.get("margin", False) and arms.get("cost", False)
    return _decide(
        "H4", dis, sup, False, arms, rules, untestable=untestable, pre_met=pre.met, missing=miss
    )


# --- H1b, H3a, H3b: sign tests in a Holm family --------------------------------------------------


def h1b(d: Est | None, rules: Rules = DEFAULT_RULES) -> Result:
    """PREREG §7.2. d: A7 = G(0.3) − G(0.7), p = Holm-adjusted (family A) two-sided p."""
    miss = _missing(d=d)
    arms = {} if miss else {"above": sig_above(d, rules), "below": sig_below(d, rules)}
    return _decide(
        "H1b", arms.get("below", False), arms.get("above", False), False, arms, rules, missing=miss
    )


def h3a(b1: Est | None, b2: Est | None, rules: Rules = DEFAULT_RULES) -> Result:
    """PREREG §7.4. Share missing, r-pooled; p = Holm-adjusted (RQ3 family).

    b1: L1 − L2, b2: L3 − L2. Partial [U6]: exactly one of them significantly above 0.
    """
    miss = _missing(b1=b1, b2=b2)
    arms = {}
    if not miss:
        arms = {
            "b1_above": sig_above(b1, rules),
            "b2_above": sig_above(b2, rules),
            "b1_below": sig_below(b1, rules),
            "b2_below": sig_below(b2, rules),
        }
    above = [arms.get("b1_above", False), arms.get("b2_above", False)]
    dis = arms.get("b1_below", False) or arms.get("b2_below", False)
    return _decide("H3a", dis, all(above), sum(above) == 1, arms, rules, missing=miss)


def h3b(rivals: Mapping[str, Est | None], rules: Rules = DEFAULT_RULES) -> Result:
    """PREREG §7.5. Confusion rate, r-pooled; {rival: L3 − rival}, p = Holm-adjusted (RQ3).

    The rivals must be exactly rules.h3b_rivals [U6] (default L1, L2, L4).
    """
    if set(rivals) != set(rules.h3b_rivals):
        raise ValueError(f"H3b compares L3 with {rules.h3b_rivals}, got {sorted(rivals)}")
    miss = [k for k in rules.h3b_rivals if rivals[k] is None]
    arms = {}
    if not miss:
        for k in rules.h3b_rivals:
            arms[f"vs_{k}_above"] = sig_above(rivals[k], rules)
            arms[f"vs_{k}_below"] = sig_below(rivals[k], rules)
    above = [arms.get(f"vs_{k}_above", False) for k in rules.h3b_rivals]
    dis = any(arms.get(f"vs_{k}_below", False) for k in rules.h3b_rivals)
    return _decide("H3b", dis, all(above), False, arms, rules, missing=miss)


# --- H2: provenance crossover --------------------------------------------------------------------


def h2(
    e_rec: Est | None, e_dia: Est | None, inter: Est | None, rules: Rules = DEFAULT_RULES
) -> Result:
    """PREREG §7.3, r-pooled, leaf error by L0-run stratum.

    e_rec: Err_rec(L2) − Err_rec(L3); e_dia: Err_dia(L3) − Err_dia(L2) (both CI-only).
    inter: I = (e_rec + e_dia) / 2 [U3], p = Holm-adjusted (family A) two-sided p of A9.
    """
    miss = _missing(e_rec=e_rec, e_dia=e_dia, inter=inter)
    arms = {}
    if not miss:
        i_sig = sig_above(inter, rules)
        arms = {
            "disconfirm_small_interaction": inter.hi < rules.h2_disconfirm_ci_hi,
            "disconfirm_same_sign": (
                (ci_above(e_rec) and ci_below(e_dia)) or (ci_below(e_rec) and ci_above(e_dia))
            ),
            "simple_effects_large": (
                e_rec.point >= rules.h2_simple_min
                and e_dia.point >= rules.h2_simple_min
                and ci_above(e_rec)
                and ci_above(e_dia)
            ),
            "interaction_above_0": i_sig,
            "partial_band": (
                inter.point >= rules.h2_partial_min and e_rec.point > 0 and e_dia.point > 0
            ),
        }
    dis = arms.get("disconfirm_small_interaction", False) or arms.get("disconfirm_same_sign", False)
    sup = arms.get("simple_effects_large", False) and arms.get("interaction_above_0", False)
    par = arms.get("partial_band", False) and arms.get("interaction_above_0", False)
    return _decide("H2", dis, sup, par, arms, rules, missing=miss)


# --- orchestration -------------------------------------------------------------------------------


@dataclass(frozen=True)
class Columns:
    """Per-episode outcome columns evaluate() reads (PREREG §3)."""

    accuracy: str = "accuracy"  # per-episode gold-write accuracy
    success: str = "success"  # τ² task success, 0/1
    tokens: str = "agent_tokens"  # agent tokens [U16]
    n_missing: str = "n_missing"  # gold writes labelled missing
    n_gold: str = "n_gold_writes"  # effective gold writes (= gold-write decisions)
    confused: str = "confused"  # 1 if ≥ 1 same-customer confusion
    wrong_rec: str = "wrong_rec"  # wrong high-information leaves, record-only stratum
    n_rec: str = "n_rec"  # leaves in the record-only stratum
    wrong_dia: str = "wrong_dia"  # wrong leaves, dialogue stratum
    n_dia: str = "n_dia"  # leaves in the dialogue stratum
    n_pressure: str = "n_pressure"  # gold-write decisions under pressure


@dataclass(frozen=True)
class Evaluation:
    """All verdicts, the precondition, every Est the rules read, and the seeds each one used.

    Contrast keys: A1–A9 (family A, §5.1), E1/E2 (margin tests, §5.2), B1–B5 (RQ3, §5.3; B3…
    follow rules.h3b_rivals), S (= −A8), rho, rho4, kappa (cost ratios), e_rec, e_dia, I (= A9),
    pi1, pi2. A value of None means not run.
    """

    precondition: Precondition
    results: dict[str, Result]
    contrasts: dict[str, Est | None]
    seeds: dict[str, tuple]


def _seeded(df, W, conds):
    """The rows of the seeds in which every condition is complete (U15), or None (not run).
    W.excluded: the U14/A2 blocks that do not count as missing; W.expected: the global task set."""
    seeds = stats.complete_seeds(df, conds, W.excluded, W.expected)
    if not seeds:
        return None, ()
    return df[df["seed"].isin(seeds)], tuple(int(s) for s in seeds)


def evaluate(
    df,
    W: stats.BootWeights,
    rules: Rules = DEFAULT_RULES,
    cols: Columns = Columns(),
    *,
    untestable: bool = False,
) -> Evaluation:
    """Compute every contrast PREREG §5–§7 needs with stats.py, then every verdict.

    df: tidy per-episode table (stats.py schema plus the Columns). W: the shared weights.
    untestable: the model decision tree ended in branch 4 (PREREG §9.1) → H1a, H4 untestable.
    """
    if len(rules.rs) != 3:
        raise ValueError("PREREG §5.1 numbers A1–A6 for exactly three r values")
    if rules.h1a_r not in rules.rs:
        raise ValueError(f"h1a_r={rules.h1a_r} is not in rs={rules.rs}")
    if 2 * 9 / (W.n_boot + 1) >= rules.alpha:
        warnings.warn(
            f"n_boot={W.n_boot} is too small for any family-A contrast to pass Holm", stacklevel=2
        )
    C = stats.Cond
    boots: dict[str, stats.Boot | None] = {}
    raw: dict[str, float | None] = {}
    seeds: dict[str, tuple] = {}

    def put(key, boot, p, used):
        boots[key], raw[key] = boot, p
        if boot is not None:
            seeds[key] = used

    acc, pooled = cols.accuracy, rules.rs
    tps = lambda d, c: stats.boot_ratio(d, cols.tokens, cols.success, c, W)  # noqa: E731

    # A1–A3: Acc(L3) − Acc(L2) at each r; at h1a_r also ρ = TPS(L2) / TPS(L3).
    for k, r in enumerate(rules.rs, start=1):
        sub, used = _seeded(df, W, [C(SUMM, r), C(MASK, r)])
        b = None if sub is None else stats.contrast(sub, acc, C(SUMM, r), C(MASK, r), W)
        put(f"A{k}", b, None if b is None else b.p_two_sided(), used)
        if r == rules.h1a_r:
            put(
                "rho",
                None if sub is None else tps(sub, C(MASK, r)) / tps(sub, C(SUMM, r)),
                None,
                used,
            )
            put("E1", b, None if b is None else stats.p_margin_upper(b.dist, rules.margin), used)

    # A4–A6: best − worst over L1–L4 at each r, range test; A7: G(r_lo) − G(r_hi).
    def gap_boots(sub, r):
        return stats.boot_means(sub, acc, [C(p, r) for p in rules.compacting_policies], W)

    for k, r in enumerate(rules.rs, start=4):
        sub, used = _seeded(df, W, [C(p, r) for p in rules.compacting_policies])
        bs = None if sub is None else gap_boots(sub, r)
        put(
            f"A{k}",
            None if bs is None else stats.gap(bs),
            None if bs is None else stats.range_test_p(bs),
            used,
        )
    sub, used = _seeded(
        df,
        W,
        [C(p, r) for p in rules.compacting_policies for r in (rules.h1b_r_lo, rules.h1b_r_hi)],
    )
    b = (
        None
        if sub is None
        else (stats.gap(gap_boots(sub, rules.h1b_r_lo)) - stats.gap(gap_boots(sub, rules.h1b_r_hi)))
    )
    put("A7", b, None if b is None else b.p_two_sided(), used)

    # A8 / S, E2, ρ₄, κ: hybrid vs best single, r-pooled, best re-selected per replicate.
    sub, used = _seeded(df, W, [C(p, pooled) for p in rules.compacting_policies])
    if sub is None:
        for key in ("A8", "S", "E2", "rho4", "kappa"):
            put(key, None, None, used)
    else:
        singles = [C(p, pooled) for p in rules.single_policies]
        best, sel = stats.select(stats.boot_means(sub, acc, [*singles, C(HYBRID, pooled)], W)[:-1])
        short = best - stats.boot_mean(sub, acc, C(HYBRID, pooled), W)
        put("A8", -short, short.p_two_sided(), used)
        put("S", short, short.p_two_sided(), used)
        put("E2", short, stats.p_margin_upper(short.dist, rules.margin), used)
        t4 = tps(sub, C(HYBRID, pooled))
        put("rho4", t4 / stats.take([tps(sub, c) for c in singles], sel), None, used)
        put("kappa", t4 / tps(sub, C(MASK, pooled)), None, used)

    # A9: H2 interaction from stratum error rates (ratios of sums), r-pooled, L2 vs L3.
    sub, used = _seeded(df, W, [C(MASK, pooled), C(SUMM, pooled)])
    if sub is None:
        for key in ("e_rec", "e_dia", "A9"):
            put(key, None, None, used)
    else:
        m_rec, s_rec = stats.boot_means(
            sub, cols.wrong_rec, [C(MASK, pooled), C(SUMM, pooled)], W, den=cols.n_rec
        )
        m_dia, s_dia = stats.boot_means(
            sub, cols.wrong_dia, [C(MASK, pooled), C(SUMM, pooled)], W, den=cols.n_dia
        )
        inter = ((m_rec - s_rec) + (s_dia - m_dia)) * 0.5
        put("e_rec", m_rec - s_rec, None, used)
        put("e_dia", s_dia - m_dia, None, used)
        put("A9", inter, inter.p_two_sided(), used)

    # RQ3: B1, B2 share missing vs L2; B3… confusion of L3 vs each rival (r-pooled).
    rq3 = [
        ("B1", cols.n_missing, cols.n_gold, TRUNC, MASK),
        ("B2", cols.n_missing, cols.n_gold, SUMM, MASK),
    ]
    rq3 += [(f"B{3 + i}", cols.confused, None, SUMM, rv) for i, rv in enumerate(rules.h3b_rivals)]
    for key, num, den, a, bpol in rq3:
        ca = C(a, pooled) if a != FULL else C(FULL)
        cb = C(bpol, pooled) if bpol != FULL else C(FULL)
        sub, used = _seeded(df, W, [ca, cb])
        b = None if sub is None else stats.contrast(sub, num, ca, cb, W, den=den)
        put(key, b, None if b is None else b.p_two_sided(), used)

    # Precondition: Π1 = Acc(L0) − Acc(L1 at pi1_r); Π2 = Σ under pressure ÷ Σ gold, L1–L4 pooled.
    sub, used = _seeded(df, W, [C(FULL), C(TRUNC, rules.pi1_r)])
    put(
        "pi1",
        None if sub is None else stats.contrast(sub, acc, C(FULL), C(TRUNC, rules.pi1_r), W),
        None,
        used,
    )
    pconds = [C(p, pooled) for p in rules.compacting_policies]
    sub, used = _seeded(df, W, pconds)
    if sub is None:
        put("pi2", None, None, used)
    else:
        num = stats.boot_means(sub, cols.n_pressure, pconds, W)
        den = stats.boot_means(sub, cols.n_gold, pconds, W)
        tot_n, tot_d = num[0], den[0]
        for x, y in zip(num[1:], den[1:]):
            tot_n, tot_d = tot_n + x, tot_d + y
        put("pi2", tot_n / tot_d, None, used)

    # Holm per family; margin tests Holm across E1/E2 [U9].
    adj = {}
    adj.update(holm_family({f"A{k}": raw[f"A{k}"] for k in range(1, 10)}))
    adj.update(holm_family({k: raw[k] for k, *_ in rq3}))
    adj.update(
        holm_family({"E1": raw["E1"], "E2": raw["E2"]})
        if rules.margin_holm
        else {"E1": raw["E1"], "E2": raw["E2"]}
    )
    adj["S"] = adj["A8"]
    adj["I"] = adj["A9"]
    boots["I"], raw["I"] = boots["A9"], raw["A9"]
    if "A9" in seeds:
        seeds["I"] = seeds["A9"]

    est = {
        k: None if b is None else Est.from_boot(b, adj.get(k), raw[k], rules.ci_alpha)
        for k, b in boots.items()
    }
    # E1/E2 carry their margin p; their point/CI are those of A2 and S.
    pre = precondition(est["pi1"], est["pi2"], rules)
    e1p = None if est["E1"] is None else est["E1"].p
    e2p = None if est["E2"] is None else est["E2"].p
    a2 = est[f"A{rules.rs.index(rules.h1a_r) + 1}"]
    results = {
        "H1a": h1a(a2, e1p, est["rho"], pre, rules, untestable=untestable),
        "H1b": h1b(est["A7"], rules),
        "H2": h2(est["e_rec"], est["e_dia"], est["I"], rules),
        "H3a": h3a(est["B1"], est["B2"], rules),
        "H3b": h3b({rv: est[f"B{3 + i}"] for i, rv in enumerate(rules.h3b_rivals)}, rules),
        "H4": h4(est["S"], e2p, est["rho4"], est["kappa"], pre, rules, untestable=untestable),
    }
    return Evaluation(pre, results, est, seeds)


# --- hypotheses.json (T9's input, written by python -m analysis.study) ---------------------------


def _plain(x):
    """JSON-safe value: numpy scalars → Python; NaN → None; ±inf → "inf" / "-inf"."""
    if hasattr(x, "item") and not isinstance(x, (list, tuple, dict)):
        x = x.item()
    if isinstance(x, float):
        if x != x:
            return None
        if x in (float("inf"), float("-inf")):
            return "inf" if x > 0 else "-inf"
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    return x


def key_contrasts(rules: Rules = DEFAULT_RULES) -> dict[str, tuple[str, ...]]:
    """The Evaluation.contrasts keys each hypothesis's rule reads (its T9 key numbers)."""
    a = f"A{rules.rs.index(rules.h1a_r) + 1}"
    return {
        "H1a": (a, "E1", "rho"),
        "H1b": ("A7",),
        "H2": ("e_rec", "e_dia", "I"),
        "H3a": ("B1", "B2"),
        "H3b": tuple(f"B{3 + i}" for i in range(len(rules.h3b_rivals))),
        "H4": ("S", "E2", "rho4", "kappa"),
    }


def to_json(
    ev: Evaluation, rules: Rules = DEFAULT_RULES, boot: tuple[int, int] | None = None
) -> dict:
    """The Evaluation as strict JSON (figures.verdict_rows reads its "hypotheses" list):

    {"bootstrap": {n_boot, seed} | null, "precondition": {met, reason, arms},
     "hypotheses": [{hypothesis, verdict, reason, arms, numbers}],
     "contrasts": {key: {point, lo, hi, p, p_raw, seeds} | null (not run)}}
    numbers: per key the rule reads, "<key>" = point and "<key> 95% CI" = [lo, hi], plus
    "<key> p" for keys with a family or margin p (E1, E2 carry only their margin p).
    """

    def numbers(keys):
        out = {}
        for k in keys:
            e = ev.contrasts.get(k)
            if e is None:
                out[k] = "not run"
                continue
            if k not in ("E1", "E2"):
                out[k], out[f"{k} 95% CI"] = e.point, [e.lo, e.hi]
            if e.p is not None:
                out[f"{k} p"] = e.p
        return out

    keys = key_contrasts(rules)
    pre = ev.precondition
    doc = {
        "bootstrap": None if boot is None else {"n_boot": boot[0], "seed": boot[1]},
        "precondition": {"met": pre.met, "reason": pre.reason, "arms": pre.arms},
        "hypotheses": [
            {
                "hypothesis": h,
                "verdict": r.verdict.value,
                "reason": r.reason,
                "arms": r.arms,
                "numbers": numbers(keys.get(h, ())),
            }
            for h, r in ev.results.items()
        ],
        "contrasts": {
            k: None
            if e is None
            else {
                "point": e.point,
                "lo": e.lo,
                "hi": e.hi,
                "p": e.p,
                "p_raw": e.p_raw,
                "seeds": list(ev.seeds.get(k, ())),
            }
            for k, e in ev.contrasts.items()
        },
    }
    return _plain(doc)
