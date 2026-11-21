"""Hypothesis verdicts and the assay-sensitivity precondition (spec §6.11; PREREG §6–§7).

    !!! The defaults in DEFAULT_RULES mirror the UNAPPROVED draft analysis/study/PREREG.draft.md
    !!! at commit 13e2c73 (its recommended values for U1–U17). Before any verdict is reported,
    !!! re-check every Rules field against the approved analysis/study/PREREG.md.

One pure function per hypothesis (h1a, h1b, h2, h3a, h3b, h4) and one for the precondition. They
take Est values (point, 95% CI, and the p-value the rule reads), never data, and return a Result:
a Verdict, a reason string, and the truth value of every arm. evaluate() computes those Est values
from the per-episode table with stats.py, applies Holm per family and calls the functions.

Readings chosen where the draft is ambiguous (the most conservative one each time):
 1. "Holm-adjusted p < 0.05" is strict (PREREG §4.2), although stats.holm_reject uses ≤.
 2. A NaN anywhere in an arm (e.g. a cost ratio with inf/inf replicates, PREREG §3 TPS) makes
    that arm false: NaN never supports and never disconfirms.
 3. A contrast that is not run (its cells are missing; PREREG §9.4) counts as p = 1 in its Holm
    family, so the family size never shrinks. A hypothesis missing ANY of its inputs is
    inconclusive ("not run"), even if the inputs it has would already disconfirm it.
 4. A precondition input that is not run means the precondition is not met.
 5. Precedence (§7.0): untestable → precondition failed → not run → disconfirmed → supported →
    partial → inconclusive. So H1a/H4 are inconclusive when the precondition fails even if their
    disconfirmation arm holds (as §7.0 states).
 6. Each contrast uses the seeds in which ALL conditions of that contrast are complete (U15);
    for H4 and H1b that means every condition the rule reads (accuracy and TPS, all r).
 7. Π2 pools L1–L4 and all r into one ratio of sums (Σ under pressure ÷ Σ effective gold writes).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum

from analysis.study import stats


# --- rules ---------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Rules:
    """Every threshold, α, comparison set and tie-break the verdicts use (PREREG draft values)."""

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
    def from_boot(cls, boot: stats.Boot, p: float | None = None, p_raw: float | None = None,
                  ci_alpha: float = stats.DEFAULT_ALPHA) -> "Est":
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
    """Holm-adjust one family. A contrast not run (None) counts as p = 1 and stays None."""
    names = list(pvals)
    if not names or all(pvals[n] is None for n in names):
        return {n: None for n in names}
    adj = stats.holm([1.0 if pvals[n] is None else pvals[n] for n in names])
    return {n: None if pvals[n] is None else float(a) for n, a in zip(names, adj)}


def _missing(**inputs) -> list[str]:
    return [k for k, v in inputs.items() if v is None]


def _decide(name: str, dis: bool, sup: bool, par: bool, arms: dict, rules: Rules, *,
            untestable: bool = False, pre_met: bool = True, missing: Sequence[str] = ()) -> Result:
    """PREREG §7.0 precedence. arms are reported as given."""
    if untestable:
        return Result(name, Verdict.INCONCLUSIVE, "untestable: model floor not met", arms)
    if not pre_met:
        return Result(name, Verdict.INCONCLUSIVE, "assay sensitivity not shown", arms)
    if missing:
        return Result(name, Verdict.INCONCLUSIVE, f"not run: {', '.join(missing)}", arms)
    order = ([(dis, Verdict.DISCONFIRMED), (sup, Verdict.SUPPORTED)] if rules.disconfirmed_wins
             else [(sup, Verdict.SUPPORTED), (dis, Verdict.DISCONFIRMED)])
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
    arms = {"pi1": pi1.point >= rules.pi1_min and ci_above(pi1),
            "pi2": pi2.point >= rules.pi2_min}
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


def h1a(delta: Est | None, margin_p: float | None, rho: Est | None, pre: Precondition,
        rules: Rules = DEFAULT_RULES, *, untestable: bool = False) -> Result:
    """PREREG §7.1, r = 0.5.

    delta: A2 = Acc(L3) − Acc(L2), p = Holm-adjusted (family A) two-sided p.
    margin_p: E1's one-sided p for H0: A2 ≥ +10 pp, Holm-adjusted across E1/E2 (U9).
    rho: TPS(L2) ÷ TPS(L3), CI-only.
    """
    miss = _missing(delta=delta, margin_p=margin_p, rho=rho)
    arms = {} if miss else {"disconfirm": sig_above(delta, rules),
                            "margin": _margin_arm(delta, margin_p, rules),
                            "cost": _cost_arm(rho, rules.h1a_cost_max, rules)}
    return _decide("H1a", arms.get("disconfirm", False),
                   arms.get("margin", False) and arms.get("cost", False), False, arms, rules,
                   untestable=untestable, pre_met=pre.met, missing=miss)


def h4(short: Est | None, margin_p: float | None, rho4: Est | None, kappa: Est | None,
       pre: Precondition, rules: Rules = DEFAULT_RULES, *, untestable: bool = False) -> Result:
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
        trails = (short.lo > rules.h4_shortfall_max if rules.h4_strict_disconfirm
                  else short.point > rules.h4_shortfall_max)
        arms = {"disconfirm_accuracy": trails and sig_above(short, rules),
                "disconfirm_cost": kappa.lo > rules.h4_masking_cost_max,
                "margin": _margin_arm(short, margin_p, rules),
                "cost": _cost_arm(rho4, rules.h4_cost_max, rules)}
    dis = arms.get("disconfirm_accuracy", False) or arms.get("disconfirm_cost", False)
    sup = arms.get("margin", False) and arms.get("cost", False)
    return _decide("H4", dis, sup, False, arms, rules,
                   untestable=untestable, pre_met=pre.met, missing=miss)


# --- H1b, H3a, H3b: sign tests in a Holm family --------------------------------------------------

def h1b(d: Est | None, rules: Rules = DEFAULT_RULES) -> Result:
    """PREREG §7.2. d: A7 = G(0.3) − G(0.7), p = Holm-adjusted (family A) two-sided p."""
    miss = _missing(d=d)
    arms = {} if miss else {"above": sig_above(d, rules), "below": sig_below(d, rules)}
    return _decide("H1b", arms.get("below", False), arms.get("above", False), False, arms, rules,
                   missing=miss)


def h3a(b1: Est | None, b2: Est | None, rules: Rules = DEFAULT_RULES) -> Result:
    """PREREG §7.4. Share missing, r-pooled; p = Holm-adjusted (RQ3 family).

    b1: L1 − L2, b2: L3 − L2. Partial [U6]: exactly one of them significantly above 0.
    """
    miss = _missing(b1=b1, b2=b2)
    arms = {}
    if not miss:
        arms = {"b1_above": sig_above(b1, rules), "b2_above": sig_above(b2, rules),
                "b1_below": sig_below(b1, rules), "b2_below": sig_below(b2, rules)}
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

def h2(e_rec: Est | None, e_dia: Est | None, inter: Est | None,
       rules: Rules = DEFAULT_RULES) -> Result:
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
            "disconfirm_same_sign": ((ci_above(e_rec) and ci_below(e_dia))
                                     or (ci_below(e_rec) and ci_above(e_dia))),
            "simple_effects_large": (e_rec.point >= rules.h2_simple_min
                                     and e_dia.point >= rules.h2_simple_min
                                     and ci_above(e_rec) and ci_above(e_dia)),
            "interaction_above_0": i_sig,
            "partial_band": (inter.point >= rules.h2_partial_min
                             and e_rec.point > 0 and e_dia.point > 0),
        }
    dis = arms.get("disconfirm_small_interaction", False) or arms.get("disconfirm_same_sign", False)
    sup = arms.get("simple_effects_large", False) and arms.get("interaction_above_0", False)
    par = arms.get("partial_band", False) and arms.get("interaction_above_0", False)
    return _decide("H2", dis, sup, par, arms, rules, missing=miss)
