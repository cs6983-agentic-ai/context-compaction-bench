"""Tests for analysis/study/hypotheses.py (spec §6.11; PREREG draft §6–§7).

Verdict functions are tested with tables of hand-written Est values, one row per branch.
"""

import dataclasses
import math

import numpy as np
import pytest

from analysis.study import hypotheses as hy
from analysis.study import stats
from analysis.study.hypotheses import Est, Verdict

S, D, P, I = Verdict.SUPPORTED, Verdict.DISCONFIRMED, Verdict.PARTIAL, Verdict.INCONCLUSIVE
NAN = float("nan")
R = hy.DEFAULT_RULES


def E(point, lo, hi, p=None):
    return Est(point, lo, hi, p)


# --- Task 1: Rules and common machinery --------------------------------------------------------

def test_default_rules_mirror_the_draft():
    assert R.alpha == 0.05 and R.ci_alpha == 0.05
    assert R.margin == 0.10 and R.margin_alpha == 0.025 and R.margin_holm is True
    assert R.disconfirmed_wins is True
    assert R.h1a_r == 0.5 and R.h1a_cost_max == 0.75
    assert R.cost_ci_hi_max == 1.00
    assert (R.h1b_r_lo, R.h1b_r_hi) == (0.3, 0.7)
    assert R.h2_simple_min == 0.10 and R.h2_partial_min == 0.05
    assert R.h2_disconfirm_ci_hi == 0.05
    assert R.h3b_rivals == ("L1", "L2", "L4")
    assert R.h4_cost_max == 0.90 and R.h4_shortfall_max == 0.10
    assert R.h4_strict_disconfirm is False and R.h4_masking_cost_max == 1.00
    assert R.pi1_r == 0.3 and R.pi1_min == 0.10 and R.pi2_min == 0.25
    assert R.rs == (0.3, 0.5, 0.7)
    assert R.single_policies == ("L1", "L2", "L3")
    assert R.compacting_policies == ("L1", "L2", "L3", "L4")


def test_rules_frozen_and_replaceable():
    with pytest.raises(dataclasses.FrozenInstanceError):
        R.alpha = 0.1
    r2 = dataclasses.replace(R, pi2_min=0.3)
    assert r2.pi2_min == 0.3 and R.pi2_min == 0.25


@pytest.mark.parametrize("e, above, below", [
    (E(0.2, 0.1, 0.3, 0.01), True, False),
    (E(-0.2, -0.3, -0.1, 0.01), False, True),
    (E(0.2, 0.1, 0.3, 0.05), False, False),     # p must be strictly < alpha
    (E(0.2, 0.0, 0.3, 0.01), False, False),     # lo must be strictly > 0
    (E(-0.2, -0.3, 0.0, 0.01), False, False),
    (E(0.2, NAN, NAN, 0.01), False, False),
    (E(0.2, 0.1, 0.3, NAN), False, False),
])
def test_sig_above_below(e, above, below):
    assert hy.sig_above(e, R) is above
    assert hy.sig_below(e, R) is below


def test_sig_needs_a_family_p():
    with pytest.raises(ValueError):
        hy.sig_above(E(0.2, 0.1, 0.3), R)
    with pytest.raises(ValueError):
        hy.sig_below(E(0.2, 0.1, 0.3), R)


def test_ci_only_checks():
    assert hy.ci_above(E(0.2, 0.1, 0.3)) and not hy.ci_above(E(0.2, 0.0, 0.3))
    assert hy.ci_below(E(-0.2, -0.3, -0.1)) and not hy.ci_below(E(0, -0.3, NAN))


def test_est_from_boot():
    W = stats.weights({"x": ["a", "b"]}, n_boot=50, seed=0)
    b = stats.Boot(0.2, np.linspace(0.1, 0.3, 50), W.key)
    e = Est.from_boot(b, p=0.04, p_raw=0.02)
    assert e.point == 0.2 and (e.lo, e.hi) == b.ci(0.05) and e.p == 0.04 and e.p_raw == 0.02


def test_holm_family_fills_missing_with_one():
    out = hy.holm_family({"a": 0.01, "b": None, "c": 0.04})
    ref = stats.holm([0.01, 1.0, 0.04])
    assert out["a"] == pytest.approx(ref[0]) and out["c"] == pytest.approx(ref[2])
    assert out["b"] is None
    assert hy.holm_family({"a": None}) == {"a": None}


@pytest.mark.parametrize("kw, want, reason", [
    (dict(untestable=True, pre_met=False, missing=["x"], dis=True, sup=True, par=True),
     I, "untestable"),
    (dict(pre_met=False, missing=["x"], dis=True, sup=True), I, "assay sensitivity not shown"),
    (dict(missing=["x"], dis=True, sup=True), I, "not run"),
    (dict(dis=True, sup=True, par=True), D, ""),
    (dict(sup=True, par=True), S, ""),
    (dict(par=True), P, ""),
    (dict(), I, ""),
])
def test_decide_precedence(kw, want, reason):
    args = dict(untestable=False, pre_met=True, missing=[], dis=False, sup=False, par=False)
    args.update(kw)
    res = hy._decide("Hx", args.pop("dis"), args.pop("sup"), args.pop("par"), {}, R, **args)
    assert res.verdict is want and reason in res.reason


def test_decide_supported_wins_when_u1_flipped():
    r = dataclasses.replace(R, disconfirmed_wins=False)
    assert hy._decide("Hx", True, True, False, {}, r).verdict is S
    assert hy._decide("Hx", True, False, False, {}, r).verdict is D


# --- Task 2: precondition (PREREG §6) ------------------------------------------------------------

PI1_OK, PI2_OK = E(0.15, 0.05, 0.25), E(0.40, 0.35, 0.45)


@pytest.mark.parametrize("pi1, pi2, met, reason", [
    (PI1_OK, PI2_OK, True, "met"),
    (E(0.10, 0.01, 0.2), E(0.25, 0.2, 0.3), True, "met"),     # both thresholds are ≥
    (E(0.09, 0.01, 0.2), PI2_OK, False, "pi1"),                # Π1 point below 10 pp
    (E(0.15, 0.0, 0.3), PI2_OK, False, "pi1"),                 # Π1 lower bound must be > 0
    (E(0.15, NAN, NAN), PI2_OK, False, "pi1"),
    (PI1_OK, E(0.24, 0.2, 0.3), False, "pi2"),                 # Π2 point below 25%
    (PI1_OK, E(0.30, 0.1, 0.5), True, "met"),                  # Π2 is a point criterion
    (PI1_OK, E(NAN, NAN, NAN), False, "pi2"),
    (E(0.0, -0.1, 0.1), E(0.1, 0.0, 0.2), False, "pi1, pi2"),
    (None, PI2_OK, False, "not run: pi1"),
    (PI1_OK, None, False, "not run: pi2"),
])
def test_precondition(pi1, pi2, met, reason):
    pre = hy.precondition(pi1, pi2)
    assert pre.met is met
    assert reason in pre.reason


def test_precondition_uses_rules():
    r = dataclasses.replace(R, pi2_min=0.5)
    assert not hy.precondition(PI1_OK, PI2_OK, r).met


# --- Task 3: H1a and H4 (PREREG §7.1, §7.6) ------------------------------------------------------

MET = hy.Precondition(True, "met")
UNMET = hy.Precondition(False, "failed: pi2")

DELTA0 = E(0.0, -0.04, 0.05, 0.6)        # Acc(L3) − Acc(L2) at 0.5, Holm p(A2)
DELTA_UP = E(0.05, 0.01, 0.09, 0.01)     # significantly above 0, yet CI hi < 10 pp
RHO_OK = E(0.60, 0.50, 0.70)             # TPS(L2) / TPS(L3)

H1A_ROWS = [
    # name, kwargs, verdict, reason fragment
    ("supported", {}, S, ""),
    ("masking better does not disconfirm", dict(delta=E(-0.15, -0.2, -0.1, 0.001)), S, ""),
    ("disconfirmed", dict(delta=E(0.2, 0.1, 0.3, 0.001)), D, ""),
    ("disconfirm needs Holm p", dict(delta=E(0.2, 0.1, 0.3, 0.06), margin_p=0.9), I, ""),
    ("disconfirm needs lo > 0", dict(delta=E(0.2, 0.0, 0.3, 0.01), margin_p=0.9), I, ""),
    ("U1: both hold, disconfirmed wins", dict(delta=DELTA_UP), D, ""),
    ("margin CI hi == 10 pp fails", dict(delta=E(0.0, -0.05, 0.10, 0.9)), I, ""),
    ("margin p == 0.025 fails", dict(margin_p=0.025), I, ""),
    ("margin p NaN fails", dict(margin_p=NAN), I, ""),
    ("cost point 0.75 passes", dict(rho=E(0.75, 0.6, 0.9)), S, ""),
    ("cost point 0.76 fails", dict(rho=E(0.76, 0.6, 0.9)), I, ""),
    ("cost CI hi 1.00 fails", dict(rho=E(0.6, 0.4, 1.0)), I, ""),
    ("cost NaN CI fails", dict(rho=E(0.6, NAN, NAN)), I, ""),
    ("precondition failed beats disconfirmed", dict(delta=E(0.2, 0.1, 0.3, 0.001), pre=UNMET),
     I, "assay sensitivity not shown"),
    ("untestable", dict(untestable=True), I, "untestable"),
    ("not run", dict(rho=None), I, "not run: rho"),
    ("not run margin", dict(margin_p=None), I, "not run: margin_p"),
]


@pytest.mark.parametrize("name, kw, want, reason", H1A_ROWS, ids=[r[0] for r in H1A_ROWS])
def test_h1a(name, kw, want, reason):
    args = dict(delta=DELTA0, margin_p=0.001, rho=RHO_OK, pre=MET)
    args.update(kw)
    res = hy.h1a(**args)
    assert res.name == "H1a" and res.verdict is want and reason in res.reason


def test_h1a_supported_wins_when_u1_flipped():
    r = dataclasses.replace(R, disconfirmed_wins=False)
    assert hy.h1a(DELTA_UP, 0.001, RHO_OK, MET, r).verdict is S


def test_h1a_arms_reported():
    res = hy.h1a(DELTA0, 0.001, E(0.8, 0.7, 0.9), MET)
    assert res.arms == {"disconfirm": False, "margin": True, "cost": False}


SHORT0 = E(0.0, -0.05, 0.05, 1.0)        # S = Acc(best) − Acc(L4), Holm p(A8)
RHO4_OK = E(0.80, 0.70, 0.90)            # TPS(L4) / TPS(best)
KAPPA_OK = E(0.90, 0.80, 1.00)           # TPS(L4) / TPS(L2)

H4_ROWS = [
    ("supported", {}, S, ""),
    ("hybrid better is fine", dict(short=E(-0.1, -0.15, -0.05, 0.001)), S, ""),
    ("disconfirmed (a)", dict(short=E(0.15, 0.05, 0.25, 0.01)), D, ""),
    ("(a) point == 10 pp is not > 10 pp", dict(short=E(0.10, 0.05, 0.15, 0.01)), I, ""),
    ("(a) needs Holm p", dict(short=E(0.15, 0.05, 0.25, 0.2)), I, ""),
    ("(a) needs lo > 0", dict(short=E(0.15, 0.0, 0.25, 0.01)), I, ""),
    ("disconfirmed (b), U1 wins over supported", dict(kappa=E(1.3, 1.1, 1.5)), D, ""),
    ("(b) lo == 1.00 does not disconfirm", dict(kappa=E(1.3, 1.0, 1.5)), S, ""),
    ("(b) NaN does not disconfirm", dict(kappa=E(1.3, NAN, NAN)), S, ""),
    ("margin CI hi == 10 pp fails", dict(short=E(0.03, -0.02, 0.10, 0.5)), I, ""),
    ("margin p fails", dict(margin_p=0.03), I, ""),
    ("cost point 0.90 passes", dict(rho4=E(0.90, 0.8, 0.99)), S, ""),
    ("cost point 0.91 fails", dict(rho4=E(0.91, 0.8, 0.99)), I, ""),
    ("cost CI hi 1.00 fails", dict(rho4=E(0.8, 0.6, 1.0)), I, ""),
    ("precondition failed", dict(pre=UNMET, short=E(0.15, 0.05, 0.25, 0.01)), I, "assay"),
    ("untestable", dict(untestable=True), I, "untestable"),
    ("not run", dict(kappa=None), I, "not run: kappa"),
]


@pytest.mark.parametrize("name, kw, want, reason", H4_ROWS, ids=[r[0] for r in H4_ROWS])
def test_h4(name, kw, want, reason):
    args = dict(short=SHORT0, margin_p=0.001, rho4=RHO4_OK, kappa=KAPPA_OK, pre=MET)
    args.update(kw)
    res = hy.h4(**args)
    assert res.name == "H4" and res.verdict is want and reason in res.reason


def test_h4_strict_disconfirmation_u7():
    r = dataclasses.replace(R, h4_strict_disconfirm=True)
    mid = E(0.15, 0.05, 0.25, 0.01)
    assert hy.h4(mid, 0.9, RHO4_OK, KAPPA_OK, MET).verdict is D
    assert hy.h4(mid, 0.9, RHO4_OK, KAPPA_OK, MET, r).verdict is I
    assert hy.h4(E(0.25, 0.12, 0.35, 0.01), 0.9, RHO4_OK, KAPPA_OK, MET, r).verdict is D


def test_h4_supported_wins_when_u1_flipped():
    r = dataclasses.replace(R, disconfirmed_wins=False)
    assert hy.h4(SHORT0, 0.001, RHO4_OK, E(1.3, 1.1, 1.5), MET, r).verdict is S


# --- Task 4: H1b, H3a, H3b (PREREG §7.2, §7.4, §7.5) ---------------------------------------------

UP, DOWN, FLAT = E(0.1, 0.05, 0.15, 0.01), E(-0.1, -0.15, -0.05, 0.01), E(0.0, -0.05, 0.05, 0.9)
UP_NS = E(0.1, 0.05, 0.15, 0.06)          # CI above 0 but Holm p not < α
DOWN_NS = E(-0.1, -0.15, -0.05, 0.05)


@pytest.mark.parametrize("d, want", [
    (UP, S), (DOWN, D), (FLAT, I), (UP_NS, I), (DOWN_NS, I),
    (E(0.1, 0.0, 0.2, 0.01), I), (E(0.1, NAN, NAN, 0.01), I),
])
def test_h1b(d, want):
    res = hy.h1b(d)
    assert res.name == "H1b" and res.verdict is want


def test_h1b_not_run():
    assert "not run" in hy.h1b(None).reason


@pytest.mark.parametrize("b1, b2, want", [
    (UP, UP, S),
    (UP, FLAT, P), (FLAT, UP, P),
    (UP, UP_NS, P),
    (DOWN, FLAT, D), (FLAT, DOWN, D),
    (UP, DOWN, D),               # partial and disconfirmed both hold → disconfirmed
    (DOWN, DOWN, D),
    (FLAT, FLAT, I), (UP_NS, DOWN_NS, I),
])
def test_h3a(b1, b2, want):
    res = hy.h3a(b1, b2)
    assert res.name == "H3a" and res.verdict is want


def test_h3a_not_run():
    assert hy.h3a(UP, None).reason == "not run: b2"


@pytest.mark.parametrize("vals, want", [
    ((UP, UP, UP), S),
    ((UP, UP, FLAT), I), ((UP, UP_NS, UP), I),
    ((UP, UP, DOWN), D), ((DOWN, FLAT, FLAT), D),
    ((FLAT, FLAT, FLAT), I),
])
def test_h3b(vals, want):
    res = hy.h3b(dict(zip(("L1", "L2", "L4"), vals)))
    assert res.name == "H3b" and res.verdict is want


def test_h3b_rival_set_must_match_rules():
    with pytest.raises(ValueError):
        hy.h3b({"L1": UP, "L2": UP})
    with pytest.raises(ValueError):
        hy.h3b({"L0": UP, "L1": UP, "L2": UP, "L4": UP})
    r = dataclasses.replace(R, h3b_rivals=("L0", "L1", "L2", "L4"))
    assert hy.h3b({"L0": UP, "L1": UP, "L2": UP, "L4": UP}, r).verdict is S
    assert hy.h3b({"L1": UP, "L2": None, "L4": UP}).reason == "not run: L2"


# --- Task 5: H2 (PREREG §7.3) --------------------------------------------------------------------

H2_ROWS = [
    # name, e_rec, e_dia, I (p = Holm p(A9)), verdict
    ("supported", E(0.15, 0.05, 0.25), E(0.12, 0.02, 0.22), E(0.135, 0.06, 0.21, 0.01), S),
    ("supported at exactly 10 pp", E(0.10, 0.05, 0.15), E(0.10, 0.02, 0.18),
     E(0.10, 0.05, 0.15, 0.01), S),
    ("partial: 5-10 pp band", E(0.07, 0.01, 0.13), E(0.06, 0.0, 0.12), E(0.065, 0.02, 0.11, 0.01), P),
    ("partial: I >= 10 pp but a simple effect < 10 pp", E(0.20, 0.1, 0.3), E(0.08, 0.02, 0.14),
     E(0.14, 0.08, 0.20, 0.01), P),
    ("partial: simple-effect CI touches 0", E(0.15, 0.05, 0.25), E(0.12, 0.0, 0.24),
     E(0.135, 0.06, 0.21, 0.01), P),
    ("partial needs Holm-significant I", E(0.07, 0.01, 0.13), E(0.06, 0.0, 0.12),
     E(0.065, 0.02, 0.11, 0.06), I),
    ("supported needs Holm-significant I", E(0.15, 0.05, 0.25), E(0.12, 0.02, 0.22),
     E(0.135, 0.06, 0.21, 0.06), I),
    ("partial needs both points > 0", E(0.15, 0.05, 0.25), E(-0.01, -0.1, 0.08),
     E(0.07, 0.01, 0.13, 0.01), I),
    ("partial needs I point >= 5 pp", E(0.06, 0.01, 0.11), E(0.038, 0.0, 0.08),
     E(0.049, 0.01, 0.09, 0.01), I),
    ("disconfirmed (a): I CI hi < 5 pp", E(0.02, -0.02, 0.06), E(0.0, -0.04, 0.04),
     E(0.01, -0.02, 0.04, 0.5), D),
    ("(a) boundary: I CI hi == 5 pp", E(0.02, -0.02, 0.06), E(0.0, -0.04, 0.04),
     E(0.01, -0.02, 0.05, 0.5), I),
    ("disconfirmed (b): L2 − L3 significantly same sign (rec up)", E(0.2, 0.1, 0.3),
     E(-0.15, -0.25, -0.05), E(0.025, -0.05, 0.10, 0.5), D),
    ("disconfirmed (b): (rec down)", E(-0.2, -0.3, -0.1), E(0.15, 0.05, 0.25),
     E(-0.025, -0.1, 0.05, 0.5), D),
    ("(b) needs both CIs to exclude 0", E(0.2, 0.1, 0.3), E(-0.15, -0.25, 0.0),
     E(0.025, -0.05, 0.10, 0.5), I),
    ("inconclusive: I CI spans 0 and 5 pp", E(0.06, -0.02, 0.14), E(0.06, -0.02, 0.14),
     E(0.06, -0.01, 0.13, 0.2), I),
    ("NaN simple effects", E(0.15, NAN, NAN), E(0.12, NAN, NAN), E(0.135, 0.06, 0.21, 0.01), P),
]


@pytest.mark.parametrize("name, e_rec, e_dia, inter, want", H2_ROWS, ids=[r[0] for r in H2_ROWS])
def test_h2(name, e_rec, e_dia, inter, want):
    res = hy.h2(e_rec, e_dia, inter)
    assert res.name == "H2" and res.verdict is want


def test_h2_not_run_and_thresholds_from_rules():
    assert hy.h2(None, UP, UP).reason == "not run: e_rec"
    r = dataclasses.replace(R, h2_simple_min=0.20)
    assert hy.h2(E(0.15, 0.05, 0.25), E(0.12, 0.02, 0.22), E(0.135, 0.06, 0.21, 0.01), r).verdict is P
