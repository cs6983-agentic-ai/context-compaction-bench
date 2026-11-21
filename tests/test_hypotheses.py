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
