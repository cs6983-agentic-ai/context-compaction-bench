"""Tests for analysis/study/numbers.py (numbers.tex export, spec §1, §6.11; ticket fp4-i6k.5)."""

import math

import pytest

from analysis.study import numbers as nb

NA = r"\NA"


# --- Task 1: names and formatters --------------------------------------------------------------

@pytest.mark.parametrize("parts, name", [
    (("A1", "Point"), "AOnePoint"),
    (("H1a", "Verdict"), "HOneAVerdict"),
    (("e_rec", "CI"), "ERecCI"),
    (("rho4", "Lo"), "RhoFourLo"),
    (("pi2",), "PiTwo"),
    (("qwen3-8b", "max_steps"), "QwenThreeEightBMaxSteps"),
    (("qwen3.5-9b", "B", "retail"), "QwenThreePointFiveNineBBRetail"),
    (("r", "0.3"), "RZeroPointThree"),
    (("B12",), "BOneTwo"),
])
def test_macro_name(parts, name):
    assert nb.macro_name(*parts) == name


@pytest.mark.parametrize("bad", ["", "_", "3"])
def test_macro_name_rejects_names_without_a_leading_letter(bad):
    with pytest.raises(ValueError):
        nb.macro_name(bad)


@pytest.mark.parametrize("x, out", [
    (0.1234, "12.3"), (-0.05, r"\ensuremath{-}5.0"), (0.0, "0.0"), (1.0, "100.0"),
    (-0.00001, "0.0"),  # no negative zero
    (None, NA), (math.nan, NA), (math.inf, r"\ensuremath{\infty}"),
])
def test_pct(x, out):
    assert nb.pct(x) == out


@pytest.mark.parametrize("x, out", [
    (0.734, "0.73"), (1.0, "1.00"), (math.inf, r"\ensuremath{\infty}"), (None, NA),
    (-math.inf, r"\ensuremath{-}\ensuremath{\infty}"),
])
def test_ratio(x, out):
    assert nb.ratio(x) == out


@pytest.mark.parametrize("x, out", [
    (0.0123, "0.012"), (0.0004, r"\ensuremath{<}0.001"), (1.0, "1.000"), (None, NA),
    (math.nan, NA),
])
def test_pval(x, out):
    assert nb.pval(x) == out


@pytest.mark.parametrize("x, out", [
    (33776, "33{,}776"), (7184, "7{,}184"), (999, "999"), (1234567, "1{,}234{,}567"),
    (2345.5, "2{,}345.5"), (23.0, "23"), (-1200, r"\ensuremath{-}1{,}200"), (None, NA),
])
def test_count(x, out):
    assert nb.count(x) == out


def test_ci():
    assert nb.ci(0.1, 0.25, nb.pct) == "[10.0, 25.0]"
    assert nb.ci(None, 0.25, nb.pct) == NA
    assert nb.ci(0.8, math.inf, nb.ratio) == r"[0.80, \ensuremath{\infty}]"


def test_tex_text_escapes_specials_and_unicode():
    assert nb.tex_text("arms holding: disconfirm_cost, margin") == \
        r"arms holding: disconfirm\_cost, margin"
    assert nb.tex_text("50% & ≥ 1") == r"50\% \& $\geq$ 1"
