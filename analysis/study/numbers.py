"""numbers.tex: every number the paper quotes, as a LaTeX macro (spec §1, §6.11; fp4-i6k.5).

The paper is written outside this repo and never holds a hand-typed result: it does
\\input{numbers.tex} and writes \\AOnePoint, \\HOneAVerdict, \\QwenThreeEightBMedianBRetail, ...

Sources
  results  an hypotheses.Evaluation (verdicts, precondition, every contrast's Est and seeds);
           None → every result macro is \\NA, so the paper always compiles.
  design   committed artefacts, no run needed: budgets/<model>.json, results/replay/<model>.json,
           preflight/<model>.json, and the PREREG thresholds in hypotheses.DEFAULT_RULES.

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

import math
import re
from typing import NamedTuple

NA = r"\NA"
MINUS = r"\ensuremath{-}"
INF = r"\ensuremath{\infty}"

_DIGITS = ("Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine")
_TOKEN = re.compile(r"[A-Za-z]+|\d|\.")
_VALID = re.compile(r"^[A-Za-z]+$")


class Macro(NamedTuple):
    value: str
    doc: str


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
