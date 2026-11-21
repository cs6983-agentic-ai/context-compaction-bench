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
from pathlib import Path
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
    specs = [(f"A{k}", True, f"A{k}: Acc(L3) - Acc(L2) at r = {r}, pp")
             for k, r in enumerate(R.rs, start=1)]
    specs += [(f"A{k}", True, f"A{k}: best - worst accuracy over L1-L4 at r = {r}, pp")
              for k, r in enumerate(R.rs, start=4)]
    specs += [("A7", True, f"A7: gap G({lo}) - G({hi}), pp"),
              ("A8", True, "A8: Acc(L4) - Acc(best single), r-pooled, pp"),
              ("A9", True, "A9: H2 interaction I, leaf error by L0-run stratum, pp"),
              ("E1", True, f"E1: H1a margin test; point/CI of A{R.rs.index(R.h1a_r) + 1}, "
                           "P = one-sided margin p (Holm over E1, E2), pp"),
              ("E2", True, "E2: H4 margin test; point/CI of S, P = one-sided margin p "
                           "(Holm over E1, E2), pp"),
              ("B1", True, "B1: share missing L1 - L2, r-pooled, pp"),
              ("B2", True, "B2: share missing L3 - L2, r-pooled, pp")]
    specs += [(f"B{3 + i}", True, f"B{3 + i}: confusion rate L3 - {rv}, r-pooled, pp")
              for i, rv in enumerate(R.h3b_rivals)]
    specs += [("S", True, "S: shortfall Acc(best single) - Acc(L4) (= -A8), P = A8's, pp"),
              ("I", True, "I: H2 interaction (= A9), pp"),
              ("e_rec", False, "e_rec: Err_rec(L2) - Err_rec(L3), r-pooled, pp"),
              ("e_dia", False, "e_dia: Err_dia(L3) - Err_dia(L2), r-pooled, pp"),
              ("rho", False, f"rho: TPS(L2) / TPS(L3) at r = {R.h1a_r}, ratio"),
              ("rho4", False, "rho4: TPS(L4) / TPS(best single), r-pooled, ratio"),
              ("kappa", False, "kappa: TPS(L4) / TPS(L2), r-pooled, ratio"),
              ("pi1", False, f"pi1: Acc(L0) - Acc(L1 at r = {R.pi1_r}), pp"),
              ("pi2", False, "pi2: share of gold-write decisions under pressure, L1-L4, "
                             "r-pooled, %")]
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
    _add(out, "PreconditionMet", NA if pre is None else ("met" if pre.met else "not met"),
         "assay-sensitivity precondition (PREREG 6): met / not met", sec)
    _add(out, "PreconditionReason", NA if pre is None else tex_text(pre.reason),
         "precondition reason", sec)
    for h in HYPOTHESES:
        res = None if ev is None else ev.results.get(h)
        _add(out, macro_name(h, "Verdict"), NA if res is None else res.verdict.value,
             f"{h} verdict", sec)
        _add(out, macro_name(h, "Reason"), NA if res is None else tex_text(res.reason),
             f"{h} verdict reason", sec)

    for key, tested, doc in specs:
        e = None if ev is None else ev.contrasts.get(key)
        fmt = ratio if key in RATIOS else pct
        _add(out, macro_name(key, "Point"), NA if e is None else fmt(e.point), doc, sec)
        _add(out, macro_name(key, "CI"), NA if e is None else ci(e.lo, e.hi, fmt),
             f"{key}: 95% CI [lo, hi]", sec)
        _add(out, macro_name(key, "Lo"), NA if e is None else fmt(e.lo), f"{key}: CI low", sec)
        _add(out, macro_name(key, "Hi"), NA if e is None else fmt(e.hi), f"{key}: CI high",
             sec)
        if tested:
            _add(out, macro_name(key, "P"), NA if e is None else pval(e.p),
                 f"{key}: adjusted p (Holm in its family; margin p for E1, E2)", sec)
            _add(out, macro_name(key, "PRaw"), NA if e is None else pval(e.p_raw),
                 f"{key}: unadjusted p", sec)
        seeds = None if (ev is None or e is None) else ev.seeds.get(key)
        _add(out, macro_name(key, "Seeds"),
             NA if not seeds else ", ".join(str(s) for s in seeds), f"{key}: seeds used", sec)
        _add(out, macro_name(key, "NSeeds"), NA if not seeds else str(len(seeds)),
             f"{key}: number of seeds used", sec)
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
