"""The results PDF (interim while planned seeds are pending): figures P1–P6 plus short bullets.

Built from the facts present.make_all returns and the P*.png it writes, so every number and
claim regenerates with the data: a sentence that states a claim
is written only when the same kind of rule as the figure titles finds the data support it.
The title, a cover line and the key findings follow the PREREG §8.4 framing (facts["framing"]):
below the threshold the report leads with what recovering compacted state costs and presents H2
as the test of lost memory (fp4-35k.5).
Layout follows the interim report sent on 2026-11-25: landscape letter, one figure per page,
bullets only. Output is deterministic (reportlab invariant mode). Helvetica only, so text is
passed through ascii_safe.
"""

from __future__ import annotations

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import landscape, letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib.utils import ImageReader
from reportlab.platypus import (BaseDocTemplate, Frame, Image, ListFlowable, ListItem,
                                PageBreak, PageTemplate, Paragraph, Spacer, Table, TableStyle)

from analysis.study import hypotheses as hy
from analysis.study import present as pr
from analysis.study import secondary as sec

POLICIES = pr.POLICIES
MODEL = "the agent model"   # fallback; the name comes from run.json (facts["model"])
HYPOTHESES = ("H1a", "H1b", "H2", "H3a", "H3b", "H4")
PREDICTED = {   # PREREG §2, in plain words
    "H1a": "Masking about as accurate as summarization, and at least 25% cheaper",
    "H1b": "Policies differ more at 30% kept than at 70%",
    "H2": "Masking loses database facts; summarization loses what the customer said",
    "H3a": "Truncation and summarization forget more actions than masking",
    "H3b": "Summarization mixes up the customer's records most",
    "H4": "Hybrid within 10 points of the best policy, and at least 10% cheaper",
}
FIGURE_PAGES = ("P1_loss_vs_full", "P2_cost_map", "P3_loss_by_r", "P4_failure_mix")
FILES = {**{n[:2]: n for n in FIGURE_PAGES}, "P5": "P5_hypotheses", "P6": "P6_h2_crossover"}
SECTIONS = {"P1": "Accuracy vs full history", "P2": "Cost per solved task",
            "P3": "How much memory is kept", "P4": "What went wrong", "P5": "Hypotheses",
            "P6": "H2 in detail"}   # page headings; the figure's own title states the finding
_ASCII = {"−": "-", "≥": ">=", "≤": "<=", "→": "->", "←": "<-", "↑": "^", "✓": "", "✗": "",
          "◐": "", "τ": "tau", "Δ": "delta", "’": "'", "‘": "'", "“": '"', "”": '"'}

PAGE = landscape(letter)
M = 0.55 * inch
W = PAGE[0] - 2 * M
INK, MUTED = colors.HexColor("#1d1d1f"), colors.HexColor("#666666")
H1 = ParagraphStyle("h1", fontName="Helvetica-Bold", fontSize=22, leading=27, textColor=INK,
                    spaceAfter=4)
H2 = ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=17, leading=21, textColor=INK,
                    spaceAfter=8)
SUB = ParagraphStyle("sub", fontName="Helvetica", fontSize=12, leading=16, textColor=MUTED,
                     spaceAfter=14)
LAB = ParagraphStyle("lab", fontName="Helvetica-Bold", fontSize=12.5, leading=16, textColor=INK,
                     spaceBefore=6, spaceAfter=4)
FRAMING = ParagraphStyle("framing", fontName="Helvetica", fontSize=11, leading=14.5,
                         textColor=INK, spaceAfter=4)
BUL = ParagraphStyle("bul", fontName="Helvetica", fontSize=12, leading=16, textColor=INK)
CELL = ParagraphStyle("cell", fontName="Helvetica", fontSize=10, leading=12.5, textColor=INK)
CELLB = ParagraphStyle("cellb", parent=CELL, fontName="Helvetica-Bold")


def ascii_safe(s: str) -> str:
    """Text the built-in Helvetica can show (WinAnsi): minus, ≥, arrows … spelled in ASCII."""
    return "".join(_ASCII.get(ch, ch) for ch in str(s))


def _pending(f) -> list[int]:
    """Planned seeds not analysed yet; a seed excluded as incomplete is not pending."""
    gone = set(f.get("dropped_seeds") or ())
    return [s for s in f["planned_seeds"] if s not in f["seeds"] and s not in gone]


def _model(f) -> str:
    return f.get("model") or MODEL


# Facts are strict JSON: an infinite or undefined number is null. A null bound is unbounded
# (never "clear"); a null point is NaN (fails every comparison).
def _num(x, default=float("nan")) -> float:
    return default if x is None else float(x)


def _lo(e) -> float:
    return _num(e.get("lo"), float("-inf"))


def _hi(e) -> float:
    return _num(e.get("hi"), float("inf"))


def _pts(d: dict) -> list[float]:
    return [_num(d[p]["point"] if isinstance(d[p], dict) else d[p]) for p in POLICIES if p in d]


def _finite(xs) -> list[float]:
    return [x for x in xs if x == x and abs(x) != float("inf")]


def _name(p):
    return pr.SHORT[p].lower()


def _list(changes: dict) -> str:
    def fmt(x):
        x = _num(x)
        return f"{x * 100:+.1f}" if _finite([x]) else "n/a"
    return ", ".join(f"{_name(p)} {fmt(changes[p]['point'])}" for p in POLICIES
                     if p in changes) + " points"


# --- PREREG §8.4 framing (fp4-35k.5) ----------------------------------------------------------
# §8 item 4 [U12]: below the threshold the study is reported as the cost of recovering compacted
# state, not lost memory. The title, the cover's framing line, the key findings and the H2 page
# heading follow facts["framing"] (present.framing_facts); without it the wording is neutral.

RECOVERY, MEMORY = sec.FRAMING[True], sec.FRAMING[False]
TITLES = {RECOVERY: "The cost of recovering compacted state in LLM agents",
          MEMORY: "Lost memory under context compaction in LLM agents",
          None: "Context compaction for LLM agents"}
H2_TEST = ("Lost-memory test (H2: masking loses database facts, summarization loses what the "
           "customer said)")


def framing(f) -> str | None:
    """The §8.4 framing (RECOVERY or MEMORY), or None when undetermined or absent."""
    x = (f.get("framing") or {}).get("framing")
    return x if x in (RECOVERY, MEMORY) else None


def framing_line(f) -> str:
    """The cover line: which framing §8.4 chose and why (share, range, threshold)."""
    fr, which = f.get("framing") or {}, framing(f)
    if which is None or fr.get("share") is None:
        return ("Framing (PREREG §8.4): the share of needed values last seen more than 4k tokens "
                "before the write could not be computed for this run, so no framing is chosen "
                "and the wording is neutral")
    thr = _num(fr.get("threshold"), sec.DEPENDENCE_SHARE_MIN) * 100
    rng = (f" [{_num(fr['lo']) * 100:.1f}, {_num(fr['hi']) * 100:.1f}]"
           if fr.get("lo") is not None and fr.get("hi") is not None else "")
    head = (f"Framing set by PREREG §8.4: in full-history runs {_num(fr['share']) * 100:.1f}%"
            f"{rng} of the high-information values the required writes used were last seen "
            f"more than 4k tokens before the write, ")
    if which == RECOVERY:
        return head + (f"below the {thr:g}% threshold (the rule reads the point estimate), so "
                       f"this report presents the study as <b>the {RECOVERY}</b>, not as lost memory")
    return head + (f"at or above the {thr:g}% threshold (the rule reads the point estimate), so "
                   f"this report presents the study as one about <b>{MEMORY}</b>")


def _level(f, key):
    """(L0 point, L1-L4 point) of a recovery measure, or None if either is missing."""
    rows = (f.get("recovery") or {}).get(key) or {}
    a, b = (_num((rows.get(k) or {}).get("point")) for k in ("L0", "L1-L4"))
    return (a, b) if _finite([a, b]) == [a, b] else None


def recovery_findings(f) -> list[str]:
    """Recovery cost measures in the facts, as levels (descriptive; no claim of a difference)."""
    out = []
    rel, hid = _level(f, "relookups"), _level(f, "relookups_prev_hidden")
    if rel:
        out.append(f"Recovery cost (descriptive): <b>{rel[1]:.2f} re-lookups per episode</b> "
                   f"under the four policies vs {rel[0]:.2f} with full history"
                   + (f"; {hid[1]:.2f} of them re-read a result compaction had hidden"
                      if hid else ""))
    calls = _level(f, "calls")
    if calls:
        out.append(f"Recovery cost (descriptive): <b>{calls[1]:.1f} agent calls per episode</b> "
                   f"under the four policies vs {calls[0]:.1f} with full history")
    tps = f.get("tps") or {}
    pol, l0 = _finite(_num(tps.get(p)) / 1e3 for p in POLICIES), _num(tps.get("L0"))
    if pol and _finite([l0]):
        span = f"{min(pol):.0f}k" if round(min(pol)) == round(max(pol)) \
            else f"{min(pol):.0f}k to {max(pol):.0f}k"
        out.append(f"Recovery cost: tokens per solved task {l0 / 1e3:.0f}k with full history vs "
                   f"{span} under the four policies")
    return out


def _h2_test(f) -> list[str]:
    v = (f.get("verdicts") or {}).get("H2")
    if not v:
        return []
    word = dict(pr._COUNT_ORDER).get(v, "not yet decided")
    return [f"{H2_TEST}: " + (word if v == "inconclusive" else f"<b>{word}</b>")]


# --- cover -------------------------------------------------------------------------------------

def _loss_finding(f) -> str:
    loss = f["loss"]
    pts = _pts(loss)
    clear = all(_hi(loss[p]) < 0 for p in loss) and len(_finite(pts)) == len(pts)
    if clear:
        small, big = round(-max(pts) * 100), round(-min(pts) * 100)
        span = f"{small} points" if small == big else f"{small} to {big} points"
        return (f"Exploratory: every policy loses <b>{span}</b> of accuracy compared with "
                f"full history (unadjusted 95% ranges)")
    return f"Exploratory: change in accuracy vs full history: {_list(loss)}"


def _tokens_finding(f) -> list[str]:
    tps = f["tps_diff"]
    cheaper = [p for p in POLICIES if p in tps and _hi(tps[p]) < 0]
    if cheaper:
        verb = "costs" if len(cheaper) == 1 else "cost"
        return [f"Exploratory: {pr._join(_name(p) for p in cheaper)} {verb} fewer tokens "
                f"per solved task than full history"]
    if all(x >= 0 for x in _pts(tps)):
        return ["Exploratory: shrinking memory <b>does not save tokens</b> per solved task"]
    return []


def key_findings(f) -> list[str]:
    """Cover bullets. Under the §8.4 recovery framing they lead with what recovery costs
    (re-lookups, agent calls, tokens per solved task), then accuracy, then H2 as the test of lost
    memory; otherwise accuracy first, as before."""
    if framing(f) == RECOVERY:
        out = [*recovery_findings(f), *_tokens_finding(f), _loss_finding(f), *_h2_test(f)]
    else:
        out = [_loss_finding(f), *_tokens_finding(f)]
    if f.get("verdicts"):
        v = f["verdicts"]
        parts = []
        for key, label in pr._COUNT_ORDER:
            hs = [h for h in HYPOTHESES if v.get(h) == key]
            if not hs:
                continue
            text = f"{pr._word(len(hs))} {label}"
            parts.append(text if key == "inconclusive" else f"<b>{text} ({', '.join(hs)})</b>")
        out.append("Hypotheses: " + ", ".join(parts))
    return out


def cover(f) -> dict:
    pending = _pending(f)
    rs = [f"{pr._pct(r)}" for r in f["rs"]]
    kept = rs[0] if len(rs) == 1 else ", ".join(rs[:-1]) + " or " + rs[-1]
    tasks = " + ".join(f"{n} {dom}" for dom, n in f["tasks"].items())
    dropped = list(f.get("dropped_seeds") or ())
    status = []
    if pending:
        verb = "it is" if len(pending) == 1 else "they are"
        head = f"Seed {pending[0]}" if len(pending) == 1 else f"Seeds {pr._join(pending)}"
        status.append(f"{head} still to come; ranges will narrow once {verb} in")
    if dropped:
        head = f"Seed {dropped[0]}" if len(dropped) == 1 else f"Seeds {pr._join(dropped)}"
        status.append(f"{head} excluded (incomplete): not every block ran, so no contrast uses "
                      f"it (amendment A2)")
    if not pending:
        status.append("All planned seeds are analysed" if not dropped
                      else "Every other planned seed is analysed")
    blocks = f.get("excluded_blocks") or {}
    if blocks:
        status.append("Excluded (task, seed) blocks, all conditions: " + ", ".join(
            f"{n} by rule {rule}" + (" (zero-call)" if rule == "A2" else "")
            for rule, n in sorted(blocks.items())))
    if f.get("a2_kept"):
        status.append(f"{f['a2_kept']} zero-call (A2) blocks kept in this sensitivity analysis")
    if f.get("a2_compare"):
        status.append(f["a2_compare"])
    status.append("All figures and numbers regenerate from code when seeds are added")
    return {
        "title": f"{TITLES[framing(f)]}: " + ("interim results" if pending else "results"),
        "framing": framing_line(f),
        "subtitle": f"{f['seed_note'].rstrip('.')} · {f['n_episodes']:,} conversations",
        "setup": [
            f"Agent: {_model(f)} as a customer-service agent on tau2-bench ({tasks} tasks)",
            "When the conversation outgrows its memory budget, one of four policies shrinks it: "
            "<b>truncation</b>, <b>masking</b>, <b>summarization</b>, <b>hybrid</b> "
            "(mask + summarize)",
            f"Each policy keeps {kept} of the budget; all are compared with keeping "
            f"<b>full history</b>",
            "Score: % of required database changes done exactly right",
            "Predictions and analysis rules were pre-registered (PREREG.md) before the sweep; "
            "amendments A1-A4 were made after data were seen and are reported with it",
        ],
        "findings": key_findings(f),
        "status": status,
    }


# --- figure pages ------------------------------------------------------------------------------

def _span(values, signed: bool) -> str:
    lo, hi = min(values) * 100, max(values) * 100
    return f"{lo:+.0f} to {hi:+.0f}" if signed else f"{lo:.0f} to {hi:.0f}"


def _p1(f):
    loss = f["loss"]
    n, clear = len(loss), sum(_hi(loss[p]) < 0 for p in loss)
    b = [f"Change vs full history ({f['l0_accuracy'] * 100:.1f}%): {_list(loss)}"]
    if clear == n:
        overlap = max(_lo(loss[p]) for p in loss) <= min(_hi(loss[p]) for p in loss)
        b.append(f"All {pr._word(n)} losses are clear (95% ranges exclude zero)"
                 + (f"; the {pr._word(n)} ranges overlap" if overlap else ""))
    else:
        b.append(f"{clear} of {n} losses are clear (95% range excludes zero)")
    return b


def _p2(f):
    tps, diff = f["tps"], f["tps_diff"]
    pol = _finite(_num(tps[p]) / 1e3 for p in POLICIES if p in tps)
    l0 = _num(tps.get("L0"))
    if pol and _finite([l0]):
        b = [f"Tokens per solved task: full history {l0 / 1e3:.0f}k; the {pr._word(len(pol))} "
             f"policies {min(pol):.0f}k to {max(pol):.0f}k"]
    else:
        b = ["Tokens per solved task: not defined for every condition (no solved task)"]
    cheaper = [p for p in POLICIES if p in diff and _hi(diff[p]) < 0]
    if all(x > 0 for x in _pts(diff)):
        unclear = [_name(p) for p in POLICIES if p in diff and _lo(diff[p]) < 0]
        b.append("Every policy uses more tokens per solved task than full history"
                 + (f" (not yet clear for {pr._join(unclear)})" if unclear else ""))
    elif cheaper:
        verb = "uses" if len(cheaper) == 1 else "use"
        b.append(f"{pr._cap(pr._join(_name(p) for p in cheaper))} {verb} fewer tokens per "
                 f"solved task than full history")
    else:
        b.append("No clear difference in tokens per solved task from full history")
    return b


def _p3(f):
    lo, hi = pr._pct(min(f["rs"])), pr._pct(max(f["rs"]))
    b = [("Every policy" if f["by_r_narrows"] else "Not every policy")
         + f" does better at {hi} kept than at {lo}"]
    rows = {f"{_name(r['policy'])} at {pr._pct(r['r'])}": r for r in f["by_r"]}
    close = [f"{lab} ({_num(rows[lab]['point']) * 100:+.1f} points; range includes zero)"
             for lab in f["by_r_close"] if lab in rows]
    b.append("Closest to full history: " + "; ".join(close) if close
             else "No setting comes close to full history (every range is below zero)")
    return b


def _p4(f):
    m, w = _pts(f["missing_diff"]), _pts(f["wrong_diff"])
    signed = not all(x > 0 for x in m + w)
    verb = "changes by" if signed else "grows by"
    b = [f'"Never done" {verb} {_span(m, signed)} points; "wrong details" by {_span(w, signed)}']
    correct = {}
    for r in f["mix"]:
        correct.setdefault(r["scope"], {})[r["policy"]] = r["correct"]
    drops = {d: c["L0"] - sum(c[p] for p in POLICIES if p in c) / len([p for p in POLICIES
                                                                      if p in c])
             for d, c in correct.items() if "L0" in c}
    if drops:
        dom = max(drops, key=drops.get)
        c = correct[dom]
        vals = [c[p] * 100 for p in POLICIES if p in c]
        rng = f"{min(vals):.0f}-{max(vals):.0f}%"
        if all(v < c["L0"] * 100 for v in vals):
            text = f"done right falls from {c['L0'] * 100:.0f}% to {rng}"
        else:
            text = f"done right {c['L0'] * 100:.0f}% with full history vs {rng}"
        b.append(f"{dom.capitalize()} is hit hardest: {text}" if len(drops) > 1
                 else pr._cap(text))
    return b


def _p6(f, rules=hy.DEFAULT_RULES):
    st = {(r["policy"], r["stratum"]): _num(r["point"]) for r in f["h2"]["strata"]}
    m = [st.get(("L2", s), float("nan")) for s in ("dialogue", "record-only")]
    s_ = [st.get(("L3", s), float("nan")) for s in ("dialogue", "record-only")]
    if len(_finite(m + s_)) < 4:
        found = "Found: not every stratum has data yet"
    elif all(a > b for a, b in zip(m, s_)):
        found = "Found: masking errs more on <b>both</b> kinds of fact"
    elif all(b > a for a, b in zip(m, s_)):
        found = "Found: summarization errs more on <b>both</b> kinds of fact"
    else:
        found = "Found: the two policies err on different kinds of fact"
    inter = _num(f["h2"]["I"]["point"])
    need = f"predicted {rules.h2_partial_min * 100:g}+"
    cross = f"Crossover {inter * 100:+.1f} points ({need})" if _finite([inter]) \
        else f"Crossover: not estimable yet ({need})"
    pend = _pending(f)
    tail = (f"; seed {pr._join(pend)} will narrow it" if pend else "")
    return ["Predicted: masking errs on facts only in the database; summarization errs on facts "
            "the customer said",
            found, cross,
            f'"Inconclusive" means the PREREG §7 rule (Holm-adjusted p, margin and cost arms, '
            f'precondition) did not decide{tail}']


EXPLORATORY_BULLET = ("Exploratory (PREREG §12): vs full history with unadjusted 95% ranges; "
                      "no verdict rests on it")


def page_bullets(f) -> dict:
    out = {k: [EXPLORATORY_BULLET, *b] for k, b in
           (("P1", _p1(f)), ("P2", _p2(f)), ("P3", _p3(f)), ("P4", _p4(f)))}
    if f.get("h2"):
        out["P6"] = _p6(f)
    return out


def _pp(c, k):
    x = (c.get(k) or {}).get("point")
    return None if x is None else x * 100


def _ratio_text(r, cheaper_than=""):
    if r is None:
        return ""
    pct = round(abs(r - 1) * 100)
    return f"{pct}% {'cheaper' if r < 1 else 'more expensive'}{cheaper_than}"


def hypothesis_table(f, rules=hy.DEFAULT_RULES) -> list[tuple]:
    """(hypothesis, predicted, found, verdict) per hypothesis, from the T1 contrasts."""
    c = f.get("contrasts", {})
    rho, rho4 = f["cost_ratios"].get("rho"), f["cost_ratios"].get("rho4")
    lo, hi = pr._pct(rules.h1b_r_lo), pr._pct(rules.h1b_r_hi)

    def nr(*keys):
        return any(_pp(c, k) is None for k in keys)

    found = {}
    a2 = _pp(c, "A2")
    found["H1a"] = "not run" if nr("A2") else (
        f"Summarization {abs(a2):.1f} points {'ahead' if a2 > 0 else 'behind'}"
        + (f"; masking {_ratio_text(rho)}" if rho is not None else ""))
    found["H1b"] = "not run" if nr("A7") else \
        f"Spread at {lo} minus at {hi}: {_pp(c, 'A7'):+.1f} points"
    found["H2"] = "not run" if nr("A9") else \
        f"Crossover {_pp(c, 'A9'):+.1f} points (needed {rules.h2_partial_min * 100:g}+)"
    found["H3a"] = "not run" if nr("B1", "B2") else \
        f"vs masking: truncation {_pp(c, 'B1'):+.1f}, summarization {_pp(c, 'B2'):+.1f} points"
    found["H3b"] = "not run" if nr("B3", "B4", "B5") else \
        (f"Summarization vs truncation {_pp(c, 'B3'):+.1f}, masking {_pp(c, 'B4'):+.1f}, "
         f"hybrid {_pp(c, 'B5'):+.1f} points")
    found["H4"] = "not run" if nr("A8") else (
        f"Hybrid {_pp(c, 'A8'):+.1f} points vs best single policy"
        + (f"; {_ratio_text(rho4)}" if rho4 is not None else ""))
    v = f.get("verdicts", {})
    return [(h, PREDICTED[h], found[h], pr.VERDICT_MARK.get(v.get(h), ("", "Not decided"))[1])
            for h in HYPOTHESES]


def _pages(f, fig_dir=None) -> list[str]:
    """P-keys that get a page: a title in the facts (and, given fig_dir, a PNG there)."""
    return [k for k in SECTIONS if k in f["titles"]
            and (fig_dir is None or (Path(fig_dir) / f"{FILES[k]}.png").exists())]


def headings(f, fig_dir=None) -> list[str]:
    names = {**SECTIONS, **({"P6": "H2: the lost-memory test"} if framing(f) == RECOVERY else {})}
    return [f"{i}. {names[k]}" for i, k in enumerate(_pages(f, fig_dir), 1)]


SECONDARY = "Secondary analyses (PREREG §8)"
SECONDARY_BULLETS = (
    "Pre-registered secondary and sensitivity analyses (PREREG §8 items 1, 2, 4, 5): "
    "no verdict rests on them; p-values are unadjusted",
    "H2 rows: e_rec = masking minus summarization error on record-only facts, e_dia = "
    "summarization minus masking on dialogue facts, I = their mean (PREREG §7.3); matched-only "
    "drops the facts of writes never made, own-trace labels each fact from the policy's own run",
    "Dependence subset: writes with a fact last seen more than 4k tokens earlier in the full-"
    "history run; all tasks here, per domain and per r in tables T14-T16",
)
SECONDARY_HEAD = ("Analysis", "Statistic", "Estimate", "95% range", "Seeds")


def secondary_page(f) -> tuple[str, list[str], list[list[str]]] | None:
    """(heading text, bullets, table rows) of the PREREG §8 page, or None without its facts."""
    sec = f.get("secondary")
    if not sec or not sec.get("rows"):
        return None
    bullets = list(SECONDARY_BULLETS) + list(sec.get("bullets", []))   # A4 (fp4-35k.8)
    bullets += [f"Not run: {x}" for x in sec.get("skipped", [])]
    return SECONDARY, bullets, [list(map(str, r)) for r in sec["rows"]]


def all_text(f) -> list[str]:
    """Every string the PDF shows (for the font check)."""
    cv = cover(f)
    out = [cv["title"], cv["subtitle"], cv["framing"], *cv["setup"], *cv["findings"], *cv["status"],
           *f["titles"].values(), *headings(f), _footer_text(f)]
    for bullets in page_bullets(f).values():
        out += bullets
    if f.get("verdicts"):
        out += [x for row in hypothesis_table(f) for x in row]
    page = secondary_page(f)
    if page:
        out += [page[0], *page[1], *SECONDARY_HEAD, *(x for row in page[2] for x in row)]
    return out


# --- PDF ---------------------------------------------------------------------------------------

def _footer_text(f) -> str:
    kind = "interim results" if _pending(f) else "results"
    return f"Context compaction study - {kind} ({f['seed_note'].rstrip('.')}) - {_model(f)} on " \
           f"tau2-bench"


def _bullets(items):
    return ListFlowable([ListItem(Paragraph(ascii_safe(t), BUL), leftIndent=14, value="circle")
                         for t in items], bulletType="bullet", start="•", leftIndent=14,
                        bulletFontSize=10, spaceBefore=2)


def _fig(path: Path, max_h):
    w, h = ImageReader(str(path)).getSize()
    width, height = W, W * h / w
    if height > max_h:
        height, width = max_h, max_h * w / h
    im = Image(str(path), width=width, height=height)
    im.hAlign = "CENTER"
    return im


def build(pdf_path, fig_dir, facts) -> Path:
    """Write the PDF: cover, one page per P1–P4 figure, the hypothesis scorecard with its table
    (P5) and the H2 detail (P6) when those figures exist."""
    fig_dir, pdf_path = Path(fig_dir), Path(pdf_path)
    titles = facts["titles"]
    cv = cover(facts)
    story = [Paragraph(ascii_safe(cv["title"]), H1), Paragraph(ascii_safe(cv["subtitle"]), SUB),
             Paragraph(ascii_safe(cv["framing"]), FRAMING),
             Paragraph("Setup", LAB), _bullets(cv["setup"]),
             Paragraph("Key findings so far" if _pending(facts) else "Key findings", LAB),
             _bullets(cv["findings"]), Paragraph("Status", LAB), _bullets(cv["status"]),
             PageBreak()]
    bullets = page_bullets(facts)
    for key, heading in zip(_pages(facts, fig_dir), headings(facts, fig_dir)):
        png = fig_dir / f"{FILES[key]}.png"
        story.append(Paragraph(ascii_safe(heading), H2))
        if key == "P5":
            rows = [["", "We predicted", "We found", "Verdict"], *hypothesis_table(facts)]
            data = [[Paragraph(ascii_safe(c), CELLB if (i == 0 or j == 0) else CELL)
                     for j, c in enumerate(r)] for i, r in enumerate(rows)]
            for i in range(1, len(rows)):
                color = "#C0392B" if rows[i][3] == "Disconfirmed" else "#555555"
                data[i][3] = Paragraph(f'<font color="{color}"><b>{rows[i][3]}</b></font>', CELL)
            t = Table(data, colWidths=[0.55 * inch, 4.0 * inch, 3.55 * inch, 1.6 * inch])
            t.setStyle(TableStyle([
                ("LINEBELOW", (0, 0), (-1, -1), 0.4, colors.HexColor("#DDDDDD")),
                ("LINEBELOW", (0, 0), (-1, 0), 0.9, INK), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
            story += [_fig(png, 3.55 * inch), Spacer(1, 6), t]
        else:
            story += [_fig(png, 4.6 * inch if key == "P6" else 5.0 * inch), Spacer(1, 8),
                      _bullets(bullets[key])]
        story.append(PageBreak())
    page = secondary_page(facts)
    if page:
        heading, items, rows = page
        story += [Paragraph(ascii_safe(f"{len(_pages(facts, fig_dir)) + 1}. {heading}"), H2),
                  _bullets(items), Spacer(1, 8)]
        data = [[Paragraph(ascii_safe(c), CELLB) for c in SECONDARY_HEAD]]
        data += [[Paragraph(ascii_safe(c), CELL) for c in r] for r in rows]
        t = Table(data, colWidths=[2.3 * inch, 3.5 * inch, 1.0 * inch, 1.6 * inch, 0.9 * inch],
                  repeatRows=1)
        t.setStyle(TableStyle([
            ("LINEBELOW", (0, 0), (-1, -1), 0.4, colors.HexColor("#DDDDDD")),
            ("LINEBELOW", (0, 0), (-1, 0), 0.9, INK), ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]))
        story += [t, PageBreak()]
    if isinstance(story[-1], PageBreak):
        story.pop()
    footer = ascii_safe(_footer_text(facts))

    def on_page(c, doc):
        c.saveState()
        c.setFont("Helvetica", 8.5)
        c.setFillColor(MUTED)
        c.drawString(M, 0.32 * inch, footer)
        c.drawRightString(PAGE[0] - M, 0.32 * inch, f"{doc.page}")
        c.restoreState()

    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    doc = BaseDocTemplate(str(pdf_path), pagesize=PAGE, leftMargin=M, rightMargin=M,
                          topMargin=M, bottomMargin=0.6 * inch, invariant=1,
                          title=ascii_safe(cv["title"]), author="CS 6983 Group 3")
    doc.addPageTemplates([PageTemplate(frames=[Frame(M, 0.6 * inch, W, PAGE[1] - M - 0.6 * inch,
                                                     id="f")], onPage=on_page)])
    doc.build(story)
    return pdf_path
