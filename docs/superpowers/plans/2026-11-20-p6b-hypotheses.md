# P6b: Hypothesis verdicts and the assay-sensitivity precondition (`analysis/study/hypotheses.py`) — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:test-driven-development. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** the rest of ticket `fp4-i6k.1` (spec §6.11 "Verdicts"):
- one pure function per hypothesis (H1a, H1b, H2, H3a, H3b, H4) and one for the precondition (PREREG §6), each returning *supported / disconfirmed / partial / inconclusive* with a reason string and the truth value of every arm;
- one orchestrating function that, from the per-episode table and W, computes every contrast the rules read (via `stats.py`), applies Holm per family, and returns all verdicts;
- table-driven tests that hit every branch of every rule.

**PREREG status.** `analysis/study/PREREG.draft.md` is an **unapproved draft** (commit 13e2c73). Every threshold, α, comparison set and tie-break lives in one frozen dataclass `Rules`, whose defaults are the draft's recommended values (each field commented with its PREREG § and U-number). Every verdict function takes `rules: Rules = DEFAULT_RULES`. When `PREREG.md` is approved, only `DEFAULT_RULES` (and its tests) should need to change.

**Architecture.**
- `Est(point, lo, hi, p=None, p_raw=None)`: a contrast as the rules see it. `p` is the p-value the rule reads: Holm-adjusted for contrasts in a family (A, RQ3), `None` for CI-only quantities (simple effects of H2, cost ratios, Π1, Π2). `Est.from_boot(boot, p=…)` builds one from a `stats.Boot`.
- `Verdict` (str enum), `Result(name, verdict, reason, arms)`, `Precondition(met, reason, arms)`.
- Helpers: `sig_above(e)` = CI lower bound > 0 **and** p < α (PREREG §4.2 "CI above 0" in a Holm family); `sig_below(e)` likewise; a family contrast with `p=None` raises (a caller cannot silently skip Holm). `_decide` applies §7.0 precedence (untestable → precondition → not run → disconfirmed → supported → partial → inconclusive; U1 switch).
- Verdict functions take `Est` objects only (no data), so the tests are tables of hand-written `Est` values.
- `holm_family({name: p | None})`: Holm over a family; a contrast not run counts as p = 1, so the family size never shrinks.
- `evaluate(df, W, rules, cols, untestable=False) -> Evaluation(precondition, results, contrasts, seeds)`. Each contrast uses the seeds in which all its conditions are complete (`stats.complete_seeds`, U15); no complete seed → contrast *not run* → hypothesis inconclusive ("not run", PREREG §9.4). Other `PairingError`s propagate (data bugs must not become "inconclusive").

**Inputs `evaluate` reads** (column names in a `Columns` dataclass): `accuracy`, `success`, `tokens`, `n_missing`, `n_gold`, `confused`, `wrong_rec`, `n_rec`, `wrong_dia`, `n_dia`, `n_pressure` (gold-write decisions under pressure).

**Tech stack:** Python 3.12, numpy, pandas, pytest; `analysis/study/stats.py` unchanged.

**Spec:** spec §6.11; PREREG draft §2, §4.2–§4.6, §5, §6, §7, §9.4, §13.

**Out of scope:** CSV loading / `__main__`, figures (P6c), `hypotheses.json` writer, edits to PREREG, stats.py, DEVIATIONS.

All commands run from `/Users/kushalkrishnappa/Playground/context-compaction-bench/.claude/worktrees/p6b`.

---

## Execution order

| # | Task | Depends on |
|---|---|---|
| 1 | Skeleton: `Rules`, `Est`, `Verdict`, `Result`, `Precondition`, `sig_above/below`, `_decide`, `holm_family` | — |
| 2 | `precondition` (Π1, Π2) | 1 |
| 3 | `h1a`, `h4` (gated, margin + cost arms) | 1, 2 |
| 4 | `h1b`, `h3a`, `h3b` | 1 |
| 5 | `h2` | 1 |
| 6 | `evaluate` on synthetic data with planted effects; G3 seed restriction; dropped cell → not run | 1–5 |

Each task: write the failing test, run it and see it fail, implement, run `uv run pytest -q` (whole suite green), commit.

### Task 1: skeleton
- [x] Tests: `DEFAULT_RULES` values equal the draft's (one assertion per field); `Rules` is frozen; `sig_above` needs lo > 0 and p < α (strict), raises on `p=None`; NaN never passes; `holm_family` matches `stats.holm` and fills `None` with 1; `_decide` precedence table incl. `disconfirmed_wins=False`.
- [x] Commit `hypotheses: Rules, Est and the common verdict machinery`.

### Task 2: precondition
- [x] Table: Π1 point ≥ 10 pp & lo > 0, Π2 point ≥ 25% → met; each arm failing alone (incl. boundary values 0.10 / 0.25 met, lo = 0 not met, NaN); missing input → not met ("not run").
- [x] Commit.

### Task 3: H1a and H4
- [x] Tables: untestable; precondition failed (even when disconfirm arm holds); not run; disconfirmed; supported; margin fails (CI hi, Holm p); cost fails (point, CI hi); both disconfirm and support hold → disconfirmed (U1), and supported with `disconfirmed_wins=False`. H4 adds disconfirm (b) κ lo > 1, and the U7 strict variant.
- [x] Commit.

### Task 4: H1b, H3a, H3b
- [x] Tables: every row of PREREG §7.2, §7.4, §7.5, including "CI above 0 but Holm p ≥ α" → not significant; H3a one above one below → disconfirmed; H3b rival set must equal `rules.h3b_rivals`.
- [x] Commit.

### Task 5: H2
- [x] Table: disconfirm (a) I hi < 5 pp; disconfirm (b) simple effects significant on opposite sides; supported; partial (5–10 pp band; I ≥ 10 pp with one simple effect < 10 pp; CI touching 0); inconclusive.
- [x] Commit.

### Task 6: `evaluate`
- [x] Synthetic 2-domain dataset, 2 seeds, n_boot 300: scenario "for" (planted: L1@0.3 −30 pp, L3 ≈ L2, cheaper masking and hybrid, stratum crossover, more missing for L1/L3, more confusion for L3, Π2 = 50%) → precondition met, every hypothesis supported. Scenario "against" → H1a/H4 inconclusive (precondition), H1b/H2/H3a/H3b disconfirmed. Contrast values agree with direct `stats` calls; Holm p ≥ raw p. G3 (seed 2 only L0, L2@0.5, L3@0.5) → A2 uses seeds (1, 2), A7 seed (1,). Dropping L1@0.7 → H1b and H4 inconclusive "not run", H1a still decided. `untestable=True` → H1a/H4 inconclusive "untestable".
- [x] Commit.

## Readings chosen where the draft is ambiguous (most conservative)

Listed in the module docstring and in the final report; PREREG must confirm or change them.

1. Holm "adjusted p < α" is strict (§4.2); `stats.holm_reject` uses ≤.
2. NaN in any arm (e.g. a cost ratio with inf/inf replicates) makes the arm false.
3. A contrast not run counts as p = 1 in its Holm family (family size fixed); a hypothesis missing any input is inconclusive ("not run").
4. A precondition input not run means the precondition is not met. Π2 pools all L1–L4 cells, so any §9.4 cut of an L1/L4 r = 0.7 cell makes H1a and H4 inconclusive.
5. Precedence: untestable → precondition → not run → disconfirmed → supported → partial (§7.0), so a failed precondition beats a disconfirmation of H1a/H4.
6. "CI below 0" needs Holm-significance too, also in disconfirmation arms (§4.2). H2 simple effects, cost ratios, Π1 are CI-only.
7. H4 disconfirmation (b) (κ > 1) can coexist with "supported" when best ≠ L2 → disconfirmed (U1). H3a with one difference above 0 and one below → disconfirmed.
8. Each contrast uses the seeds in which all of its own conditions are complete (U15); H4's set is every L1–L4 r-pooled condition.

## What PREREG still has to pin (found during implementation)

1. Items 3–5 and 7 above: confirm, or say otherwise (e.g. pool Π2 over the cells that ran; shrink Holm families).
2. **Bootstrap floor.** The smallest two-sided p is 2/(B+1); Holm over 9 can only reject if B ≥ 360. B = 2000 is fine; PREREG should forbid smaller B for verdicts.
3. **`n_pressure` per episode.** Π2 needs a per-episode count of gold-write decisions under pressure (PREREG §3 definition); nothing produces it yet (P5 evaluation).
