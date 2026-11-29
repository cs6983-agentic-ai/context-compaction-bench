# Why five of six hypotheses are inconclusive (2026-11-28)

**Question.** The final A4 analysis (seeds 1–3, 4,810 episodes, `results/final-2026-11-28/analysis-primary/`) ended with:

- H2 disconfirmed;
- H1a, H1b, H3a, H3b and H4 inconclusive.

The A2-kept sensitivity gives the same verdicts. What is the gap, and what can be done about it?

**Method.**

- Five parallel read-only reviews looked at power, decision rules versus code, treatment exposure, the cost arms, and the documentary record.
- The main thread then re-checked the load-bearing numbers from the raw `eval/episodes.csv` files, with exclusions applied:
  - the domain split;
  - success by policy;
  - seed flip rates;
  - max-steps rates.
- Nothing was changed. Ticket: fp4-8s2.
- Scratch scripts are in this session's scratchpad (`power/`, `rules/`, `exposure/`, `cost/`).

**Notation.**

- L0 means no compaction. L1–L4 are the compaction policies: L1 truncation, L2 masking, L3 summarization, L4 hybrid.
- r is the budget ratio.
- pp means percentage points.
- TPS means tokens per success.

## 1. Short answer

The pipeline is not the problem: the code applies PREREG §7 exactly, and an independent recomputation matches every number. The inconclusive verdicts have three separate causes:

1. **Two cost arms cannot pass by design (H1a, H4).** The observed cost ratios are 1.03 and 1.07. The thresholds are ≤ 0.75 and ≤ 0.90. These are point estimates 4–5 standard errors on the wrong side of the line, so more data cannot change them.
2. **Two hypotheses are true near-nulls (H1b, H3b).** The effects are 1–2 pp. The smallest effects the design can detect under Holm are 4–10 pp. More data would make the CIs narrower around zero; it would not produce a verdict.
3. **The real signal is in airline, and retail dilutes it about five-fold.**
   - Retail is 79% of the episodes.
   - In retail, compaction mostly removes the preload, and the agent simply fetches it again. Retail effects are 0–3 pp.
   - Airline effects are large: L0 minus the compacted policies is +23 pp; L3 − L2 is +8 to +15 pp.
   - On top of this, simulator randomness is the largest source of variance (57%). Two different policies disagree on a task about as often as one policy disagrees with itself on a re-run.

Of the five inconclusive verdicts, only two could plausibly be pushed to a decision by more seeds: H3a through B2, and H4 through κ. Both point toward **disconfirmed**, not supported.

## 2. What works

| Claim | Evidence | Status |
|---|---|---|
| The code implements every PREREG §7 rule | `analysis/study/hypotheses.py`: `_decide` :203-219, H1a :252-266, H4 :269-291, H2 :339-364; Holm `stats.py`:482 | verified, no mismatch |
| The numbers reproduce from raw data without the project's analysis code | Independent numpy/pandas script: A2 = 2.050 pp, CI [−3.20, 7.48]; B2 = −4.239 pp, Holm p = 0.105; ρ = 1.0304. Every check equals `hypotheses.json` | verified |
| The many "p = 1.0" values are not a bug | Holm capping. For example, A2 has raw p 0.434 × 4 → 1. The adjusted p is printed without saying it is adjusted (T9, `hypotheses.json` "numbers") | verified |
| The treatment reached the episodes | Compaction fired in 4,400 of 4,440 compacted-arm episodes, and before the first gold write in 93–98% of them. L0 exceeded the budget in 365 of 370 blocks | verified |
| No floor or ceiling effect | L0 success: airline 62.8%, retail 55.5%. Tasks always solved or always failed: 0 and 2 of 26 airline, 4 and 2 of 103 retail | verified |
| H2 is a real, decisive result | I = −2.7 pp, CI [−5.4, −0.2]; its upper bound is below 5 pp | verified |
| Airline shows clear harm from compaction | Success: L0 .628; L1 .274, L2 .265, L3 .415, L4 .321. Max-steps endings: L0 2.6%; compacted 21–38% | verified (main thread) |

## 3. Why each hypothesis did not resolve

| H | What the rule needs | What we got | Kind of failure | More data helps? |
|---|---|---|---|---|
| H1a | Margin arm (holds) **and** ρ = TPS(L2)/TPS(L3) ≤ 0.75 with CI upper bound < 1 | ρ = 1.03 [0.91, 1.18] | Cost arm on the wrong side by 4.8 SE | **No** |
| H1b | A7 Holm-significant | −1.5 pp [−5.8, 5.0]; MDE80 is about 10 pp | Near-null | No (≤ 5% power even with 10 seeds) |
| H3a | B1 and B2 both above 0 (supported), or either below 0 (disconfirmed), under Holm across 5 | B2 −4.2 pp [−7.7, −0.7], raw p 0.021, Holm p 0.105 | CI excludes 0, but Holm does not clear it. With seeds 1+2 alone it was disconfirmed; seed 3 moved it back | Maybe: about 60% power at 5 seeds, 81% at 10, **toward disconfirmed** |
| H3b | B3, B4 and B5 all above 0 | +1.1 / +0.8 / −0.9 pp; all \|z\| < 1 | Near-null, mixed signs | No |
| H4 | Margin arm (holds) **and** ρ₄ ≤ 0.90; or κ's CI lower bound > 1 disconfirms | ρ₄ = 1.07 [1.00, 1.17]; κ = 1.06 [0.976, 1.15] | Cost arm 4.2 SE wrong side; κ just short of the disconfirm line | κ only: about 40% power at 5 seeds, 53% at 10, **toward disconfirmed** |

The power figures assume the observed effect is the true one. That is optimistic (winner's curse), so they are upper bounds.

## 4. Root causes

### 4.1 The cost thresholds came from coding agents and do not fit this setting

- FP2's "≥ 25% cheaper" (H1a) and "≥ 10% cheaper" (H4) transfer Lindenbauer et al. 2025 (coding agents, long tool observations). That paper itself warns the result may not hold when observations are short (`paper/fp2/related_work.md`:10; `lit-context-compaction.md`:20).
- In τ², every call re-sends a fixed prompt of about 5k tokens (system prompt plus tool schemas) that compaction never touches. That is 30% of L0's tokens, and 47% in airline. Only about 10% of the tokens sit above the trigger budget B.
- Compaction causes re-lookups: 0.12 per episode under L0 against 1.7–2.4 under compaction. Each extra call re-adds the 5k prompt and the current history. At r = 0.5, L2 saves 24.6k history tokens against L0 but pays 13.4k back in extra calls.
- **H1a compares L2 with L3, not with L0.**
  - The summarizer is only 13% of L3's tokens.
  - Even if the summarizer cost nothing, the best possible L2/L3 ratio at equal accuracy is about 1.10.
  - Reaching 0.75 would need about 36k summarizer tokens per episode and no accuracy gain for L3.
- **H4:** L4 calls the summarizer as often as L3 (1.85 vs 1.87 calls per episode), so it has no way to be 10% cheaper.
- **TPS is measured per success.** Any loss in accuracy also counts as cost, which hurts compaction most in airline.
- **Prompt caching** (T22, `cache_cost.json`) makes every compaction policy more expensive than L0. L0 hits the cache on 83.5% of prompt tokens; L3/L4 on about 65%. The only regime where compaction is clearly cheaper is retail L2 vs L0 at full price for cached tokens.
- `docs/DEVIATIONS.md`:152 says the broken prefix "only affects speed". That is out of date once cost is priced.
- No power or feasibility check was ever done on the cost arms. Under PREREG, the cost arms can support a hypothesis but have no path to disconfirm it (fp4-35k.19). So H1a and H4 can only end inconclusive or disconfirmed.

### 4.2 Retail is almost a null treatment

- B is the preload P plus about 0.5k tokens (median B − P: 489 in retail, 604 in airline).
- In retail, 93% of first compaction rounds remove only preload messages. Only 11% of fired retail episodes ever lose a non-preload message.
- 86% of high-information values were compacted before the decision, but 97% were back in view by then, because the agent re-fetched them.
- **Inferred:** retail compaction acts as a cheap re-fetch, not as a loss of information. Retail L0 − compacted is only +3.4 pp, CI [−0.5, 7.1].
- Airline is the opposite, a request-eviction regime (D63, fp4-35k.7):
  - 94% of fired episodes compact non-preload messages;
  - 16–28% of high-information leaves are out of view at the decision, against 1.2% under L0;
  - at r 0.3, 87% of L2 rounds fall back to truncation, and 38% leave no customer turn in view.
- Pooled estimate ≈ 0.21 × airline + 0.79 × retail. For example, A1 = 0.21 × 14.6 + 0.79 × 0.5 ≈ 3.5 pp, which matches T1. The domains point the same way; retail is simply close to 0.
- FP2 assumed compaction would fire after about 4 customer turns, and that about 32% of decisions would depend on unrecoverable context. In the run, compaction fires at the agent's 2nd call, and the dependence share is 2.8–3.9% (D63; direction review §1).

### 4.3 Simulator noise is the largest variance component

- Variance shares in success: task 37.8%, condition 0.3%, task × condition 1.6%, seed block 3.3%, residual (condition × seed) 57%.
- 35% (airline) and 48% (retail) of task × condition cells flip between success and failure across the 3 seeds. This was checked independently in the main thread.
- The first simulated customer message already differs across conditions in 64–69% of blocks (T27, D65). Conditions within a block share little noise, so the paired design gains little.
- The cause:
  - the simulator is the 9B agent model itself;
  - it samples untruncated at temperature 0.7 (D42, D45, D55);
  - FP2 planned a separate Qwen3-32B-FP8 simulator with top-p 0.8 / top-k 20 instead.
- In retail, two conditions disagree on a task no more often than one condition disagrees with itself across seeds (25–29% vs 32%).

### 4.4 The design was never powered

- FP2 asserted CIs of "±6–8 pp" with about 130 task clusters and set 10 pp margins from that. No derivation was shown.
- The promised simulation power analysis for H2 was dropped by the spec (PREREG §13 item 1).
- The task count cannot be increased: the study already uses every τ² airline and retail task with an effective gold write (`harness/episode.py`:69-76).
- Seeds help more than expected: within-task seed noise is 70–100% of the variance of the contrasts.
  - A2's SE: 2.79 now (3 seeds), 2.31 at 5 seeds, 1.86 at 10.
  - B2's SE: 1.80 now, 1.50 at 5, 1.22 at 10.

### 4.5 The family structure matters for H3a

- H3a's B1 and B2 share a Holm family with H3b's three contrasts.
- In a family of B1 and B2 alone, B2's adjusted p would be 0.042, and H3a would be disconfirmed.
- This is how PREREG §5.3 defines the family, so the verdict stands. It can be reported only as a labeled post-hoc sensitivity.

## 5. What can and cannot be fixed

**Cannot be fixed without breaking the pre-registration:**

- The confirmatory verdicts are final under A4. The stopping rule was fixed before seed 3 was seen.
- Adding seeds now to move H3a or H4 would be optional stopping. Changing thresholds or families after seeing the data would be a garden-of-forking-paths change. Either can only be reported as exploratory, beside the confirmatory verdicts.

**Options, ranked. You choose; nothing has been done.**

| # | Option | Cost | What it settles | Risk |
|---|---|---|---|---|
| 1 | **Reframe the paper around what the data show.** (a) The cost arms were not testable in this setting (§4.1), with the arithmetic. (b) Accuracy differences between policies are bounded: the margin arms hold, so best − worst < 10 pp everywhere. (c) The domain split is the main finding: compaction costs airline 23 pp, and retail is a re-fetch regime. (d) Simulator noise is the dominant variance. (e) H2 is disconfirmed. The per-domain and per-r reporting (A4, T19) already exist. | Writing only, about 1–2 days | Turns "inconclusive" into specific, defensible negative and boundary findings | None for integrity. Must not present per-domain results as confirmatory |
| 2 | **Small fixes to docs and presentation.** Label Holm-adjusted p values (T9, `hypotheses.json`). Update `DEVIATIONS.md`:152 on caching cost. Fix the paper's stale "no deviation entry records" sentence (D63 exists). Add the power history (H2 found well powered after the fact; seed 3 added for H1a/H1b). Draw the 13.4% not-in-view implication. | A few hours | Removes points a grader could catch | None |
| 3 | **Exploratory follow-up aimed at the causes**, labeled exploratory or with an A5 amendment written before running. Choices: (a) airline-only, where the signal is; (b) a fixed or replayed simulator to remove the 57% residual (FP2's planned separate simulator); (c) the kept-token tier, fp4-35k.39: K ∈ {1k, 2k, 4k, 8k}, 1,677 episodes, about 3.5 SU, about 2 h on one GH200, to separate tokens from domain. | One or more 2-h ghx4-interactive jobs each; feasible before Dec 7 only if started by about Dec 2 | Tests *why* policies differ. It cannot change the confirmatory verdicts | Time; an interactive session must be available; scope creep before the deadline |
| 4 | **More seeds on the same design (4–10)** | About 1 job per seed | At best moves H3a (≤ 81% power at 10 seeds) and H4-κ (≤ 53%) toward disconfirmed, as exploratory only | Optional stopping; poor value. H1a, H1b, H3b and H4-supported cannot move |
| 5 | **Report H3a with a family of B1 and B2 only, as post-hoc sensitivity** | Minutes | Shows that H3a's inconclusive verdict depends on the family | Must be clearly marked post hoc |

**Recommendation.** Do 1 and 2 for Dec 7. Consider 3(c) or 3(a) only if a session can start by about Dec 2, and only with the amendment written first. Skip 4.

## 6. Caveats

- Power numbers assume the observed effect is true, so they are optimistic.
- The ~5k fixed prompt is the median of prompt − view − summary tokens, measured by the cost review. The main thread did not re-derive it.
- The "not in view" failure label is inflated, because a missing write is timed at the last call (T18). About half of airline's not-in-view failures are task × seeds that L0 also fails.
- The dependence subset (T16) is selected on L0's own outcome, and its CIs are wide (90–180 episodes).
- The airline-only figures rest on 26 tasks.
