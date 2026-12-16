# Pre-registration: context compaction study (FP4)

> **APPROVED 2026-11-20 by the user (Kushal Krishnappa); frozen before the pilot.** Ticket
> fp4-1ey.3. Drafted 2026-11-20 against commit `a79654a265bfa2ac5e3d7c040b073ba0a3c871ef`;
> frozen from `analysis/study/PREREG.draft.md` at the commit that adds this file. The user
> accepted every recommended value U1–U17 (U7: the FP2-literal rule) and every resolution in
> §13. No pilot or sweep outcome had been seen: only the offline replay (D8) and the local
> Ollama checkpoint, neither of which measures accuracy under compaction.
>
> **Freeze rule.** After the user approves this draft, it is copied to `analysis/study/PREREG.md`
> and committed **before the pilot runs** (spec §9.3: every numeric threshold is fixed before the
> pilot). From then on, `PREREG.md` is never edited. Any change is a dated, labelled amendment
> appended in §14, with its reason and with a statement of what data the authors had seen when
> they made it.
>
> Sources: method contract `paper/fp2/method.md` (cited "FP2 §x"), design spec
> `docs/superpowers/specs/2026-11-19-fp4-design.md` (cited "spec §x"), `docs/DEVIATIONS.md`
> (cited "D1–D12"). Where FP2 is explicit, this document follows it. It only fills gaps, and every
> gap it fills with a choice is tagged **[USER DECISION Un]** with a recommended value.

---

## Decisions (approved 2026-11-20; were "open decisions for the user")

Each item's recommended value, already written into the rules below, was approved as is.

| ID | Decision | Recommended value | § |
|---|---|---|---|
| U1 | Which verdict wins when "supported" and "disconfirmed" conditions both hold (H1a, H4) | **Disconfirmed wins** | 7.0 |
| U2 | Are the cost thresholds (H1a "≥25% fewer", H4 "≥10% fewer") point or CI criteria? | **Point estimate meets the threshold, and the 95% CI upper bound of the cost ratio is < 1** | 7.1, 7.6 |
| U3 | Scale of the H2 "interaction" | **I = mean of the two predicted-direction simple effects** (half the difference-in-differences) | 7.3 |
| U4 | H2 supported vs partial (the gap) | **Supported:** both simple effects ≥ 10 pp (point) with CIs above 0 and a Holm-significant I. **Partial:** I ≥ 5 pp (point), crossover signs, Holm-significant I, not supported. | 7.3 |
| U5 | H1b disconfirmation (FP2 gives none) | **CI of the gap difference entirely below 0** | 7.2 |
| U6 | H3a partial/disconfirm; H3b comparison set | H3a partial if exactly one difference is supported; disconfirmed if either is significantly below 0. H3b compares L3 with **L1, L2, L4** (L3 − L0 descriptive) | 7.4, 7.5 |
| U7 | H4 accuracy disconfirmation | **FP2 literal:** shortfall point > 10 pp and its CI excludes 0 (alternative: CI lower bound > 10 pp) | 7.6 |
| U8 | Membership of the 9 family-A contrasts; test for best − worst | The table in §5.1; best − worst tested with a **null-centred bootstrap range test** | 5.1 |
| U9 | Multiplicity for the two equivalence (margin) tests | **Holm across the H1a and H4 margin tests**, one-sided α = 0.025 | 5.2 |
| U10 | Under-pressure share threshold (assay sensitivity) | **≥ 25%** of gold-write decisions, L1–L4, r-pooled, point estimate | 6 |
| U11 | Request-before-first-fire gate threshold; lexicon acceptance; remedy | **≥ 0.80** on the pilot replay; lexicon accepted if hand-check **≥ 27/30**; remedy: raise the factor to 0.35 | 9.3 |
| U12 | "Agent nearly always re-fetches" framing rule (FP2 §2.7) | Dependence-subset share in sweep L0 **< 5%** of high-information leaves | 8.4 |
| U13 | Pilot crashes / overflow | Any `exception` termination or context overflow in the pilot **blocks the sweep until diagnosed** | 9.3 |
| U14 | Infrastructure retries | **3 attempts**, then the whole (task, seed) block is excluded from every condition | 11 |
| U15 | Seeds used when G3 restricts seed 2 | Each contrast uses **every seed in which all of its conditions are complete** | 4.6 |
| U16 | Domain pooling; "agent tokens" | **Episode-weighted** pooling (retail ≈ 80%); agent tokens = vLLM prompt + completion tokens of every agent and summarizer call, retries included, no cache discount | 3, 4.5 |
| U17 | Gold-defect exclusion procedure | §11 rule 3 (blind task-packet review, two people agree, applied to all conditions) | 11 |

**Pending input (not a decision):** request-lexicon hand-check
(`results/replay/qwen3.5-9b.handcheck.md`): **request-any __/30 hand-agreed** (user to fill).

---

## 1. What is fixed by this document

| Item | Value |
|---|---|
| Tasks | 26 airline + 103 retail (all with an effective gold write); 49 + 174 effective gold writes |
| Conditions | 13: L0, and L1–L4 × r ∈ {0.3, 0.5, 0.7} |
| Seeds | Sweep seeds 1 and 2. Pilot seed 0 (never used in the sweep). No third seed (spec §2). |
| Trigger budget | B = P + 0.25 · D_ref per task (FP2 §2.4), frozen in `budgets/<model-slug>.json` |
| Budgets files (sha256 at drafting) | `budgets/qwen3.5-9b.json` `21f45adfce3626f9b99d921faa0a91de90c9894558a4494f26f262b845271f22`; `budgets/qwen3-8b.json` `c77574c79c0f3d9255e8bbb0c175697a0046674bcc8a6f2a7f871ad38e4abb54`. The approved PREREG pins the hash of the file for the chosen model. |
| Request lexicon | `REQUEST_TERMS` in `harness/replay.py`, sha256 `d403a37489445804c953f680d4d49fd8a1bf74677a7a701e51d6fb8028094ca6` at drafting |
| Step cap | `max_steps = 44` (§10) |
| Summary cap | C = min(512, ⌊0.25 · r · B⌋) tokens (FP2 §2.3, spec §6.4) |
| Margins | 10 pp equivalence margins (FP2 §2.1) |
| Dependence subset | values last visible > 4,000 tokens before the write on the L0 run (FP2 §2.5) |
| Annotation agreement | κ ≥ 0.8 per category, else full hand-labelling of that category (FP2 §2.5) |
| Bootstrap | 2,000 replicates, seed 20261207 (§4) |
| α | 0.05 familywise per family, two-sided unless stated; 95% CIs |

The model is chosen by the decision tree in §9.1. Every rule below applies to whichever model the
tree selects.

## 2. Hypotheses (FP2 §2.1, verbatim)

- **H1a:** "at r = 0.5, summarization does not beat masking on gold-write accuracy by more than
  10 pp (supported if the upper 95% CI bound of summarization − masking is below 10 pp), while
  masking uses ≥25% fewer agent tokens per success. It is disconfirmed if summarization's
  advantage has a 95% CI that excludes 0; any other result is reported as inconclusive."
- **H1b:** "the gap between the best and worst policy is larger at r = 0.3 than at r = 0.7
  (supported only if the CI of the difference in gaps excludes 0)."
- **H2:** "a crossover. Masking raises errors on record-only values by ≥10 pp relative to
  summarization, and summarization raises errors on dialogue values by ≥10 pp relative to masking
  (disconfirmed if the interaction is <5 pp or both differences share a sign; an interaction
  between 5 and 10 pp with opposite signs is reported as a partial crossover)."
- **H3a:** "truncation and summarization each produce a larger share of *missing* writes than
  masking, because they remove or paraphrase the request itself (supported if both differences
  have 95% CIs above 0)."
- **H3b:** "summarization produces the highest rate of same-customer confusion, because a summary
  of several similar records blurs which value belongs to which (supported if its rate exceeds
  every other policy's with CIs above 0)."
- **H4:** "the hybrid's gold-write accuracy is within 10 pp of the best single policy's (upper CI
  bound of the shortfall below 10 pp), at ≥10% fewer agent tokens per success than that policy.
  It is disconfirmed if the hybrid trails by more than 10 pp with a CI excluding 0, or costs more
  per success than masking."

Policy names: L1 truncation, L2 masking, L3 summarization, L4 hybrid (mask-and-summarize), L0 full
history. "Single policies" are L1, L2, L3.

## 3. Metric definitions

All metrics are computed from traces by code (`harness/evaluation/`), with no LLM judge.

| Metric | Definition |
|---|---|
| **Per-episode gold-write accuracy** (primary) | (gold writes labelled *correct*) ÷ (effective gold writes of the task). *Wrong-argument* and *missing* count as 0. A condition's accuracy is the **mean over its episodes** of this per-episode value. |
| Gold-write labels | Hungarian matching per write tool (spec §6.10, FP2 §2.5): *correct*, *wrong-argument*, *missing*; unmatched agent writes are *extra*. Writes that returned an error are excluded from matching and logged. |
| **Task success** | τ² reward: DB match × COMMUNICATE checks (airline); DB match only (retail). Binary per episode. |
| **Agent tokens** [U16] | Sum, over every agent model call (including empty-reply retries) and every summarizer call, of vLLM `usage.prompt_tokens + usage.completion_tokens`. Prefix-cache hits are not discounted. |
| **Tokens per success (TPS)** | Σ agent tokens over the condition's episodes ÷ Σ successes over the same episodes (**ratio of sums**). If a bootstrap replicate has 0 successes, TPS = +∞ in that replicate. |
| **Share missing** (H3a) | Σ *missing* gold writes ÷ Σ effective gold writes, over the condition's episodes (ratio of sums). |
| **Confusion rate** (H3b) | Share of the condition's episodes with **at least one** same-customer confusion: a leaf confusion (a wrong value that belongs to another of the customer's records, via `CustomerIndex` on the initial DB) or a record confusion (a missing gold write paired with an extra write to another of the customer's records). |
| **Leaf error** (H2) | Each high-information leaf of each effective gold write is *wrong* if its write is matched and the normalized leaf differs from gold, or if its write is *missing* (primary). Matched-only variant: leaves of missing writes are dropped (secondary). Low-information leaves (booleans, enums, small integers, as flagged by the ported labeler) and *derived* leaves are excluded. |
| **Provenance stratum** (H2) | The **per-episode label from the L0 run of the same task and seed** (spec §6.10): *dialogue* or *record-only*. For a write missing in that L0 run, the label is taken at the L0 episode's end. The label of each policy's own trace is a sensitivity analysis. |
| **Stratum error rate** (H2) | Σ wrong leaves in the stratum ÷ Σ leaves in the stratum, over the condition's episodes (ratio of sums, so episodes with no leaf in a stratum contribute nothing). |
| **Under pressure** (precondition) | A gold-write decision is under pressure if, before its decision call, compaction had dropped, masked or summarized a message holding at least one of the write's high-information gold values. Decision call: the call that issued the matched write; for a missing write, the episode's last agent call. |
| Value-in-context, tokens-since-visible, rounds, re-lookups, re-asks, auth compliance, extra-write rate | As in FP2 §2.5 and spec §6.10. Descriptive. |

Terminations by step cap, context overflow, `agent_empty`, or summarizer failure are **outcomes**:
the episode is scored as it stands (spec §6.6). A summarizer failure never ends an episode: the
episode continues with the previous summary (D39).

## 4. Statistical machinery

### 4.1 Bootstrap
- **Paired, task-clustered, stratified by domain.** One weight matrix W of shape [2000, 129] is
  generated once with `numpy.random.default_rng(20261207)`: in each row, 26 airline tasks are drawn
  with replacement from the 26, and 103 retail tasks from the 103; W holds the draw counts.
- The same W is used for **every** condition, contrast, metric and hypothesis, so all contrasts are
  paired. All episodes of a task (all conditions, both seeds) carry that task's weight.
- In each replicate, every statistic is the full-sample statistic recomputed with the weights
  (weighted means for accuracy and rates; weighted sums for ratios of sums).
- Selections (best policy, worst policy, best single policy) are **re-made inside every
  replicate** (spec §6.11).

### 4.2 Confidence intervals and p-values
- 95% CI: percentile interval, `numpy.quantile(…, [0.025, 0.975])` (default "linear" method).
- Two-sided p-value against 0, with δ* the 2,000 replicate values:
  p = min(1, 2 · min((1 + #{δ* ≤ 0}) / 2001, (1 + #{δ* ≥ 0}) / 2001)).
- One-sided margin p-value for H0: δ ≥ m: p = (1 + #{δ* ≥ m}) / 2001. The TOST p-value reported for
  an equivalence arm is max(p for H0: δ ≥ +m, p for H0: δ ≤ −m), with m = 10 pp. The verdict uses
  the one side named by the hypothesis (§5.2).
- **"CI excludes 0"** for a contrast in a Holm family means **both** that the 95% percentile CI
  excludes 0 **and** that the Holm-adjusted p < 0.05. "CI above 0" adds lower bound > 0; "CI below
  0" adds upper bound < 0.

### 4.3 Point vs CI criteria (resolves spec §9.1, gap 3)
- **Margin claims** ("within 10 pp", "does not beat … by more than 10 pp") are **CI criteria**:
  the 95% CI upper bound must lie below the margin (FP2 wording), with the multiplicity rule of §5.2.
- **Threshold claims about size** ("≥ 10 pp" in H2, "≥ 25% fewer", "≥ 10% fewer") are **point
  criteria plus a significance requirement**: the point estimate must meet the threshold, and the
  CI must exclude "no effect" (0 pp, or a cost ratio of 1). [U2, U4]
- **Disconfirmation always needs a CI condition** (spec §9.2). A point estimate alone never
  disconfirms.

### 4.4 r-pooling (resolves spec §9.1, gap 4)
When a rule names no r, the **r-pooled** contrast decides the verdict:
- for means (accuracy, confusion rate): the equal-weight mean over r ∈ {0.3, 0.5, 0.7} of the
  per-r value (equal to the mean over all episodes of the three r, since each r has the same
  episodes);
- for ratios of sums (TPS, share missing, stratum error rate): sums over all episodes of the three
  r, then the ratio.

Each r-pooled contrast is **also reported at each r** with its CI and unadjusted p. Per-r results
are descriptive and never change a verdict.

### 4.5 Domains [U16]
Statistics pool both domains **episode-weighted** (retail is 103 of 129 tasks). Every contrast is
also reported per domain (descriptive). The bootstrap is stratified by domain (§4.1).

### 4.6 Seeds [U15]
Both sweep seeds are pooled. If gate G3 (§9.4) restricts seed 2 to the core cells (L0, L2@0.5,
L3@0.5), each contrast uses every seed in which **all of its conditions** are complete for the
included tasks. So H1a uses seeds 1 and 2; contrasts that need other cells use seed 1. The analysis
always uses complete paired task blocks only (spec §11).

### 4.7 Software
Python 3.12–3.13 (`>=3.12,<3.14`), numpy (2.5.5 at drafting), pandas (3.1.1 at drafting), scipy,
statsmodels (Holm cross-check and GEE), at the versions in `uv.lock` at the approval commit.
Entry point: `python -m analysis.study --run results/<run>`. `analysis/study/hypotheses.py`
implements §6–§7 as one pure function per hypothesis and precondition, with a table-driven test
for every branch.

## 5. Contrasts and multiplicity

All contrasts use per-episode gold-write accuracy unless stated. Sign convention: "A − B".

### 5.1 Family A: 9 contrasts, Holm at α = 0.05 [U8]

FP2 §2.6 plans "masking vs. summarization at each r, best vs. worst policy at each r, the hybrid
vs. the best single policy, and the provenance crossover" (8 contrasts). The ninth is H1b's
difference in gaps, which H1b's rule needs.

| # | Contrast | r | Test against 0 | Used by |
|---|---|---|---|---|
| A1 | Acc(L3) − Acc(L2) | 0.3 | two-sided (§4.2) | RQ1 (reported) |
| A2 | Acc(L3) − Acc(L2) | 0.5 | two-sided | **H1a** (disconfirm arm; margin arm in §5.2) |
| A3 | Acc(L3) − Acc(L2) | 0.7 | two-sided | RQ1 (reported) |
| A4 | Gap G(0.3) = max − min of Acc over L1–L4 | 0.3 | range test (below) | RQ1, H1b input |
| A5 | Gap G(0.5) | 0.5 | range test | RQ1 |
| A6 | Gap G(0.7) | 0.7 | range test | RQ1, H1b input |
| A7 | G(0.3) − G(0.7) | 0.3 vs 0.7 | two-sided | **H1b** |
| A8 | Acc(L4) − Acc(best single of L1–L3) | r-pooled | two-sided | **H4** (accuracy; margin arm in §5.2) |
| A9 | H2 interaction I (§7.3), leaf error, L2 vs L3 | r-pooled | two-sided | **H2** |

**Range test for A4–A6.** With re-selection inside each replicate, a max − min gap is always ≥ 0,
so a test against 0 would be degenerate. Its p-value therefore tests H0 "the four policies have
equal accuracy at r": in each replicate, subtract each policy's full-sample accuracy from its
replicate accuracy (centring under H0), then take max − min; p = (1 + #{centred gap ≥ observed
gap}) / 2001. The CI of the gap uses the uncentred re-selected replicates.

Note: re-selection biases each gap upward, more so when policies are close. This biases A7 toward
0 if policies are closer at r = 0.7 (conservative for H1b), and biases A8 downward (conservative
for H4's "within 10 pp").

### 5.2 Equivalence (margin) tests, Holm across 2 [U9]

| # | Claim | Statistic | Criterion |
|---|---|---|---|
| E1 | H1a: summarization does not beat masking by > 10 pp | A2 = Acc(L3) − Acc(L2) at r = 0.5 | one-sided p for H0: A2 ≥ +10 pp |
| E2 | H4: hybrid shortfall < 10 pp | S = Acc(best single) − Acc(L4), r-pooled (= −A8) | one-sided p for H0: S ≥ +10 pp |

Holm is applied across E1 and E2 at α = 0.025 one-sided (unadjusted, this equals FP2's "upper 95%
CI bound below 10 pp"). The margin arm holds if the Holm-adjusted p < 0.025 **and** the 95% CI
upper bound is < 10 pp. Full two-sided TOST p-values (±10 pp) are reported.

### 5.3 RQ3 family: 5 contrasts, Holm at α = 0.05

| # | Contrast | Metric | r | Used by |
|---|---|---|---|---|
| B1 | L1 − L2 | share missing | r-pooled | H3a |
| B2 | L3 − L2 | share missing | r-pooled | H3a |
| B3 | L3 − L1 | confusion rate | r-pooled | H3b |
| B4 | L3 − L2 | confusion rate | r-pooled | H3b |
| B5 | L3 − L4 | confusion rate | r-pooled | H3b |

### 5.4 Not in any Holm family (reported with unadjusted CIs, labelled descriptive)
- Cost ratios for H1a and H4 (they are arms of a conjunction; §7). TPS of every condition.
- The precondition contrast (§6).
- Per-r and per-domain versions of every contrast; L3 − L0 confusion; extra writes, auth
  compliance, re-lookups, re-asks, rounds, summary length, stub inserts (D10), overshoot counts.
- FP2's expectation that "masking's losses [appear] mainly as re-lookups and as wrong-argument
  errors on record-only values" (descriptive by FP2's own wording).

## 6. Assay-sensitivity precondition (spec §9.3)

Both must hold, or **H1a and H4 are reported as inconclusive** with reason "assay sensitivity not
shown" (their estimates are still reported). H1b, H2, H3a, H3b are not gated.

| # | Condition | Value |
|---|---|---|
| Π1 | Acc(L0) − Acc(L1 at r = 0.3) | point estimate **≥ 10 pp** and 95% CI lower bound **> 0** (unadjusted; this is a check, not a claim) |
| Π2 | Under-pressure share: gold-write decisions under pressure ÷ all effective gold-write decisions, over L1–L4 episodes, r-pooled | point estimate **≥ 25%** [U10] |

Rationale for 25%: policy differences can only come from decisions taken under pressure. If fewer
than a quarter are, a 10-pp accuracy difference between policies would need the pressured
decisions to differ by ≥ 40 pp, which is implausible, so a null result would be uninformative.
Π2 is also reported per r and per policy.

Π1 and Π2 are computed on the sweep, from rules fixed here before the pilot.

## 7. Decision rules

### 7.0 Common rules
- Verdicts: **supported**, **disconfirmed**, **partial** (H2, H3a only), **inconclusive**. Each
  verdict function also returns a reason string (which arms passed or failed).
- **Precedence [U1]:** precondition failure (H1a, H4) → inconclusive; else **disconfirmed** if its
  conditions hold; else **supported**; else **partial**; else **inconclusive**. Disconfirmed wins
  because a significant result against the hypothesis should not be outweighed by a margin result
  in its favour.
- If the decision tree ends in branch 4 (§9.1), H1a and H4 are reported as **inconclusive** with
  reason "untestable: model floor not met" (spec §10 calls this "untestable").

### 7.1 H1a (r = 0.5)
Let Δ = A2 = Acc(L3) − Acc(L2) at r = 0.5, and ρ = TPS(L2) ÷ TPS(L3) at r = 0.5.

| Verdict | Conditions |
|---|---|
| Disconfirmed | Δ's CI is **above 0** (§4.2: lower bound > 0 and Holm-adjusted p(A2) < 0.05). A CI entirely below 0 (masking better) does not disconfirm. |
| Supported | (a) margin arm E1 holds (§5.2: CI upper bound < 10 pp, Holm-adjusted across E1/E2); **and** (b) cost arm [U2]: point ρ **≤ 0.75** and ρ's 95% CI upper bound **< 1.00** |
| Inconclusive | Otherwise, including: precondition failed; margin arm fails; cost arm fails |

### 7.2 H1b
Let D = A7 = G(0.3) − G(0.7), with G(r) the max − min of accuracy over L1–L4 at r, re-selected per
replicate.

| Verdict | Conditions |
|---|---|
| Disconfirmed [U5] | D's CI is **below 0** (upper bound < 0, Holm-adjusted p(A7) < 0.05) |
| Supported | D's CI is **above 0** (lower bound > 0, Holm-adjusted p(A7) < 0.05) |
| Inconclusive | Otherwise |

### 7.3 H2 (r-pooled; L2 vs L3; leaf error by L0-run stratum)
Let Err_s(p) be policy p's stratum error rate (§3) in stratum s ∈ {rec = record-only, dia =
dialogue}. Define the **predicted-direction simple effects**
- e_rec = Err_rec(L2) − Err_rec(L3) (masking raises record-only errors: predicted > 0)
- e_dia = Err_dia(L3) − Err_dia(L2) (summarization raises dialogue errors: predicted > 0)

and the **interaction** [U3] **I = (e_rec + e_dia) / 2** = half the difference-in-differences of
(L2 − L3) between the record-only and dialogue strata. On this scale I = 10 pp when both simple
effects are 10 pp, which makes FP2's 5- and 10-pp thresholds consistent with its ≥ 10-pp simple
effects. (On the full difference-in-differences scale, "supported" would need ≥ 20 pp, and the
5–10 pp "partial" band could never border it.)

FP2's "both differences share a sign" refers to L2 − L3 in the two strata, which share a sign
exactly when e_rec and e_dia have **opposite** signs.

| Verdict | Conditions |
|---|---|
| Disconfirmed | (a) I's 95% CI upper bound **< 5 pp**; **or** (b) e_rec and e_dia have CIs excluding 0 on **opposite** sides (L2 − L3 significantly the same sign in both strata) |
| Supported [U4] | point e_rec **≥ 10 pp** and point e_dia **≥ 10 pp**; both CIs lower bound **> 0**; I's CI **above 0** (Holm-adjusted p(A9) < 0.05) |
| Partial [U4] | not supported; point I **≥ 5 pp**; point e_rec > 0 and point e_dia > 0; I's CI **above 0** (Holm). This covers FP2's 5–10 pp band **and** the gap where I ≥ 10 pp but a simple effect is < 10 pp or its CI touches 0. |
| Inconclusive | Otherwise (e.g. I's CI includes 0 but extends above 5 pp) |

H2 is reported as an estimate with its CI; no power analysis decides a third seed (spec §2). The
own-trace label and the matched-only leaf scoring are reported as sensitivity analyses (§8).

### 7.4 H3a (r-pooled; RQ3 family)

| Verdict | Conditions |
|---|---|
| Disconfirmed [U6] | B1 **or** B2 has a CI **below 0** (masking has significantly more missing writes) |
| Supported | B1 **and** B2 have CIs **above 0** (Holm within the RQ3 family) |
| Partial [U6] | exactly one of B1, B2 has a CI above 0 |
| Inconclusive | Otherwise |

### 7.5 H3b (r-pooled; RQ3 family)
"Every other policy" = **L1, L2, L4** [U6]. L3 − L0 is reported descriptively (L0 does not compact).

| Verdict | Conditions |
|---|---|
| Disconfirmed | any of B3, B4, B5 has a CI **below 0** |
| Supported | B3, B4 **and** B5 all have CIs **above 0** |
| Inconclusive | Otherwise |

### 7.6 H4 (r-pooled)
Let **best** = argmax over {L1, L2, L3} of r-pooled accuracy, re-selected per replicate.
S = Acc(best) − Acc(L4) (= −A8). Cost ratios: ρ₄ = TPS(L4) ÷ TPS(best) (the same selected policy
in each replicate); κ = TPS(L4) ÷ TPS(L2).

| Verdict | Conditions |
|---|---|
| Disconfirmed | (a) [U7] point S **> 10 pp** and A8's CI excludes 0 (Holm-adjusted p(A8) < 0.05, S's CI lower bound > 0); **or** (b) κ's 95% CI lower bound **> 1.00** (the hybrid costs more per success than masking) |
| Supported | (a) margin arm E2 holds (S's CI upper bound < 10 pp, Holm across E1/E2); **and** (b) cost arm [U2]: point ρ₄ **≤ 0.90** and ρ₄'s 95% CI upper bound **< 1.00** |
| Inconclusive | Otherwise, including precondition failure |

[U7] alternative, stricter disconfirmation: S's CI lower bound > 10 pp. The recommendation keeps
FP2's wording, which already includes a CI condition (spec §9.2 is met).

### 7.7 Verdict summary

| Hypothesis | r | Family | Precondition-gated | Possible verdicts |
|---|---|---|---|---|
| H1a | 0.5 | A (A2) + E1 | yes | S / D / I |
| H1b | 0.3 vs 0.7 | A (A7) | no | S / D / I |
| H2 | pooled | A (A9) | no | S / D / P / I |
| H3a | pooled | RQ3 (B1, B2) | no | S / D / P / I |
| H3b | pooled | RQ3 (B3–B5) | no | S / D / I |
| H4 | pooled | A (A8) + E2 | yes | S / D / I |

## 8. Secondary and sensitivity analyses (no verdicts)

1. **H2 matched-only:** leaves of missing writes dropped (spec §6.10).
2. **H2 own-trace label:** each policy's own per-episode label instead of the L0-run label.
3. **Per r, per domain:** every contrast.
4. **Re-fetch framing [U12]:** if, in sweep L0 episodes, fewer than **5%** of high-information
   gold-write leaves are in the dependence subset (last visible > 4k tokens before the write),
   the study is reported as one about the cost of recovering compacted state rather than about lost
   memory (FP2 §2.7). FP2 §2.2 measured 32% (retail, no re-fetch) and 0.6% (gpt-4.1's re-fetch
   rate). The pilot value is reported as an early warning only.
5. **Dependence subset:** all accuracy contrasts restricted to it.
6. **Robustness models (SHOULD):** the GEE / mixed models of FP2 §2.6 (write tool as a fixed effect;
   tokens-since-visible in the provenance model). They never change a verdict.
7. **Gold-defect sensitivity:** if any write is excluded under §11 rule 3, all verdict statistics
   are also reported with it included.

## 9. Gates

### 9.1 Model decision tree (spec §10)
Smoke test (Nov 21, one 1-GPU job): parse-failure rate = `suspected_parse_failures` ÷ agent calls
(`harness/smoke.py`); empty rate = agent calls returning an empty AssistantMessage (no text, no
tool call, before retry) ÷ agent calls. Pilot: L0, seed 0, 10 airline + 10 retail tasks chosen by
`select_tasks(domain, 10, distinct_users=True)`; L0 accuracy = mean per-episode gold-write
accuracy over the 20 episodes (point estimate).

| Step | Agent model | Rule (all must hold) | Outcome |
|---|---|---|---|
| 1 | Qwen3.5-9B | parse failures **≤ 2%**, empty **≤ 3%**, pilot L0 accuracy **≥ 40%**, passes G1 | use Qwen3.5-9B (FP2 design) |
| 2 | Qwen3-8B | same | use Qwen3-8B |
| 3 | Qwen3-14B (1 GPU, ~30 SU central) | same | use Qwen3-14B |
| 4 | best affordable | — | run it; H1a and H4 **untestable** → inconclusive (§7.0) |

User simulator: Qwen3-32B-FP8 if the projected cost with it passes G1; otherwise the agent model
also serves as simulator (same server, T = 0.7 per request), recorded in DEVIATIONS.

### 9.2 Gate G1 (after smoke test, Nov 22)
Projected full-sweep SU × **1.25 ≤ 0.8 ×** the current balance (`accounts`, same day). Otherwise
take the cheaper branch of §9.1.

### 9.3 Gate G2 (after the pilot, before the sweep)

| Check | Data | Threshold | If it fails |
|---|---|---|---|
| L0 accuracy floor | pilot, 20 episodes | **≥ 40%** | next branch of §9.1 |
| Firing rate | pilot L0 traces replayed offline (below); reference replay as design check (100% at drafting) | **≥ 70%** of pilot episodes fire | lower the 0.25 factor, rebuild budgets as a new file (spec §11) |
| Request before first fire | pilot L0 traces replayed offline | **≥ 0.80** [U11] | stop; user decides; recommended remedy below |
| Cost per episode | pilot SU ÷ 20 | projected sweep × 1.25 ≤ 0.8 × balance (G1 rule) | cheaper branch / cut order (§9.4) |
| Crashes and overflow [U13] | pilot terminations | **0** `exception` terminations and **0** context overflows | sweep blocked until diagnosed and fixed |

**Request-before-first-fire gate (spec §9.3, D8).**
- **Definition (`request_any`).** The first firing of an episode is the first agent call at which
  the history (preload + live dialogue so far, counted with the agent tokenizer in chat format,
  D6) exceeds B. It is the same for every policy. The firing is **after the request** if some
  customer turn before it matches the domain's write-request lexicon (`REQUEST_TERMS` for any write
  tool of the domain, `harness/replay.py`). `request_gold` (only the task's gold write tools) is
  reported, not gated.
- **Data.** The 20 pilot L0 episodes, replayed offline through the same code as the reference
  replay (`harness.replay`, L1 manager, the chosen model's frozen budgets file), on the
  trajectories as they happened (re-fetches included). Denominator: pilot episodes that fire;
  non-firing episodes count against the firing-rate gate. The reference replay (gpt-4.1
  trajectories, 516 trials) is a design check, not the gate: `request_any` 98.6% (re-fetches
  removed) and 92.6% (raw); `request_gold` 91.1% / 81.0% (`results/replay/qwen3.5-9b.json`,
  identical for qwen3-8b). The raw figure is the comparable one, because pilot traces keep
  re-fetches.
- **Threshold [U11]: ≥ 0.80** (≥ 16 of 20 if all fire). Rationale: the query-blind regime this
  gate guards against (FP2 §2.4) gives ≈ 0%. If the true share equals the reference raw 92.6%, a
  20-episode pilot fails this gate with probability 1.3%; at a true 70% it passes with probability
  24%, and at 60% with probability 5%. 0.80 also leaves room for lexicon misses.
- **Lexicon acceptance [U11].** The lexicon stands if the user's hand-check agrees with
  `request_any` on **≥ 27 of 30** rows. Otherwise the lexicon is revised and re-checked before
  this document is approved. Recorded: request-any **__/30** hand-agreed (pending).
- **Remedy if the gate fails [U11].** Raise the factor from 0.25 to **0.35**, rebuild budgets as a
  new file, re-run both replays (no GPU), and accept if the firing (≥ 70%) and request (≥ 0.80)
  gates both pass. If no factor in {0.30, 0.35, 0.40} passes both, the user decides. The pilot
  measures only L0, so no policy outcome informs this choice. Any factor change is a DEVIATIONS
  entry and a PREREG amendment.

### 9.4 Gate G3 (before seed 2) and budget exhaustion
- **G3:** remaining SU **≥ 1.5 ×** the measured cost of seed 1 (the estimate of seed 2's cost).
  Otherwise seed 2 runs only the core cells **L0, L2@0.5, L3@0.5** (analysis per §4.6).
- **If the budget still runs out:** the user chooses between a supplement request, other compute,
  or the ranked cuts, in this order: cap steps → seed 2 on core cells only → drop r = 0.7 for L1
  and L4. Airline and L4 are never dropped. Contrasts whose cells are dropped are reported as not
  run; a hypothesis whose deciding contrast is not run is **inconclusive** ("not run").
- `accounts` is checked before every submission; SU per tier is logged in `run.json`.

## 10. Step cap
**`max_steps = 44`** (in both budgets files' headers). p99 of step counts over the 516 reference
trials of the 129 study tasks is 42.7 (median 23, max 51); spec §6.6 says round p99 up (43). D5
adds 1 because τ² sets the termination to `max_steps` as soon as `step_count >= max_steps`, even
when that step was the user's stop message (`orchestrator.py:744`), and every non-stop termination
scores 0. With 43, a 43-step conversation that ended normally would score as a failure. At 44,
3 of 516 reference trials (0.6%) would hit the cap. Hitting the cap is a recorded outcome.

## 11. Exclusion rules (decided before any outcome is seen)

1. **Preflight.** A task that fails any preflight check (spec §6.5; `harness/preflight.py`) is
   excluded from every condition before the sweep. At drafting, the expected result is 129/129.
2. **Known gold defects.** `EXCLUDED_GOLD`: all of retail 105 (gift-card exchange fails under gold
   replay) and retail 64's `exchange_delivered_order_items` (order is pending). They are not
   effective gold writes. **Retail 110** `modify_user_address` (`NOOP_GOLD`) is a no-op but stays
   an effective gold write (D2): an agent that skips it is labelled *missing* (1 of 174 retail
   writes). It is not excluded and gets no special handling.
3. **Gold defects found by annotation [U17].** Any candidate defect (from leaf annotation, the
   failure taxonomy, the simulator spot-check, or code review) is decided on a **task packet**
   only: user instructions, domain policy, initial DB, gold actions. The packet shows no
   condition, policy, trace or outcome. A gold write is excluded if two people independently judge
   that an agent following the instructions and policy could not produce it, after adjudication.
   The whole task is excluded if its request cannot be completed. Exclusions apply to **every
   condition and seed**, are logged in DEVIATIONS with date and evidence, and §8 item 7 reports
   results with them included.
4. **Infrastructure failures [U14].** Connection or 5xx errors from the agent's or the user
   simulator's endpoint mark an episode retryable (spec §6.6). After **3** failed attempts, the
   whole (task, seed) block is excluded from every condition. All attempts are in
   `attempts.csv`. Model errors are final outcomes, not exclusions. A failed L3/L4 summarizer
   call, infrastructure errors included, is not retried (DEVIATIONS D39): the round keeps the
   previous summary and drops what it would have folded, the episode goes on, and the failure
   is logged in the trace and counted (`summarizer_infra_failures` in `episodes.csv`).
5. **No outcome-based exclusions.** Step-cap, overflow, `agent_empty`, summarizer-failure and
   simulator-error episodes are kept. Simulator errors are reported from the 20-episode
   spot-check (FP2 §2.7).
6. **Separate runs.** Smoke-test and pilot (seed 0) episodes never enter the sweep analysis.
7. **Leaf exclusions.** Low-information leaves are excluded from provenance analyses; derived
   leaves are excluded from H2 (§3).

## 12. Exploratory analyses
Anything not listed in §5–§8 is labelled exploratory in the paper and repository, with no verdict
attached.

## 13. Inconsistencies between FP2 and the spec, and how this draft resolves them

1. **Third seed.** FP2 §2.6 adds a third seed if H2 power < 0.8; spec §2 (user-approved) says no
   third seed, report H2 as an estimate. → Spec.
2. **Agent fallback order.** FP2 §2.3 falls back to Qwen3-14B; spec §10 tries Qwen3-8B first. → Spec.
3. **Count of planned contrasts.** FP2 lists 8; spec §6.11 says 9. → A7 (H1b's gap difference) is
   the ninth [U8].
4. **Best − worst vs 0 is degenerate** under in-replicate re-selection (spec §6.11). → Range test
   (§5.1) [U8].
5. **H2 interaction scale.** FP2's 5/10-pp interaction bands do not fit a difference-in-differences
   when each simple effect must be ≥ 10 pp. → I = half the DiD [U3].
6. **Margin claims vs Holm.** FP2 states the margin arms with unadjusted 95% CIs but also says the
   planned contrasts are Holm-corrected. → Holm across the two margin tests [U9].
7. **Step cap.** Spec §6.6 says p99 rounded up (43); D5 uses 44. → 44 (D5).
8. **"Untestable" vs the four verdicts.** Spec §10 branch 4 says untestable; spec §6.11 allows only
   four verdicts. → inconclusive with reason "untestable".
9. **Where the firing gate is measured.** Spec §11 G2 says "in the offline replay"; FP2 §2.7 says
   "if the pilot shows". → Gate on the pilot replay; the reference replay is a design check.
10. **When PREREG is committed.** Spec §9.3 fixes thresholds before the pilot; spec §13 lists
    "PREREG committed" after Gate G2 in P3. → Commit before the pilot (header).
11. **H4 disconfirmation** ("trails by more than 10 pp with a CI excluding 0") is partly a point
    criterion. → Kept as FP2 wrote it; stricter alternative offered [U7].
12. **Request-gate reference figure.** D8's headline 98.6% is the re-fetch-removed variant; pilot
    traces keep re-fetches, so 92.6% (raw) is the comparable number (§9.3).

## 14. Amendments
Amendments are appended here after approval, each dated and labelled, never by editing the
sections above.

### A1 (2026-11-24): One summarizer request per round; L3/L4 sections reordered (DEVIATIONS D49)

- **Change.** An L3/L4 round sends one request to the summarizer, with no re-ask at a halved
  limit. A reply cut at the cap C is used as written and hard-cut to C by our tokenizer. The
  summary sections are now in this order. L3: DONE, PENDING, CUSTOMER_REQUEST, IDENTITY, RECORDS.
  L4: CHANGES, LOOKUPS, RECORDS. The summary cap C = min(512, ⌊0.25 · r · B⌋) (§1) is unchanged.
- **Reason.** In the first canary, most summaries stopped at C inside RECORDS, so completed and
  pending actions dropped out of L3/L4 memory (D49).
- **Data seen when the change was made.**
  - The smoke test (`results/2026-11-23-smoke-qwen3.5-9b/`): 10 retail tasks × L0 and L2 r 0.5.
  - The pilot: 20 L0 episodes, seed 0.
  - The first canary: airline task 7, seed 1, all 13 conditions
    (`results/2026-11-24-pilot-qwen3.5-9b/canary/`). Summary cut counts and section loss were
    inspected, and the outcomes were visible.
- **Overlap with the sweep.** Airline task 7, seed 1 is also a cell of the core sweep. The canary
  was written to `$OUT/canary` (`slurm/sweep.sbatch`:75), and the sweep counts an episode as done
  only if its trace is complete in the sweep's own `--out` directory (`harness/sweep.py`:586–588).
  So the sweep runs that cell fresh and does not reuse the canary episodes.
- No hypothesis, threshold, contrast or exclusion rule changes.

### A2 (2026-11-26): Zero-call blocks excluded; a third seed; seed order and gate G3 (DEVIATIONS D56)

- **Change 1: zero-call blocks are excluded (new §11 rule 8; review B1).**
  - For each (domain, task, seed) block, take the user simulator's first message in each of the
    13 conditions: its reply to the fixed agent greeting (`harness/episode.py`:29), sent before
    the agent has generated anything.
  - If that message is a stop message in **any** of the 13 conditions, the whole block is
    excluded from every condition (block scope, as in U14). A stop message is one that τ²'s
    `UserSimulator.is_stop` accepts: it contains `###STOP###`, `###TRANSFER###` or
    `###OUT-OF-SCOPE###` (`tau2bench/src/tau2/user/user_simulator.py`:183–196).
  - Only the first simulator message is checked. A stop token later in the conversation is an
    outcome and stays (§11 rule 5).
  - The rule applies to seeds 1, 2 and 3. Excluded blocks are listed in DEVIATIONS D56 with their
    token and the conditions it appeared in.
  - The primary analysis uses this rule. New §8 item 8: every verdict statistic is also reported
    with these blocks kept, and any verdict that differs is stated.
- **Change 2: a third seed (replaces "No third seed" in §1 and the resolution of §13 item 1).**
  - Seed 3 runs all 1,677 episodes of manifest `core-qwen3.5-9b` (129 tasks × 13 conditions),
    with the settings of seeds 1–2: the code of `5792e68` plus one manifest-only change that adds
    seed 3; same checkpoint, revision, vLLM flags, budgets and step cap. One DeltaAI GH200 per job
    (`ghx4-interactive`, 2 h jobs, new episodes start until 6,900 s, as for seed 1 under D54).
    Expected cost about 3.5–4 SU.
  - §4.6 now reads: *seeds 1, 2 and 3 are pooled; the analysis uses complete paired task blocks
    only.* The G3 core-cell clause no longer applies (Change 3).
  - Seed 3 enters the primary analysis only if it is complete when the final analysis runs: every
    block of all 13 conditions present, apart from excluded blocks, judged against the global task
    set (review B2). Otherwise seed 3 is left out of the primary analysis entirely; no contrast
    uses part of it.
- **Change 3: seed order and gate G3 (review M1).**
  - Seed 2 ran before seed 1 (both on DeltaAI; D53, D54), against spec §6.8 and D24. So gate G3
    (§9.4, "before seed 2") was never run.
  - G3 does not apply now. It protected the shared Delta balance so that seed 2 could fall back
    to the core cells. Seeds 1 and 2 ran on a separate DeltaAI allocation, and all 13 conditions
    ran in both. Actual cost: seed 2 3.51 SU (job 3678714), seed 1 3.38 SU (job 3679358).
  - The order does not change outcomes: each seed's sampling depends on its seed number, not on
    when it ran.
  - Instead of G3: before each seed-3 submission, `accounts` is checked and the DeltaAI balance is
    recorded.
- **Reasons.**
  - Rule 8: the first simulator message comes before any agent action, and the simulator's input
    (task, prompt, greeting, seed) is the same in all 13 conditions; only sampling noise differs.
    So it carries no information about the context policy. τ²'s guidelines allow `###STOP###` only
    when the goal is met and `###OUT-OF-SCOPE###` only when the scenario lacks the information to
    go on (`tau2bench/data/tau2/user_simulator/simulation_guidelines.md`:14, 16); neither can hold
    at the greeting, so these are simulator errors. τ² issue #517 and open PR #548 note that such
    runs are recorded as a normal `USER_STOP`.
  - Seed 3: precision (an earlier power estimate gives about 12% narrower CIs for H1a and H1b),
    and it recovers tasks lost to rule 8 (retail 5 is excluded in both seeds 1 and 2).
- **Data seen when the change was made.**
  - Rule 8 was proposed in the blind review of 2026-11-25 (14:14,
    `docs/notes/2026-11-25-blind-review.md`, B1) from process data only: termination reasons,
    turn counts, the simulator's first messages of seeds 1 and 2, and file and integrity checks.
    It is a process-only rule: it reads nothing the agent did. The D54 first-turn replay
    (job 3679358) and the seed-1 first messages, also process data, came later.
  - Seed 3 was proposed in the direction review of 2026-11-25 (15:50,
    `docs/notes/2026-11-25-seed2-direction-review.md`). That review computed seed-2 outcome levels
    pooled over all 13 conditions and bootstrap standard deviations of the contrasts (the source
    of the ~12% figure), but no outcome by condition.
  - Before the user approved this amendment on 2026-11-26, the user and/or the team saw seed-2
    accuracy by condition with CIs: the interim report of 2026-11-25 (23:39,
    `docs/notes/interim-results.pdf`) and figures P1–P6
    (`docs/notes/2026-11-26-figures-and-seed-merge.md`). The approved rules match the earlier
    proposals, except that seed 3 no longer waits for seed 1 to finish by 2026-11-30 (it had
    finished) and the partial-seed rule was added. Seed 3 has not run, so both rules are fully
    prospective for it.
  - Slips by agents, none used: two reviewer agents each printed one score field of one zero-call
    episode (`n_correct` of retail_18 L0 seed 2; the trace `end` record, with reward, of retail_55
    L0 seed 2), values forced by the agent never acting, with no condition compared. The agent
    that drafted this amendment saw, while searching the notes, one line of pooled seed-2 outcome
    levels and one sentence about a by-condition CI bound.
- No hypothesis, threshold, margin, contrast or Holm family changes, and no other exclusion rule
  changes.

### A3 (2026-11-26): Request-lexicon hand-check recorded

- **Record.** The user hand-checked the 30 rows of `results/replay/qwen3.5-9b.handcheck.md`
  (§9.3 [U11]): request-any **30/30** hand-agreed. The threshold is ≥ 27/30, so the request
  lexicon (`REQUEST_TERMS`, `harness/replay.py`) stands unchanged.
- **Late, not changed.** §9.3 asked for this check before approval; it was done after the sweep
  (blind review M2). The rows are τ² reference trajectories (gpt-4.1), not study episodes, so no
  study outcome informed it.
- No hypothesis, threshold, gate, exclusion rule or analysis changes.

### A4 (2026-11-27): Seed-3 stopping rule; interim looks disclosed; added reports (DEVIATIONS D58)

- **Change 1: a fixed stop for seed 3 (replaces A2's "complete when the final analysis runs").**
  - The final confirmatory analysis runs at **2026-12-01 12:00 CST**, or as soon as seed 3 is
    complete, whichever comes first.
  - Seed 3 enters the primary analysis only if it is complete at that moment. Complete means
    what A2 and `stats.complete_seeds` already define: every block of the global task set, in
    all 13 conditions, apart from excluded blocks (§11 U14 and rule 8).
  - Otherwise the primary analysis is seeds 1 and 2. Seed 3 is then reported only as a count of
    episodes run.
  - No later run with more seed-3 data replaces the primary result.
- **Change 2: the interim look is reported.** The paper reports the seeds-1+2 verdicts as an
  interim look, beside the final result, whichever way they differ. If seed 3 is left out, the
  two are the same, and the paper says so.
- **Change 3: added reports.** Descriptive or sensitivity only: no verdicts, no Holm family, no
  change to any decision rule. They are fixed now, before seed 3 has any data.
  - Monte Carlo error of every Holm-deciding p: the replicate count, and the spread of each p
    over bootstrap seeds 1–10 (fp4-35k.9). Verdicts still use seed 20261207 and 2,000 replicates.
  - The share of decisions with no gold value in view, reported beside Π2 (fp4-35k.8).
  - A table of T1 and Π2 per domain and per r, as §4.4, §4.5 and §8 item 3 already require
    (fp4-35k.6).
  - A success sensitivity without retail tasks 20, 21, 36, 37 and 100. These multi-item modify
    tasks are hit by an upstream τ² bug in `modify_pending_order_items` (every item gets the last
    variant), so their success depends on item order (fp4-35k.10).
- **Outcome looks before this amendment.**
  1. 2026-11-25: the user unblinded seed 2. The interim report (23:39 PST,
     `docs/notes/interim-results.pdf`) showed accuracy by condition with CIs and a direction per
     hypothesis (p. 5: H1a "Summarization 4.8 points ahead", H3a "Reverse"). It was emailed to
     the team (committed late with its file time and hash: `docs/notes/README-late-commits.md`).
     A2 records this look as "accuracy by condition"; it also showed directions. The seed-2
     verdicts were also kept in a tracker memory that every agent session loads.
  2. 2026-11-26 22:46 PST (2026-11-27 00:46 CST): a full verdict run on seeds 1 and 2, primary
     and A2-kept (`results/interim-2026-11-27-seeds12/`; not yet in git). It came after A2 was
     committed, and no amendment mentioned it until now.
  3. 2026-11-27: a full project review (`docs/notes/2026-11-27-project-review.md`, branch
     `review/2026-11-27`) read seeds-1+2 outcomes by condition. Its merged verdicts: H1a, H1b,
     H3b and H4 inconclusive; H2 disconfirmed; H3a disconfirmed but borderline; precondition met.
- **Data seen when this amendment was written.** Seed-1 and seed-2 outcomes by condition, and the
  verdicts above, were seen before A4 was written. So A4 was written knowing them. Seed 3
  (DeltaAI job 3684152, submitted 2026-11-26 17:34 CST) is still pending and has no outcome.
- **Reasons.** A2 set no date. The team could have waited, looked at both the seeds-1+2 and the
  seeds-1–3 answers, and picked one (optional stopping). A fixed stop, and reporting the interim
  look either way, removes that choice. The added reports answer findings of the 2026-11-27
  review; fixing them now keeps seed-3 data from shaping them.
- No hypothesis, verdict rule, threshold, margin, contrast, Holm family, exclusion rule,
  bootstrap seed (20261207) or replicate count (2,000) changes.
- Approved by the user 2026-11-28 (before any seed-3 outcome was computed); seed 3 completed 2026-11-28 16:50 CST, so the final analysis ran then (A4 Change 1).

### A5 (2026-12-02): Airline at step cap 88

- The full text is in [`PREREG-A5-DRAFT.md`](PREREG-A5-DRAFT.md), registered as written; the
  filename is kept so existing links work.
- Approved by the user 2026-12-02, before any seed-4–6 job was submitted. Data seen: all
  seed-1–3 outcomes; no seed-4–6 episode exists.
