# Seed 2: is the study on track? Blind process and power review (2026-11-25)

**Blinding.** The user chose to "lock decisions, then look": this note uses only process
measures, pooled outcome levels (all 13 conditions together) and bootstrap standard deviations.
No accuracy, success or cost **by condition** and no contrast direction was computed for display.
The 113 A40 seed-1 episodes (D54) were used for one pooled number only (seed-to-seed noise).
Scripts and evaluator output: session scratchpad (`blind_checks.py`, `power.py`), not committed.

## 1. Does the experiment do what it should? (manipulation and assay)

| Check | Seed 2 | Reading |
|---|---|---|
| Compaction fired (L1–L4 episodes with ≥ 1 compacting round) | 92.8% (airline 100%, retail 90.9%); 93 of the 112 non-firing episodes are B1 zero-call episodes | Works. Fires before the agent's 2nd call at every r (B = P + 0.25·D_ref is tight by design); about 2 rounds per episode |
| Rounds per episode | L1/L2 1.9–2.05, L3 1.7–1.9, L4 1.8–2.0 | Summaries compress more, so L3 re-fires slightly less |
| Summarizer | 0 failures; cut at cap C in ~80% of L3 calls, ~65% of L4 calls | Known (D49, i1). Cap C median at r = 0.3 is 192 tokens on airline, 512 on retail |
| **Π2 under pressure** (precondition, ≥ 25%) | **91.8%** r-pooled (91–92% at each r) | Met by a wide margin |
| Gold-write values all in view at the decision call | 87.1% under L1–L4 vs 99.5% under L0 | Compaction really removes needed values in ~13% of decisions |
| **U12 dependence share** (L0 high-info leaves last seen > 4k tokens before the write; rule threshold 5%) | **2.8%** (airline 1.6%, retail 3.3%) | Below 5%: PREREG §8.4 says report the study as about **the cost of recovering compacted state**, not lost memory. Cause: dialogues are 0.4–8k tokens, so an absolute 4k gap is rare |
| Pooled level, all 13 conditions | accuracy 0.56, success 0.46 | No floor or ceiling |
| Terminations | user_stop 1,559, max_steps 115, too_many_errors 3; 0 exception, 0 overflow | Clean |
| Agent replies at the 2,048 cap (D48) | 13–31 per condition (L2 26–31, L3@0.7 13) | Report in T12 |

## 2. Is two seeds enough? (power, no directions)

Task-clustered bootstrap SD of each deciding statistic (2,000 replicates, PREREG weights).
Projection: in the 113 matched A40 episodes, ~80% of the condition-specific variance is
seed-to-seed noise (same-cell cross-seed correlation 0.52; between-condition correlation within a
seed 0.43), so SD(k seeds) ≈ SD(1) · √(0.2 + 0.8/k). That estimate rests on 9 airline tasks with a
hardware change, so treat it as rough.

| Statistic (hypothesis) | SD, 1 seed (pp) | 2 seeds | 3 seeds | What a verdict needs with 2 seeds |
|---|---|---|---|---|
| A2 L3 − L2 @0.5 (H1a) | 4.6 | 3.6 | 3.2 | margin arm: point Δ ≲ 2–3 pp (CI upper bound < 10); disconfirm: Δ ≳ 8–10 pp |
| A7 G(0.3) − G(0.7) (H1b) | 4.7 | 3.6 | 3.2 | gap difference ≳ 8–10 pp |
| A8 L4 − best single (H4) | 2.4 | 1.9 | 1.7 | margin arm passes if shortfall ≲ 6 pp |
| A9 interaction I (H2) | 1.5 | 1.2 | 1.0 | well powered: I ≳ 3 pp is significant; I < ~2.5 pp disconfirms |
| B1/B2 share missing (H3a) | 2.1–2.5 | 1.6–1.9 | 1.4–1.7 | ≳ 4–5 pp |
| B4 confusion L3 − L2 (H3b) | 1.8 | 1.4 | 1.2 | ≳ 3.5–4 pp |
| Π1 L0 − L1@0.3 (precondition) | 4.0 | 3.1 | 2.7 | ≥ 10 pp point with CI above 0 |

H2, H3a, H3b, H4 and Π1 are adequately powered with two seeds. **H1a and H1b are noise-limited**:
they rest on single-r contrasts, and a third seed narrows them by only ~12%.

Main source of noise: the user simulator samples at temperature 0.7, and the first user turn already
differs between conditions in 82/129 blocks (review i2). This weakens the pairing. Changing it
now would break comparability with seed 2, so it is a limitation, not a fix.

## 3. Validity risks for the write-up

1. **Summary cap.** On airline at r = 0.3 the summary may hold ~190 tokens. A "masking ≥
   summarization" result (H1a) is partly explained by this pre-registered cap (FP2 §2.3). Report
   it as a limitation with T12. A domain split (retail caps mostly 512) can be fixed **now**,
   blind, as an exploratory analysis.
2. **Framing (U12).** Already triggered by process data; write the paper around recovery cost
   (re-lookups, tokens) with H2 as the lost-memory test.
3. **B1 zero-call blocks** (6%): ties in every paired contrast, shrinking effects toward 0.

## 4. Decisions to lock before unblinding

1. **B1:** amend to exclude any (task, seed) block whose simulator first turn is a termination
   token in any condition, applied to all conditions, results reported with and without
   (recommended); or keep as PREREG says. Seed-1 job 3679358 starts with the first-turn probe.
2. **Seed 3:** costs ~4 SU of DeltaAI's 96 (seed 2 took one 2 h job). Recommended rule, fixed
   now: run seed 3 if seed 1 is complete by 2026-11-30; the analysis uses every complete seed.
   No outcome can change this rule. Needs an amendment (spec §2 said no third seed).
3. **Exploratory cap split:** pre-commit the H1a contrast by domain / by cap < 512 as exploratory.
4. **Code before the analysis run (no outcome needed):** B2 (`stats.complete_seeds` must judge
   completeness against the global task set), PREREG §8 analyses (M3; §8.4 now decides framing),
   multi-folder `--run` (m7).
5. Still open from the morning review: M1 amendment A2 (seed order, G3), M2 lexicon hand-check.
