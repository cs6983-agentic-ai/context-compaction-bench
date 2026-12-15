# A5 (registered 2026-12-02): Airline at step cap 88 (critique F1, R1)

Amendment A5 to `PREREG.md` §14, kept in this file (the filename keeps "DRAFT" so existing
links work). Registered by the investigator's commit on 2026-12-02, before any seed-4–6 job was
submitted. It changes nothing in the registered sections or amendments A1–A4.

- **Purpose.** In seeds 1–3, airline accuracy drops 23.1 pp [13.9, 33.2] under compaction
  (T19 D1, L0 − mean(L1–L4), r-pooled), and about 62% of that drop sits in episodes that end at
  the 44-step cap (`docs/CRITIQUE.md` F1). In those capped compaction episodes, 98.6% of
  re-lookups re-fetch information compaction had hidden, so compaction did lose state; the open
  question is whether the agent wins it back given more steps. A5 asks whether the loss
  **recovers with more steps** or **persists at 2× steps** (cap 88). These are not "step budget"
  versus "lost state": a loss that persists at 88 may need more than 88 steps or may never
  recover, and this run cannot tell which. The headroom bound at 88 (below) says how much a
  still larger cap could change.
- **Design.**
  - Manifest `manifests/airline-cap88-qwen3.5-9b.json`: `manifests/core-qwen3.5-9b.json` with
    `max_steps` 88, airline only (26 tasks) and seeds 4, 5, 6. Same 13 conditions, model,
    revision, simulator, budgets (sha256 `21f45adf…`), preflight and code path:
    26 × 13 × 3 = **1,014 episodes**.
  - **Cap-44 view of the same episodes.** `max_steps` is read only by τ²'s stop check; the
    harness passes it through (`harness/episode.py:266`). The agent, simulator and compaction
    never read it. So each cap-88 transcript up to step 44 is the transcript a cap-44 run would
    have produced. Each episode is re-scored as τ² would have ended it at cap 44, into
    `<run>/eval-cap44/` (same CSV schema as `<run>/eval/`). The re-score copies both of τ²'s
    stop-check rules. The check is skipped while a tool response is pending
    (`orchestrator.py:741`), so the cut falls at the first step ≥ 44 that does not await the
    environment. A natural stop on step 44 is labelled `max_steps` (`:744–746`). Only the
    writes made by the cut count.
  - **Cap-only confound.** The 1,200 s wall-clock timeout (`harness/tau2_adapter.py:25`) can
    end a long cap-88 episode that the step cap would otherwise have let finish. Timeout counts
    are reported at both caps.
  - Exclusions: §11 rules as registered. Rule A2 is applied to seeds 4–6 by the same generator
    (`analysis.study.first_turn`), written to `analysis/study/exclusions-cap88.json`, not to the
    registered `exclusions.json`. A2 reads only the first simulator message, which precedes any
    step, so the same blocks leave both caps.
  - **Complete seeds.** A seed counts only if it is complete in all 13 conditions over the 26
    airline study tasks, apart from excluded blocks. An incomplete seed is dropped and named in
    the output. With fewer than 2 complete seeds, A5 is not run.
  - **Seeds 1–3 are not pooled into the primary contrast.** It is within-run and paired: the
    same seed-4–6 episodes at both caps. Seeds 1–3 enter only the consistency check.
- **Statistics.** These use the task-clustered bootstrap of §4 (`stats.py`: 2,000 replicates,
  seed 20261207). One weight matrix over the 26 airline tasks serves every input, so all
  differences are paired by task. Bounds are 95% percentile bounds.
  - D = Acc(L0) − mean accuracy over L1–L4, r-pooled (T19 D1, `analysis/study/domains.py`
    `_drop`), at cap 44 and cap 88.
  - Headroom H = mean of capped · n_missing / n_gold, for L0 and for L1–L4 r-pooled: the
    accuracy a larger cap could add at most if every missing write of a capped episode were
    made correctly. In seeds 1–3, H = 24.2 pp [14.8, 34.2] for L1–L4 and 1.3 pp for L0
    (`results/cap-curve-2026-11-29`).
  - **Recovery fraction G = (D(44) − D(88)) / (H_comp(44) − H_L0(44)).** Only episodes capped
    at 44 can change, so D(44) − D(88) is what cap 88 recovered, and the denominator is the most
    it could recover. G = 0: nothing recovered; G = 1: the drop closed as far as filling missing
    writes allows.
  - **Late writes.** A late write is a gold write the cap-88 scoring matches to a write call made
    after the cap-44 cut (its `agent_call_index` ≥ the episode's write-call count at 44; the cut
    keeps a prefix of the calls). E = the wrong-argument rate among L1–L4 late writes minus
    L0's wrong-argument rate among all its writes at 88. This replaces a pooled rate rise, which
    the ~1,021 writes unchanged between the caps would dilute.
  - Reported, no verdict role: Δ = D(88) − 0.5 · D(44), D(88)/D(44), D(88) − D(44), the pooled
    wrong-argument rise R (T20 `wrong_given_matched`, 88 − 44), the share of episodes ending at
    the cap per arm (L0, each of L1–L4, L1–L4, L1+L2) at both caps, H at 88, and the headroom
    bound at 88: the drop at any larger cap lies between D(88) − H_comp(88) and
    D(88) + H_L0(88) if capped episodes only ever fill missing writes.
- **Decision rule.** The first matching outcome applies.
  1. **Inconclusive** if the lower bound of D(44) ≤ 0: no drop is shown to explain.
  2. **Recovers with more steps** if the lower bound of G > 0.5 *and* the lower bound of E ≤ 5 pp:
     more than half of the recoverable loss is confidently won back, and the late writes are not
     confidently misfilled more than 5 pp beyond L0's rate.
  3. **Loss persists at 2× steps** if the upper bound of G < 0.5: less than half is won back even
     with twice the steps. This does not say the loss is permanent (see Purpose).
  4. **Mixed** otherwise: recovery near half, or recovery whose late writes misfill. Report the G
     and E intervals descriptively.
  - **Why intervals, and four outcomes.** A rule that halves point estimates fires about 25% of
    the time when the true ratio is 0.6. A rule that falls back to "persists" whenever it does
    not fire treats absence of evidence as evidence. Each conclusion here needs its own bound.
  - **Why G and not Δ (simulation below).** The earlier draft used Δ = D(88) − 0.5 · D(44). Its
    CI carries half of D(44)'s between-task spread (±~10 pp), so Δ's CI is about ±5–9 pp and the
    rule lands in "mixed" for most true recovery fractions. G's numerator is a paired change
    that only capped episodes can move, and its denominator moves with it over tasks, so G is
    much tighter. The 0.5 threshold keeps the original question (is more than half recovered?):
    in seeds 1–3, D(44) ≈ H_comp − H_L0 (23.1 vs 22.9 pp), so G > 0.5 ⇔ Δ < 0 at the point.
  - **Why E's lower bound.** Requiring E's *upper* bound < 5 pp (the earlier draft's form)
    blocks "recovers" in nearly every simulated clean recovery: L0 has only ~120 airline writes,
    so E's CI is about ±11 pp. The guard therefore vetoes recovery only on evidence that late
    writes misfill (E's lower bound > 5 pp). It catches large misfilling only: when late writes
    misfill at L1–L4's seeds-1–3 rate (8 pp above L0), it rarely fires.
- **Operating characteristics** (`python -m analysis.study.a5_sim --reference <seed 1–3 eval
  folders> --sims 200`; 200 simulated runs per cell, from seeds 1–3). Each run draws seeds 4–6 as whole (task, seed) blocks from seeds 1–3, then lets
  every capped episode in both arms make each missing write correctly with probability f (late
  writes misfill at L0's rate, 15.6%). "Per write": independent writes (narrowest CI). "Per
  task": each task recovers fully with probability f, else not at all (widest CI). Percent of
  runs per verdict; "inconclusive" was ≤ 2% in every row.

  | f | per write: G rule | per write: Δ rule | per task: G rule | per task: Δ rule | G CI ± (write, task) |
  |---|---|---|---|---|---|
  | 0 | 0 / 100 / 0 | 0 / 100 / 0 | 0 / 100 / 0 | 0 / 100 / 0 | 0.00, 0.00 |
  | 0.25 | 0 / 98 / 0 | 0 / 58 / 40 | 0 / 52 / 47 | 0 / 40 / 59 | 0.05, 0.21 |
  | 0.5 | 5 / 6 / 90 | 0 / 0 / 100 | 4 / 3 / 92 | 1 / 1 / 98 | 0.06, 0.26 |
  | 0.75 | 100 / 0 / 0 | 25 / 0 / 75 | 50 / 0 / 49 | 19 / 0 / 80 | 0.05, 0.21 |
  | 1 | 100 / 0 / 0 | 97 / 0 / 3 | 99 / 0 / 0 | 96 / 0 / 3 | 0.00, 0.00 |

  Cells: % recovers / persists / mixed. With late writes misfilling at L1–L4's rate (23.7%),
  every cell moves by at most 6 points, so the guard rarely fires on an 8 pp excess.
  - **Reading.** The G rule decides correctly in ≥ 96% of per-write runs at f ∈ {0, 0.25, 0.75,
    1}; the Δ rule says "mixed" in 40% of runs at f = 0.25 and 75% at f = 0.75. If recovery
    clusters by task, G's CI widens to about ±0.22 and f = 0.25 or 0.75 resolves in about half
    of runs; the Δ rule is no better in any row. At f = 0.5 both say "mixed" (by design), and
    each wrong verdict there stays ≤ 6%. The real run will lie between the two modes.

- **Secondary (no verdict).** At both caps and their difference: L3 − mean(L1, L2) accuracy,
  r-pooled (whether summaries keep state or only thrash less); the share of episodes ending at
  the cap per policy, for L1–L4 and for L1+L2; H; the termination split (share of each
  termination reason per policy); and timeout counts.
- **Consistency check** (not a validity test). The cap-44 re-score of seeds 4–6 should resemble
  seeds 1–3, where the airline drop is 23.1 pp and the L1+L2 cap rate 37.4%.
  - The bootstrap gives the difference, cap-44 seeds 4–6 minus seeds 1–3, for D and for the
    L1+L2 cap rate. It uses the same task-paired weights, with the registered exclusions for
    seeds 1–3.
  - It is "consistent" if both 95% CIs contain 0. With 3 seeds against 3, the CI is about
    ±12 pp for D and ±5 pp for the cap rate (seed-to-seed variance within tasks, seeds 1–3), so
    it flags only drift of about 17 pp in D or 7 pp in the cap rate (80% power). Passing it does
    not show the runs are equivalent; no equivalence margin that narrow is testable here.
  - If it is inconsistent, the A5 verdict is still computed and reported, but only as a
    within-run exploratory result. It is not used to reinterpret the seeds-1–3 drop, and no
    seeds are added, pooled or re-run to repair it.
- **Input checks.** No step column is exported, so the inputs are checked through outcomes:
  - both caps hold the same episodes;
  - every episode ending at the cap at 88 also ends at the cap at 44;
  - every episode that ends before the cap at 44 has the same termination and write counts at 88.
  Swapped or mismatched inputs fail and A5 is not computed.
- **Scope.** A5 explains F1. It changes no hypothesis, verdict, threshold, margin, contrast, Holm
  family, exclusion rule, bootstrap seed or replicate count of the registered analysis.
- **Analysis.** `python -m analysis.study.cap_compare --cap44 <run>/eval-cap44 --cap88 <run>/eval
  --reference <seed 1–3 eval folders> --out <run>/cap-compare --exclusions
  analysis/study/exclusions-cap88.json`. It computes all of the above and writes
  `cap_compare.csv` and `cap_compare.md`. Run with the seed-1–3 eval folders as every input, it
  gives D = 23.1 pp [13.9, 33.2] at both caps, G = 0, no late writes, H_comp = 24.2 pp and a
  bound at 88 of −1.1 to 24.4 pp. Each eval folder needs `agent_writes.csv` and
  `gold_writes.csv` beside `episodes.csv`.
- **Data seen when this draft was written.** All seed-1–3 outcomes (final analysis 2026-11-28,
  critique 2026-11-29). No seed-4–6 episode exists.
