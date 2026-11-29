# Full project review (2026-11-27)

**Scope.**
- Branch fp4: at 0014cfe when the review started, 3ecf5b9 after another session merged m8-m6, m3-sec8 and docs-cleanup during the review.
- The side branches.
- The data of seeds 1 and 2.
- PREREG, DEVIATIONS, the spec, the FP2 method and submissions, the gate records, notes and memories, the tracker, and the demo, checked only for facts.

**Method.**
- An end-to-end run (below).
- Seven parallel reviewers: harness, evaluator, analysis, PREREG/protocol, data, science, process.
- Two independent verifiers that re-derived every major claim from the raw files.

Outcomes by condition were read, as the user allowed; seed 3 has no data yet. Every finding has a beads ticket under epic **fp4-35k** (label `review-2026-11-27`, plus `bug`, `improvement-must`, `improvement-should` or `improvement`, and an `area:*` label). Each ticket holds the full evidence. This note gives the reasoning and points to the tickets.

## 1. Verdict in plain words

**The engineering is sound.**
- The pipeline reproduces from a clean clone.
- Grading and statistics are deterministic. An independent recomputation matches the pipeline to four decimals.
- Compaction is replayable message by message.
- The token counts equal what vLLM saw.

**The risk to the submission is elsewhere:**
1. **There is no paper.** FP4 is "repo and paper", it is due in 10 days, and no ticket tracked it.
2. **The story the data tell is not yet the story the documents tell.**
3. **The protocol has a few holes** that a grader can see:
   - no stopping rule for seed 3;
   - evidence files cited by PREREG A2 are not in git;
   - a precondition (Π2) that cannot fail.
4. **The process has become a loop** of reviews and amendments, and that loop is now crowding out the writing.

## 2. Next steps, in order (to Dec 7)

| When | Step | Ticket |
|---|---|---|
| Today | Freeze the protocol and stop review rounds; one writer session per branch | fp4-35k.17 |
| Today, before any seed-3 data | Amendment A4: seed-3 stopping rule (fixed date or completion), disclose both interim looks | fp4-35k.2 |
| Today | Commit the A2 evidence files (direction review, interim PDF, figures note) and the probe output | fp4-35k.3 |
| Today | Send the annotation sheets; record the κ < 0.8 fallback before κ is seen; give each teammate a paper section and a code area | fp4-35k.16 |
| Today | Clean up the tracker (needs your OK) and create paper, FP5 and FP7 issues | fp4-35k.14 |
| Today | Start the paper from `paper/fp2/` | fp4-35k.1 |
| Before seed 3 lands | A2-scan coverage check in the analysis | fp4-35k.11 |
| Seed 3 arrives (or the A4 cutoff) | collect → `make a2` → eval → final analysis at a pinned SHA; commit eval/, run.json, attempts.csv, analysis/ | fp4-35k.4 |
| With the final analysis | Per-domain and per-r reporting (pre-registered and missing); §8.4 framing in the report; Monte Carlo error for H3a; Π2 disclosure | fp4-35k.6, .5, .9, .8 |
| Paper | Domain split, the missing-write finding, the airline mechanism, cost, limitations, new literature | fp4-35k.7, .19, .34, .35, .36 |
| By 12-03 | Merge origin/main into fp4 (two docs conflict), then PR fp4→main; README Findings section; AI-use statement | fp4-35k.13, .18, .15 |
| By 12-04 | `make reproduce` on a clean clone (it passed today; repeat on the final SHA) | (existing fp4-7u7.6) |

## 3. End-to-end run (2026-11-27, laptop, no GPU)

| Step | Command | Result |
|---|---|---|
| Unit tests (fp4 + side branches) | `uv run pytest -q` | 1,175 passed, 6 deselected |
| Clean clone of fp4 3ecf5b9 | `git clone … && make setup && make test` | exit 0; τ² pinned at 96a3ef9; **1,186 passed** in 6 min |
| Budgets and firing replay | `make reproduce` | "REPRODUCED budgets: 129 tasks … REPRODUCED replay: firing 100.0%, request before first fire 98.6%" (both models) |
| Grade both seeds from raw traces | `make eval RUN=…seed2`, `…seed1-dtai` | exit 0; all 4 CSVs **byte-identical** to the copies in fp4 (which are untracked) |
| Analysis (primary) and the A2-kept sensitivity | `make analysis RUN="seed1 seed2" …` and `KEEP_A2=1 COMPARE_WITH=…` | exit 0; `hypotheses.json`, T1 and T9 **byte-identical** to the interim; "0 verdict(s) differ" |
| Collect integrity and prompts | `make collect`, `make prompts` | "integrity OK: 1677 traces"; prompts from 5792e68, "1677 trace metas match" |
| Live episode, qwen3.5:9b on Ollama | `harness.run --task 0 --policy L3 --r 0.5 --model ollama_chat/qwen3.5:9b …` | **crash** at the first simulator turn: `UserMessage must have either content or tool_calls`. See below. |
| Live episodes, qwen2.5 (README default) | `harness.run --task 0 --policy L3` / `L0` | both run end to end; L3 compacts once, summary 265 tokens; both end `too_many_errors`, reward 0 ("Order not found") |

**Root cause of the crash** (systematic debugging; no fix applied).
- Ollama runs qwen3.5 with thinking on. With `think:true` the reply has `content=''` and 731 characters of `thinking`; with `think:false` it answers normally (direct `/api/chat` test).
- The study turns thinking off only on the vLLM server (`slurm/serve_vllm.sh:22`). The harness has no setting for it.
- The study data are not affected: R1 counted 0 `<think>` in agent and summarizer output.
- The local and FP7 demo path is affected. Ticket fp4-35k.32.

**Merged seeds 1+2 verdicts** (primary, A2 applied, 3,198 episodes):

| Hypothesis | Verdict |
|---|---|
| H1a | inconclusive (margin arm holds, cost arm fails) |
| H1b | inconclusive |
| H2 | disconfirmed |
| H3a | disconfirmed (borderline, §6.3) |
| H3b | inconclusive |
| H4 | inconclusive |

The precondition is met.

**Gaps found by the run.**
- The seed folders in git have no eval/, run.json, attempts.csv or analysis (fp4-35k.4).
- Merging analysis-a2b gives five conflict files that are squash artifacts. The resolved tree equals fp4, so the branch is redundant (fp4-35k.41).

## 4. The one thing

**Reframe the paper around what the data robustly show, and stop presenting it as a policy horse race.** In one line:

> Compaction makes a service agent *skip* writes rather than fill arguments wrongly. The harm concentrates where the kept history no longer holds the customer's request. Above that point, the four policies are indistinguishable and save no tokens.

**Why this, and why it is supported:**

1. **The pre-registered scorecard has no story of its own.** It reads four inconclusive, one null-interaction disconfirmation (H2) and one borderline reversal (H3a).
2. **The robust effects are elsewhere.** Pooled L1–L4 minus L0:

   | Measure | Change | Ticket |
   |---|---|---|
   | Share of gold writes missing | +9.0 pp [4.2, 14.3] | fp4-35k.35 |
   | Wrong-argument | +1.5 pp [−2.2, 4.8] | |
   | Airline accuracy loss | 24.8 pp | fp4-35k.6 |
   | Retail accuracy loss | 4.3 pp | |

   In airline:
   - 87% of masking rounds fall back to truncation;
   - 38% of masking rounds replace the customer's turns with a stub, against 4% in retail;
   - compaction overshoots r·B in 63% of rounds at r = 0.3 (fp4-35k.7).
3. **The pre-registered framing rule already requires this.** PREREG §8.4 requires "cost of recovering compacted state" because the dependence share is 3.4% < 5% (fp4-35k.5).
4. **It also gives a clean contrast with the literature.**
   - Masking is not cheaper here (ρ = 1.08). The cause is short observations under a ~5k-token fixed prompt, which contrasts with Lindenbauer et al. 2025.
   - Salle et al. 2026, which is not yet cited, find that compaction is harmless when state is recoverable. Here the customer is the only store of the request (fp4-35k.36).

**What it costs.** About 1.5 days of analysis on data that already exists, with no GPU. The pre-registered verdicts stay, as a faithful confirmatory section. Everything else is labelled exploratory, which PREREG §12 allows.

**What not to do:**
- a second model;
- a fixed-simulator replay redesign;
- re-running the core with a looser budget;
- editing PREREG thresholds.

An optional kept-token tier (one seed's cost, ~3.5 SU) would separate "tokens" from "domain". Pre-register it before running, and run it only if it starts by about Dec 2 (fp4-35k.39).

## 5. Hidden loops and states

1. **Review → amendment → re-review loop.**
   - Since 11-24 there have been 10 "review" commits, 3 amendments in 3 days, and D40–D57 added between 11-21 and 11-27. The protocol docs now total 1,227 lines.
   - Paper lines added since 11-20: 0.
   - Each review creates fixes and D entries, which invite the next review. The "do one step, report, wait" preference makes every round need a user gate. (fp4-35k.17)
2. **Concurrent sessions write the same branch.**
   - During this review another session merged three branches into fp4 at the same second (reflog 00:10:47).
   - All sessions share one quota; a 2 h 46 m stall followed. (fp4-35k.17)
3. **The tracker is frozen at 11-24 and points agents at dead work.**
   - `bd ready` offers fp4-bzg, the P1 rental-GPU task that its own notes call "not needed".
   - Seeds 1 and 2, the hand-check and the integration task are done but still open.
   - The paper, FP5 and FP7 do not exist as tickets. (fp4-35k.14)
4. **Memory as an unblinding channel and a source of stale rules.**
   - A bd memory injected into every session holds the seed-2 verdicts. It is filed under the direction-review name, but the numbers come from the interim PDF.
   - A2's disclosure says only "accuracy by condition"; it does not mention the verdicts.
   - Two memory stores contradict each other on interactive partitions.
   - Several memories still describe the 11-21 world: no third seed, an A40-only sweep, rental GPUs. (fp4-35k.20)
5. **Process measures that cannot fail are read as reassurance.** Π2 = 98% (fp4-35k.8), the firing gate at 100%, and the request gate at 100%. All three are met by construction, because compaction fires at the agent's 2nd call.

## 6. Findings by area: what is wrong and why

**Protocol and the PREREG as a design**
- **Seed 3 has no stopping time.**
  - A2 adds seed 3 "if it is complete when the final analysis runs" with no date (PREREG.md:562-565).
  - It was added after a seed-2 scorecard with directions had been seen, and a seeds-1+2 full-verdict run exists that no amendment mentions.
  - Wrong because the team can pick between two answers (optional stopping). Fix: A4 (fp4-35k.2).
- **A2's timing evidence is not in git.**
  - Two of the cited files have 0 commits on any branch; the third is only on analysis-a2.
  - Wrong because "proposed before unblinding" cannot be checked (fp4-35k.3).
- **Π2 is vacuous under D31.**
  - 98.2% of decisions are "under pressure", but only 13.5% lack a gold value in view.
  - Wrong because §6's own rationale implies the second reading, which fails 25%.
  - Keep the verdicts, since D31 predates the data, and disclose (fp4-35k.8).
- **Design weaknesses to disclose** (fp4-35k.19):
  - the 10 pp margins are larger than every best-minus-worst gap (4.5–5.6 pp);
  - there was no power analysis before locking, and H1b is untestable at this n;
  - the cost predictions cannot be disconfirmed (H4's ρ₄ CI [1.008, 1.215] still gives "inconclusive");
  - no deviation records that compaction fires at call 2;
  - D45, D55 and D57 changed PREREG-level items as deviations, not amendments.
- **No U17 gold-defect record exists** for the 172 golden-action warnings: 159 are reads, 13 are retail_64 (fp4-35k.21).

**Evaluator.** The code implements its definitions correctly; every hand-graded label agreed. Some definitions do not measure what their names say:
- the H2 "dialogue" stratum is 70% user echoes of record values (fp4-35k.24);
- H3b "confusion" is automatic for payment and variant arguments (fp4-35k.25);
- "re-asks" are user restatements (fp4-35k.27);
- two kinds of false wrong-argument labels: $0 payment IDs and extra flight keys (fp4-35k.26);
- a τ² bug makes retail success depend on item order in 5 tasks. Reproduced directly, 6 seed-1 episodes affected (fp4-35k.10).

**Analysis**
- H3a's verdict holds at only 4 of 11 bootstrap seeds (fp4-35k.9).
- Per-domain and per-r reporting and the §5.4 descriptives are pre-registered but missing (fp4-35k.6).
- The §8.4 framing is not used by the report (fp4-35k.5).
- The §8.5 subset is selected on L0 failures (fp4-35k.28).
- The GEE does not follow §8.6 (fp4-35k.29).
- Report text claims beyond its CIs (fp4-35k.30).
- numbers.tex lacks the paper's macros (fp4-35k.31).
- Nothing checks that A2 was scanned for seed 3 (fp4-35k.11).

**Harness**
- The airline regime: overshoot, re-firing, truncation fallback, no overshoot counts (fp4-35k.7).
- D20's stated effect is false: L4 folds agent text in 87% of tool-call messages (fp4-35k.23).
- The local path, covered in §3 (fp4-35k.32).
- Resolved vLLM engine config is not logged, and the seed fixes the simulator only up to numerics (fp4-35k.33).
- Smaller items: fp4-35k.42–.45.

**Data**
- Integrity is clean in every folder; provenance is pinned to 5792e68.
- The A2 entries match an independent first-turn scan exactly.
- The demo's numbers match the data.
- Missing from git: fp4-35k.4.
- Hygiene: fp4-35k.40 and .46.

**Deliverable and process**
- AI-use statement (fp4-35k.15).
- Team involvement (fp4-35k.16).
- README findings (fp4-35k.18).
- Merge main (fp4-35k.13).
- Branches (fp4-35k.41).
- Seed-3 operations (fp4-35k.12). The queued job passes `RUN_NAME` and `EXPECT_SHA` correctly (`cycle.sh:14`).

## 7. Decisions checked and found correct (and why)

- **PREREG frozen before data.** Draft 8cda67f (11-20), frozen ee1160d (11-21), before the smoke run (11-23) and the pilot (11-24). The body is byte-unchanged since; every later diff only appends to §14.
- **Rule A2 is unbiased.**
  - It acts per block, before any agent call. The simulator's first input is identical across conditions (verified in code).
  - It was proposed in a committed review (a1403aa, 11-25 14:14) before unblinding.
  - Verdicts are identical with the blocks kept.
- **Exclusions.** The 12 A2 blocks and 156 episodes match two independent scans.
- **Budgets.** All 3,354 traces match `budgets/qwen3.5-9b.json` (sha 21f45adf, as PREREG pins). Cap = min(512, ⌊0.25·r·B⌋) in 387/387 cells.
- **Token counting is exact.** The harness count plus the template equals vLLM `prompt_tokens` in 530/530 sampled calls.
- **Compaction is deterministic.**
  - All 27,345 non-L0 views were reconstructed, with 0 mismatches.
  - 0 orphan tool results and 0 views without a user turn.
- **Thinking is off for all roles; sampling is as recorded.** Agent and summarizer at T 0, simulator at T 0.7, D55. The seed reaches the agent and the simulator.
- **No silent failures.** 0 summarizer failures, 0 retries, 0 timeouts, 0 overflows. The largest prompt is 34.6k + 2,048 < 40,960.
- **Statistics match PREREG §4–§7.** Bootstrap (seed 20261207, 2,000 replicates, stratified 26/103), CI and p formulas, Holm families, r-pooling and each decision rule. Every adjusted p was re-derived by hand. All verdicts follow from the numbers.
- **The H2 L0-run stratum is pre-treatment** for the L2–L3 contrast.
- **Write/read tool classification** equals τ²'s `ToolType.WRITE` in both domains.
- **Evaluator vs τ² reward.** They agree on 96.9% of episodes. Every disagreement has a named cause.
- **D28 (extra list items) is right.** All 43 such writes have db_reward 0.
- **Seed-3 code is identical to seeds 1–2.** 7a71618 differs from 5792e68 only in the manifest seed list and its test.
- **D54 keeping the 113 A40 episodes apart is justified.** A40 and GH200 first messages agree in only 49/113 episodes.
- **G3 waiver is harmless.** Separate allocation; 3.4–3.5 SU per seed.
- **Literature.** All seven 2025–2026 papers the science reviewer cited exist, with the stated authors (web-verified). Three of them are not yet cited.

## 8. What could not be verified

- **Seed 3:** no data yet. Job 3684152 has been pending since 11-26 17:34.
- **The direction review and interim PDF:** only their file mtimes date them.
- **Whether anyone saw seed-1 outcomes** before A2 was approved.
- **The DeltaAI environment** against the locks, and the raw probe output (cluster only).
- **The demo's per-message details** beyond the numbers checked (`data.js` is not tracked).
- **κ, the 20-episode simulator spot-check and the teammates' annotation:** not started.

Review artefacts (scripts and outputs) are in the session scratchpad under `review-R1` … `review-R7`, `verify-A`, `verify-B` and `e2e-*.log`. They are not committed.
