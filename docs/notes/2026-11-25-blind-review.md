# Blind review of the sweep data, protocol and deliverable (2026-11-25)

**Scope.** Seed 2 (complete: 1,677 episodes, DeltaAI job 3678714, GH200) and seed 1 so far (113 episodes, Delta job 24488165, A40), plus the protocol records, the analysis pipeline and the FP4 deliverable. Requested by the user after seed 2 finished; approach and blinding approved by the user.

**Blinding.** No accuracy, success, reward or correct-write numbers by condition were computed or read. Termination and process counts are pooled across conditions; a condition is named only for a hard defect. The pipeline dry run ran on a scratch copy, reported only counts and errors, and deleted its outputs. One slip: the cross-checker saw the `reward` field of one zero-call episode (retail_18 L0), which follows trivially from an episode with no agent turn; nothing was tabulated.

**Method.** Four read-only reviewers in parallel (data integrity, protocol records, pipeline dry run, deliverable gaps), then a fifth reviewer re-checked every finding against the files and investigated the zero-call episodes. Scratch evidence: `scratchpad/review2/` of the session (not committed).

## Verdicts

- **Seed-2 data: complete and clean.** 1,677/1,677 ids, 3 files each, one `meta` and one `end` per trace, 0 duplicates, 0 retries, 0 locks or partial files, all 5,037 files byte-identical between DeltaAI, the fp4 worktree and PR #14. Terminations: user_stop 1,559, max_steps 115, too_many_errors 3; **0 exception, 0 context overflow** (PREREG §9.3/U13 holds). Commit `5792e68`, clean tree, model revision and budgets hash as pinned; GPU recoverable from `attempts.csv` (`gh095`).
- **Seed 1 so far: clean** by the same checks (113 episodes, 8 complete airline blocks, airline_18 partial 9/13).
- **Evaluator: works** on both seeds and on a merged folder (columns match `docs/evaluation-csv.md`, 0 `has_l0` gaps, 0 exclusions). Tests: 1,029 passed.
- **PR #14 (seed-2 results): fit to merge on data grounds**, after the documentation items B/M below that touch it (D52 reference, D53 wording) are settled.

## Findings

Severity: **B** = must be settled before any outcome is looked at; **M** = major, before the final analysis or deliverable; **m** = minor; **i** = info.

| # | Sev | Finding | Evidence | Fix options |
|---|---|---|---|---|
| B1 | B | **101 seed-2 episodes (6.0%) have no agent turn.** The user simulator answers the fixed greeting with `###OUT-OF-SCOPE###`. Retail 5, 18, 21, 22, 53, 63, 111: all 13 conditions; retail_55: 10 of 13 (the three L4 episodes escaped). | Cross-check `zero.py`. None of the 8 tasks tells the user to stop; τ² reference runs: 0/1,824 first-turn OOS (0/128 for these tasks); pilot, smoke, canaries, seed 1: 0. The simulator prompt is identical across conditions; τ² sends the episode seed (2) at temperature 0.7, so the draw repeats across conditions. Cause (seed draw vs GH200 numerics) not separable yet. PREREG §11.5 keeps simulator errors; no rule excludes these blocks. | (1) Keep them as PREREG says; report the count (they are ties in paired contrasts, except retail_55). (2) Before unblinding, add a process-only rule by amendment: exclude any (task, seed) block whose simulator first turn is a termination token in any condition, for all conditions; report with and without. (3) Re-running with the same seed likely repeats the draw; changing the seed breaks the design. A single seed-2 first-turn request for retail_18 on an A40 would tell seed from hardware. |
| B2 | B | **Analysis pools a partial seed.** `stats.complete_seeds` judges a seed complete against the tasks present in that seed, so a partial seed 1 enters the contrasts that avoid its missing cells (A1, A2, rho, E1, B1, pi1 on the dry run). | `analysis/study/stats.py:228-237`; PREREG §4.6 ("complete for the included tasks"). | Judge completeness against the global task set (manifest minus excluded blocks); add a test with a partial seed; or analyse only after seed 1 is complete. |
| M1 | M | **Seed 2 ran before seed 1 and gate G3 was not run.** Spec §6.8 and D24 put seed 1 first; PREREG §9.4 runs G3 before seed 2. No record or deviation. | `docs/superpowers/specs/2026-11-19-fp4-design.md:224`; PREREG L437-439; beads `fp4-2fo.2` open. | New deviation (D54) + PREREG amendment A2: seed order, G3 not applicable (separate allocation, all 13 cells run), a replacement check for the remaining seed-1 cost at real rates, and the rule if seed 1 cannot finish. |
| M2 | M | **Lexicon hand-check never done** (PREREG says before approval; G2's request gate relied on it). | PREREG L47-48, L430 `__/30`; handcheck sheet blank; `fp4-1ey.5` open. | User does the 30-row check now (reference data only, blind-safe); record k/30 by amendment; fix in advance what happens if k < 27. |
| M3 | M | **Four PREREG §8 analyses are not produced** (8.1 matched-only, 8.2 own-trace provenance, 8.4 re-fetch framing, 8.5 dependence subset). The CSV columns exist. | `analysis/study/` has no code for them. | Implement before the final run; any one cut must be a deviation, not silently dropped. |
| M4 | M | **Hardware within seed 1.** D53 says each condition and its L0 run on the same hardware class; under D52 A40 and A100 jobs can split one seed-1 block. True today (all 113 on A40), not guaranteed. | DEVIATIONS D52/D53. | Correct D53; record GPU per episode in the analysis; sensitivity on single-GPU blocks; or run all of seed 1 on one GPU type. |
| M5 | M | **Blinding hazard in the committed data.** `reward` is in every `result.json`, the trace `end` records and `attempts.csv`. Anyone browsing PR #14 sees outcomes. | Files in `results/*`. | Tell teammates; keep analysis decisions (B1, B2, M1, M2) fixed before anyone opens them. |
| M6 | M | **Spec §8 artefacts missing:** `results/<run>/prompts/` (rendered user-simulator prompt, etc.). | Spec §8; beads `fp4-7u7.9`. | Add before submission; it also lets B1 be audited. |
| m1 | m | PR #14 adds D53, which cites D52; D52 is not on main. | PR #14 diff. | Put D52 in PR #14, or merge the seed-1 PR first. |
| m2 | m | G2 record: DRAFT rows (timeout, four canary rows) never approved; canary rows read the pre-D49 `canary/`, not `canary-d49/`. | `g2.md` L14-19, L43. | Approve, or mark advisory and note canary-d49. |
| m3 | m | G1 record names the Qwen3-32B-FP8 simulator that D45 replaced. | `g1.md:3,10`. | One-line addendum. |
| m4 | m | No record of the `accounts` balance before each sweep submission. | PREREG L444; `run.json` lacks it. | Log balances (both allocations) per submission from now on. |
| m5 | m | D53 lacks job id, 2 h `ghx4-interactive`, STOP_AFTER 6600, 3.5 SU, GPU string; D41/D47 lack "superseded by" notes. | DEVIATIONS. | Add. |
| m6 | m | Stale docs: README and results README point to `results/sweep/core-qwen3-8b`; FP3_STATUS dated 11-23; ARCHITECTURE says "not run yet"; no README per run folder; seed-2 folder 51 MB vs the 50 MB note. | README.md:77-83 etc. | Update in the deliverable pass. |
| m7 | m | Pipeline gaps: no multi-folder `--run`; a partial-seed-only run crashes with `PairingError`; GEE gets all rows while figures get complete seeds only; trace meta has no host/GPU. | figures.py:223-225; `__main__.py:117`. | Fix with B2; document how seeds are merged. |
| m8 | m | D52 promised a check for one `end` per trace and duplicate `done` rows; no code does it (the data pass a one-off check). | trace.py:99. | Add the check to the collect step. |
| i1 | i | Summarizer replies hit the length cap in 74% of calls (seed 2: 1,018/1,372; seed 1: 154/219). | trace `summarizer_call.finish_reason`. | Known with D49; report in T12. |
| i2 | i | First user turn differs across conditions in 82/129 seed-2 blocks (temperature 0.7, batch numerics). | Cross-check. | Report as within-block noise. |
| i3 | i | τ² "Error in golden actions" warnings (172 in seed 2; 13 are the known retail_64 defect). | slurm `.out`. | Route to the U17 gold-defect review. |
| i4 | i | Canary episode ids equal seed-1 ids (separate folders, not mixed). | pilot `canary*/episodes`. | Never copy canary files into the sweep folder. |

## Deliverable gaps (Dec 7)

MUST: seed 1 complete; seed merge + collect step; final eval and analysis (after B2); PREREG §8 analyses (M3); one episode hand-graded against the code (`fp4-5e8.5`); prompts (M6); reproduce check and PR to main. SHOULD: leaf annotation (150 leaves, κ; teammates), failure sample and 20-episode simulator spot-check (teammates, after eval), extra figures, docs refresh (m6), beads updates. Cut order follows the spec §12; a cut pre-registered analysis is reported as a deviation.

## Decisions for the user

1. B1: keep the zero-call blocks, or add the process-only exclusion rule by amendment before unblinding (and whether to spend one A40 request to tell seed from hardware).
2. Seed 1: A (all on DeltaAI), B (remaining 1,564 on DeltaAI) or C (stay on Delta), decided without seed-1 outcomes.
3. M1: approve the text of amendment A2 / D54.
4. M2: do the lexicon hand-check; fix the rule for k < 27.
5. m1: D52 into PR #14, or merge order.
6. m2: approve or downgrade the G2 DRAFT rows.
