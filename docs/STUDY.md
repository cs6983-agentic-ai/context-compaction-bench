# Study details

The full numbers, pipeline and runs behind the [README](../README.md). Abbreviations (H1a–H4,
Π1/Π2, A2, A4, E1/E2) are defined in [`analysis/study/PREREG.md`](../analysis/study/PREREG.md).
T-numbers are the analysis tables in
[`results/final-2026-11-28/analysis-primary/tables/`](../results/final-2026-11-28/analysis-primary/tables/);
"T19 D8" is contrast D8 in table T19, not a DEVIATIONS entry. *Exploratory* marks results added
after the seed 1–2 looks; they have unadjusted CIs and no verdict.

## Findings

Final confirmatory analysis (PREREG A4): Qwen3.5-9B, seeds 1–3, 4,810 episodes after rule A2.

| Hypothesis | Verdict | Deciding number (95% CI) |
|---|---|---|
| H1a summarization vs masking, r = 0.5 | Inconclusive | accuracy L3 − L2 +2.0 pp [−3.2, 7.5], inside the 10 pp margin; but masking is not cheaper: ρ = 1.03 [0.91, 1.18] (needed ≤ 0.75) |
| H1b gap larger at r = 0.3 than 0.7 | Inconclusive | gap difference −1.5 pp [−5.8, 5.0] |
| H2 masking/summarization crossover | Disconfirmed | interaction I = −2.7 pp [−5.4, −0.2], upper bound below 5 pp |
| H3a more missing writes than masking | Inconclusive | L1 − L2 −1.4 pp [−4.2, 1.4]; L3 − L2 −4.2 pp [−7.7, −0.7], Holm p 0.105 |
| H3b summarization confuses customers most | Inconclusive | L3 vs L1/L2/L4: +1.1, +0.8, −0.9 pp, every CI includes 0 |
| H4 hybrid within 10 pp and ≥ 10% cheaper | Inconclusive | shortfall +1.7 pp [−1.8, 5.5], inside the margin; but ρ₄ = 1.07 [1.00, 1.17] (needed ≤ 0.90) |
| Precondition Π1 / Π2 | Met (Π1 narrowly) | Π1: L0 − L1(r = 0.3) = 10.4 pp [5.8, 15.0] vs ≥ 10 pp; Π2: 98.0% [96.8, 98.9] of gold-write decisions under pressure vs ≥ 25% |

- **Accuracy drop** (contrast D1 in T19, exploratory: the "vs L0" family, PREREG §12, `analysis/study/domains.py`, added on 2026-11-27 after the seed 1–2 looks and before the seed-3 results; no verdict): airline loses 23.1 pp [13.9, 33.2]; retail 3.4 pp [−0.5, 7.1]. Pooled, full history (L0) 68.2% and compacting policies (L1–L4) 60.7%, a drop of 7.5 pp [4.1, 11.4].
- **Missing, mostly; misfilling not ruled out:** the share of missing writes rises 8.9 pp [5.3, 13.2]; the share with a wrong argument changes +0.2 pp [−2.9, 3.2]. A write never made cannot be wrong, so the unconditional share understates misfilling. Among writes made (outcome-selected), the wrong-argument rate is 15.8% [11.9, 20.4] under L0 and 18.0% [14.0, 22.5] under compaction (T20), +2.2 pp [−1.5, 5.7]; in airline +8.1 pp [−3.5, 19.0] (T19 D8, exploratory).
- **Tokens:** at the pre-registered full price (every token counted; the pricing is pre-registered, the contrasts T19 D4–D7 are exploratory), pooled tokens per success are not lower under compaction: L1–L3 are +12.4k to +15.3k over L0 (CIs include 0), L4 +28.8k [7.1k, 52.7k]; in airline +131.5k to +260.0k (T22); retail L1 and L2 save about 27k (−27.2k [−54.0k, −4.6k], −27.5k [−51.6k, −6.1k]). Tokens per success also rise when fewer tasks succeed, which counts the accuracy loss a second time. Sensitivity only (T22, exploratory, no verdict): pricing cached prompt tokens at 0.1×, every policy costs more than L0 (+20.1k to +48.5k, all CIs above 0), because compaction breaks the prompt cache: 83.5% of prompt tokens are cache hits under L0, 64.7–76.0% under L1–L4.
- **H2 caveat:** the sign depends on how values are labelled. With the post hoc run-independent instruction label, I = +0.9 pp [−2.4, 4.2] (T24). Neither label shows the ≥ 5 pp crossover.
- **Interim vs final:** at seeds 1–2, H3a was disconfirmed (L3 − L2 −4.9 pp, Holm p 0.045); with seed 3 it is inconclusive (Holm p 0.105). The other verdicts did not change, and keeping the A2 blocks changes none.

### Scope and caveats

What the registered numbers do and do not cover. Every number here is in a file in this
repository (named in each bullet); none is a verdict.

- **What was tested.** Early, tight-window compaction of short service dialogues, not long conversations. The kept windows r·B were 429 to 16,043 tokens, median 1,283 in airline and 5,595 in retail ([`budgets/qwen3.5-9b.json`](../budgets/qwen3.5-9b.json)), against a 40,960-token context (`numbers.tex`, `ContextWindow`). In retail, r·B is smaller than the preloaded records P for all 103 tasks at every r (same file), so the first compaction round deletes preloaded records, and retail L1–L4 episodes average 1.17 compaction rounds [1.11, 1.25] (T20; L3 summarizes rather than deletes). Retail compaction is mostly one deletion of the preloaded records.
- **Step cap.** Of the L1–L4 episodes with a missing write, 57.9% end at the 44-step cap in airline and 4.2% in retail (exploratory; `numbers.tex`, `MissingEndMaxStepsAirline` / `MissingEndMaxStepsRetail`). The 44-step cap is the study's own (PREREG §10; p99 of the reference runs' step counts, plus 1, DEVIATIONS D5). Being capped is itself an outcome of compaction, so this is not a counterfactual: under compaction the agent fails to reach or make writes, and whether it lost state or needs more steps is open.
- **Summary cap.** The summary is capped at C = min(512, 0.25·r·B) tokens. 1,705 of 2,076 L3 summarizer replies (82.1%) and 1,339 of 2,052 L4 replies (65.3%) stop at the cap (T12, summed over domains and r). "Summarization" in this study means capped 9B summaries.
- **Dependence threshold.** The registered 4k threshold (4,000 tokens) is above 23 of the 26 airline budgets B (`budgets/qwen3.5-9b.json`). The dependence share, measured in L0 episodes, is 5.8% [2.2, 9.7] in airline and 3.1% [1.9, 4.6] in retail (T15, by-domain split descriptive). The registered verdict (3.9%, below 5%) stands; "recovery cost, not lost memory" fits retail; for airline, whose interval spans 5%, it is not established.
- **Ranking policies.** No family-A or RQ3 contrast was Holm-significant. Both margin tests were (T1): E1, L3 is not ahead of L2 by 10 pp or more at r = 0.5 (Holm p = 0.006); E2, L4 is not behind the best single policy by 10 pp or more (Holm p < 0.001). The range tests A4–A6 have raw p ≥ 0.16. The registered policy contrasts A1–A8 were 1.5 to 5.2 pp in size, and their CIs are about ±5 pp (T1), too wide to rank differences smaller than 10 pp. No power analysis was done.
- **Loss by tokens kept** (`numbers.tex`, `LossKept…`; exploratory). Acc(L0) − Acc(L1–L4) on the same task and seed, by kept window r·B: ≤ 1k tokens 29.4 pp; 1–2k 17.5; 2–3k 5.8; 3–5k 2.5; > 5k 3.9. The bins are confounded with domain: airline is 87.5% of the ≤ 1k episodes and none of the > 5k ones.
- **Generality.** Every run is Qwen3.5-9B as both agent and user simulator, at a 44-step cap; nothing here shows the effects hold for other agents, simulators or caps.

Where to look: [`results/final-2026-11-28/analysis-primary/`](../results/final-2026-11-28/analysis-primary/) (`report.pdf`, `tables/` with verdicts in `T9_verdicts.md`, `figures/`, `numbers.tex`) and its [README](../results/final-2026-11-28/README.md); the interim look in [`results/interim-2026-11-27-seeds12/`](../results/interim-2026-11-27-seeds12/); the paper in [`paper/fp4/`](../paper/fp4/); the pre-registration in [`analysis/study/PREREG.md`](../analysis/study/PREREG.md).

Reproduce the primary analysis from the committed `eval/` CSVs (after `make setup`):

```bash
SEEDS="results/2026-11-25-core-qwen3.5-9b-seed1-dtai results/2026-11-25-core-qwen3.5-9b-seed2 results/2026-11-26-core-qwen3.5-9b-seed3-dtai"
make analysis RUN="$SEEDS" ANALYSIS_OUT=out/final-check   # compare with results/final-2026-11-28/analysis-primary/
```

The committed results were made at `a91ca57`. The current code reproduces every table, figure,
verdict and `report.pdf` byte for byte; only `numbers.tex` gains eight seed-3 overshoot macros,
and `regime.json`, `scope.json` and `cache_cost.json` differ in run time and code commit. For a
per-condition summary of one run, use `python score_eval.py <run>` ([README](../README.md#metric-summaries)).

## Local episodes

For local episodes, also install a model server, e.g.:

```bash
brew install ollama && ollama serve &
ollama pull qwen3.5:9b
```

GPU runs happen on NCSA Delta. Set up with [`docs/setup/delta.md`](../docs/setup/delta.md), then
submit and watch jobs with [`docs/setup/delta-jobs.md`](../docs/setup/delta-jobs.md).

## Running episodes and the study

One episode on the study's settings (Ollama's `qwen3.5:9b` by default; files go to
`out/episodes/`):

```bash
uv run python -m harness.run --study --task 0 --policy L3 --r 0.5 --seed 1
uv run python -m harness.viewer out/episodes/retail_0_L3_r0.5_s1.trace.jsonl.gz   # trace -> HTML
```

`--study` takes the tokenizer, frozen budgets and step cap from
`manifests/core-qwen3.5-9b.json`, as the sweep does, so only the served model differs from a
Delta episode. Without it, `harness.run` counts tokens with cl100k and computes budgets for the
one task. For Ollama models `harness.run` turns thinking off (`think: false`), as the vLLM
server does in the study; with thinking on, qwen3.5 puts its reply in `thinking` and leaves the
message empty. Ollama serves a 4-bit build (nvfp4) and a laptop is slow, so an episode takes minutes
and its outcome can differ from the same episode on Delta.

Against a vLLM server, with the study's tokenizer and frozen budgets:

```bash
uv run python -m harness.run --task 0 --policy L3 --r 0.5 \
    --model hosted_vllm/qwen3.5-9b --api-base http://127.0.0.1:8000/v1 \
    --tokenizer qwen3.5-9b --budgets budgets/qwen3.5-9b.json
```

Policies: **L0** full history, **L1** truncation, **L2** observation masking, **L3**
summarization by the same 9B model, capped at min(512, 0.25·r·B) tokens, **L4** mask-and-summarize. Compaction fires when the visible history exceeds the
task's budget B and cuts it to r·B, r ∈ {0.3, 0.5, 0.7}.

The study, step by step (`MODEL` defaults to `qwen3.5-9b`, the only model swept):

| Step | Command | Where |
|---|---|---|
| Preflight (all 129 tasks) | `make preflight MODEL=qwen3.5-9b` | laptop |
| Rebuild budgets + firing replay, compare with the committed files | `make reproduce` | laptop |
| First few sweep episodes against a server | `make sweep-local API_BASE=http://127.0.0.1:8000/v1 LIMIT=2` | laptop + server |
| Smoke test | `make smoke` | Delta login node |
| Sweep, one seed per submission (seeds 1–3 ran as single-shard 2 h DeltaAI interactive jobs instead: [`scripts/deltaai/README.md`](../scripts/deltaai/README.md)) | `make sweep MODEL=qwen3.5-9b SEEDS=1` | Delta login node |
| Merge a sweep's logs | `make collect RUN=results/2026-11-25-core-qwen3.5-9b-seed2 MODEL=qwen3.5-9b` | anywhere |
| Evaluate one seed folder → `eval/*.csv` (applies `analysis/study/exclusions.json`) | `make eval RUN=results/2026-11-25-core-qwen3.5-9b-seed2` | laptop |
| Rule A2 (zero-call blocks) for every seed folder → `analysis/study/exclusions.json` | `make a2 RUN="$SEEDS"` (`SEEDS` as in [Findings](#findings)) | laptop |
| Figures, tables, `hypotheses.json`, `numbers.tex` from the seed folders' `eval/*.csv` (primary: A2 zero-call blocks excluded) | `make analysis RUN="$SEEDS" ANALYSIS_OUT=results/<merged>/analysis` | laptop |
| Same with the A2 blocks kept (sensitivity), listing verdicts that differ | add `KEEP_A2=1 ANALYSIS_OUT=results/<merged>/analysis-keepA2 COMPARE_WITH=results/<merged>/analysis` | laptop |
| Rebuild eval and analysis of one committed run as well | `make reproduce RUN=results/2026-11-25-core-qwen3.5-9b-seed2` | laptop |

Run `make eval` on each seed folder before `make analysis`. With more than one folder,
`ANALYSIS_OUT` is required. `make a2` records the seeds it scanned in `exclusions.json`, and
`make analysis` stops on any seed it has not scanned (e.g. a new seed): run `make a2` with
every seed folder and commit the file.

Episode specs and shards can be listed without running anything:
`uv run python -m harness.sweep list --manifest manifests/core-qwen3.5-9b.json --shard 0/10`.

## Runs

The study runs Qwen3.5-9B (agent and user simulator) on 129 tasks × 13 conditions = 1,677
episodes per seed. Each sweep and pilot folder has its own README. The raw logs and traces contain the
cluster username in paths such as `/u/<user>`; they were left unaltered so the committed
data stays exactly as the runs wrote it.

| Folder | What |
|---|---|
| [`results/2026-11-25-core-qwen3.5-9b-seed1-dtai/`](../results/2026-11-25-core-qwen3.5-9b-seed1-dtai/) | Seed 1, all 1,677 episodes, DeltaAI GH200 (D54) |
| [`results/2026-11-25-core-qwen3.5-9b-seed2/`](../results/2026-11-25-core-qwen3.5-9b-seed2/) | Seed 2, all 1,677 episodes, DeltaAI GH200 (D53) |
| [`results/2026-11-26-core-qwen3.5-9b-seed3-dtai/`](../results/2026-11-26-core-qwen3.5-9b-seed3-dtai/) | Seed 3, all 1,677 episodes, DeltaAI GH200, job 3684152, done 2026-11-28 (D56, PREREG A2) |
| [`results/2026-11-24-core-qwen3.5-9b/`](../results/2026-11-24-core-qwen3.5-9b/) | 113 seed-1 episodes on a Delta A40: a cross-check, not analysed (D54) |
| [`results/2026-11-23-smoke-qwen3.5-9b/`](../results/2026-11-23-smoke-qwen3.5-9b/) | Smoke test, gate G1 |
| [`results/2026-11-24-pilot-qwen3.5-9b/`](../results/2026-11-24-pilot-qwen3.5-9b/) | Pilot and canary, gate G2 |
| [`results/2026-11-22-serve-check/`](../results/2026-11-22-serve-check/) | Delta serve check (A100 40 GB) of Qwen3-8B and Qwen3.5-9B: both passed |
| [`results/replay/`](../results/replay/) | Firing replay on τ²'s reference trajectories: compaction fires in every episode, both models, every r (gate ≥ 70%) |

## Other docs

- [`docs/PROTOCOL-FREEZE.md`](PROTOCOL-FREEZE.md): the protocol is frozen from 2026-11-28
  (no new amendments or review rounds), working rules, and the A4-stop checklist.
- [`docs/setup/delta.md`](setup/delta.md): running on NCSA Delta.
- Design: [`docs/superpowers/specs/2026-11-19-fp4-design.md`](superpowers/specs/2026-11-19-fp4-design.md);
  method: [`paper/fp2/method.md`](../paper/fp2/method.md).
