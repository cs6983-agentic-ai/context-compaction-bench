# Study details

The full numbers, pipeline and runs behind the [README](../README.md). Abbreviations (H1a–H4,
Π1/Π2, A2, A4, T-numbers) are defined in [`analysis/study/PREREG.md`](../analysis/study/PREREG.md).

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

- **Accuracy:** full history (L0) 68.2%, compacting policies (L1–L4) 60.7%, a drop of 7.5 pp [4.1, 11.4]. Airline loses 23.1 pp [13.9, 33.2]; retail 3.4 pp [−0.5, 7.1].
- **Skipped, not misfilled:** the share of missing writes rises 8.9 pp [5.3, 13.2]; the share with a wrong argument changes +0.2 pp [−2.9, 3.2].
- **Tokens:** compaction does not save tokens per success. L1–L3 are +12.4k to +15.3k over L0 (CIs include 0), L4 +28.8k [7.1k, 52.7k]; in airline +131.5k to +260.0k; only retail L1/L2 save about 27k. Pricing cached prompt tokens at 0.1×, every policy costs more than L0 (+20.1k to +48.5k, all CIs above 0, T22), because compaction breaks the prompt cache.
- **H2 caveat:** the sign depends on how values are labelled. With the post hoc run-independent instruction label, I = +0.9 pp [−2.4, 4.2] (T24). Neither label shows the ≥ 5 pp crossover.
- **Interim vs final:** at seeds 1–2, H3a was disconfirmed (L3 − L2 −4.9 pp, Holm p 0.045); with seed 3 it is inconclusive (Holm p 0.105). The other verdicts did not change, and keeping the A2 blocks changes none.

Where to look: [`results/final-2026-11-28/analysis-primary/`](../results/final-2026-11-28/analysis-primary/) (`report.pdf`, `tables/` with verdicts in `T9_verdicts.md`, `figures/`, `numbers.tex`) and its [README](../results/final-2026-11-28/README.md); the interim look in [`results/interim-2026-11-27-seeds12/`](../results/interim-2026-11-27-seeds12/); the paper in [`paper/fp4/`](../paper/fp4/); the pre-registration in [`analysis/study/PREREG.md`](../analysis/study/PREREG.md).

Reproduce the primary analysis from the committed `eval/` CSVs (after `make setup`). The committed
results were made at `a91ca57`. The current code gives the same value for every number the paper
uses; its `numbers.tex` no longer writes 152 macros the paper does not use and adds 8. For the
files exactly as committed, use `a91ca57`
([zip](https://github.com/cs6983-agentic-ai/context-compaction-bench/archive/a91ca57.zip)).

```bash
SEEDS="results/2026-11-25-core-qwen3.5-9b-seed1-dtai results/2026-11-25-core-qwen3.5-9b-seed2 results/2026-11-26-core-qwen3.5-9b-seed3-dtai"
make analysis RUN="$SEEDS" ANALYSIS_OUT=out/final-check   # compare with results/final-2026-11-28/analysis-primary/
```

### Airline at step cap 88 (PREREG A5)

A separate run, not pooled with seeds 1–3: the 26 airline tasks × 13 conditions × seeds 4–6 at
`max_steps` 88 (D69). The same transcripts are re-scored as if τ² had stopped them at step 44
(`harness/evaluation/truncate.py`), and `analysis.study.cap_compare` applies A5's decision rule
([`PREREG-A5-DRAFT.md`](../analysis/study/PREREG-A5-DRAFT.md)). Result:
[`results/2026-12-04-airline-cap88-qwen3.5-9b/cap-compare/cap_compare.md`](../results/2026-12-04-airline-cap88-qwen3.5-9b/cap-compare/cap_compare.md).
Reproduce from the committed traces (after `make setup`; the run itself was submitted with
`SEEDS="4 5 6"` and `MANIFEST=manifests/airline-cap88-qwen3.5-9b.json` to `slurm/sweep.sbatch`):

```bash
R=results/2026-12-04-airline-cap88-qwen3.5-9b; X=analysis/study/exclusions-cap88.json
make collect RUN=$R MANIFEST=manifests/airline-cap88-qwen3.5-9b.json
make eval RUN=$R EXCLUSIONS=$X                                                    # cap 88 -> $R/eval/
uv run python -m harness.evaluation.run_eval --run $R --max-steps 44 --exclusions $X --out $R/eval-cap44
uv run python -m analysis.study.cap_compare --cap44 $R/eval-cap44 --cap88 $R/eval \
  --reference results/2026-11-25-core-qwen3.5-9b-seed1-dtai/eval results/2026-11-25-core-qwen3.5-9b-seed2/eval \
              results/2026-11-26-core-qwen3.5-9b-seed3-dtai/eval \
  --out $R/cap-compare --exclusions $X
```

## Local episodes

For local episodes, also install a model server, e.g.:

```bash
brew install ollama && ollama serve &
ollama pull qwen3.5:9b
```

GPU runs happen on NCSA Delta: set up with [`docs/setup/delta.md`](../docs/setup/delta.md), then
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

The study, step by step (`MODEL` defaults to `qwen3.5-9b`, the only model swept):

| Step | Command | Where |
|---|---|---|
| Preflight (all 129 tasks) | `make preflight MODEL=qwen3.5-9b` | laptop |
| Rebuild budgets + firing replay, compare with the committed files | `make reproduce` | laptop |
| First few sweep episodes against a vLLM server (Ollama is for `harness.run` only: the sweep neither turns thinking off nor speaks `ollama_chat`'s URL) | `make sweep-local API_BASE=http://127.0.0.1:8000/v1 LIMIT=2` | laptop + server |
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
episodes per seed. Each sweep folder has its own README. The raw logs and traces contain the
cluster username in paths such as `/u/<user>`; they were left unaltered so the committed
data stays exactly as the runs wrote it.

| Folder | What |
|---|---|
| [`results/2026-11-25-core-qwen3.5-9b-seed1-dtai/`](../results/2026-11-25-core-qwen3.5-9b-seed1-dtai/) | Seed 1, all 1,677 episodes, DeltaAI GH200 (D54) |
| [`results/2026-11-25-core-qwen3.5-9b-seed2/`](../results/2026-11-25-core-qwen3.5-9b-seed2/) | Seed 2, all 1,677 episodes, DeltaAI GH200 (D53) |
| [`results/2026-11-26-core-qwen3.5-9b-seed3-dtai/`](../results/2026-11-26-core-qwen3.5-9b-seed3-dtai/) | Seed 3, all 1,677 episodes, DeltaAI GH200, job 3684152, done 2026-11-28 (D56, PREREG A2) |
| [`results/2026-11-24-core-qwen3.5-9b/`](../results/2026-11-24-core-qwen3.5-9b/) | 113 seed-1 episodes on a Delta A40: a cross-check, not analysed (D54) |
| [`results/2026-12-04-airline-cap88-qwen3.5-9b/`](../results/2026-12-04-airline-cap88-qwen3.5-9b/) | Airline at step cap 88, seeds 4–6, 1,014 episodes, DeltaAI GH200, jobs 3715794 and 3742080 (D69, PREREG A5) |
| [`results/replay/`](../results/replay/) | Firing replay on τ²'s reference trajectories: compaction fires in every episode, both models, every r (gate ≥ 70%) |

## Other docs

- [`docs/PROTOCOL-FREEZE.md`](PROTOCOL-FREEZE.md): the protocol is frozen from 2026-11-28
  (no new amendments or review rounds), working rules, and the A4-stop checklist.
- [`docs/setup/delta.md`](setup/delta.md): running on NCSA Delta.
- Method: FP2, [`docs/submissions/FP2_Group3_Related_Work_Method.pdf`](submissions/FP2_Group3_Related_Work_Method.pdf).
  The design spec was removed in the 2026-12-01 cleanup (D68); read it [at `b3243116`](https://github.com/cs6983-agentic-ai/context-compaction-bench/tree/b3243116/docs/superpowers/specs/2026-11-19-fp4-design.md).
