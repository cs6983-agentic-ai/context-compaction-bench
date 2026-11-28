# context-compaction-bench

Group 3, CS 6983 (Agentic AI, Fall 2026).

**Question:** when an agent's chat history is compacted to fit a token budget, does it still
call tools with the right arguments?

We run τ²-bench customer-service episodes (26 airline + 103 retail tasks) under different
compaction policies, then label each expected write **correct**, **wrong-argument** or
**missing**.

Start here:

- [`docs/FP3_STATUS.md`](docs/FP3_STATUS.md): what is done and what is pending (updated 2026-11-26).
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md): a guided tour of the code, one episode end
  to end, and which test proves what.
- [`docs/DEVIATIONS.md`](docs/DEVIATIONS.md): every departure from the FP2 method and the FP4
  spec, dated, with its effect on results.
- [`docs/PROTOCOL-FREEZE.md`](docs/PROTOCOL-FREEZE.md): the protocol is frozen from 2026-11-28
  (no new amendments or review rounds), working rules, and the A4-stop checklist.
- [`docs/setup/delta.md`](docs/setup/delta.md): running on NCSA Delta.
- Design: [`docs/superpowers/specs/2026-11-19-fp4-design.md`](docs/superpowers/specs/2026-11-19-fp4-design.md);
  method: [`paper/fp2/method.md`](paper/fp2/method.md).

## Setup

Needs [uv](https://docs.astral.sh/uv/) (it fetches Python 3.12 itself) and network access once.

```bash
make setup    # scripts/setup_tau2.sh (τ²-bench at the pinned commit into tau2bench/),
              # uv sync (one venv: τ² editable from the clone + harness + tests),
              # python -m harness.tokens fetch (the pinned Qwen tokenizers)
make test     # unit tests: no GPU, no LLM, no network
```

`make help` lists every target. `make test-integration` adds the tokenizer calibration and the
all-129-task checks.

For local episodes, also install a model server, e.g.:

```bash
brew install ollama && ollama serve &
ollama pull qwen3.5:9b
```

GPU runs happen on NCSA Delta: set up with [`docs/setup/delta.md`](docs/setup/delta.md), then
submit and watch jobs with [`docs/setup/delta-jobs.md`](docs/setup/delta-jobs.md).

## Run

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
    --model hosted_vllm/qwen3-8b --api-base http://127.0.0.1:8000/v1 \
    --tokenizer qwen3-8b --budgets budgets/qwen3-8b.json
```

Policies: **L0** full history, **L1** truncation, **L2** observation masking, **L3** LLM
summarization, **L4** mask-and-summarize. Compaction fires when the visible history exceeds the
task's budget B and cuts it to r·B, r ∈ {0.3, 0.5, 0.7}.

The study, step by step (`MODEL` is `qwen3-8b` or `qwen3.5-9b`):

| Step | Command | Where |
|---|---|---|
| Preflight (all 129 tasks) | `make preflight MODEL=qwen3-8b` | laptop |
| Rebuild budgets + firing replay, compare with the committed files | `make reproduce` | laptop |
| First few sweep episodes against a server | `make sweep-local API_BASE=http://127.0.0.1:8000/v1 LIMIT=2` | laptop + server |
| Smoke test | `make smoke` | Delta login node |
| Sweep, one seed per submission | `make sweep MODEL=qwen3-8b SEEDS=1` | Delta login node |
| Merge a sweep's logs | `make collect RUN=results/2026-11-25-core-qwen3.5-9b-seed2 MODEL=qwen3.5-9b` | anywhere |
| Evaluate one seed folder → `eval/*.csv` (applies `analysis/study/exclusions.json`) | `make eval RUN=results/2026-11-25-core-qwen3.5-9b-seed2` | laptop |
| Rule A2 (zero-call blocks) for every seed folder → `analysis/study/exclusions.json` | `make a2 RUN="results/2026-11-25-core-qwen3.5-9b-seed1-dtai results/2026-11-25-core-qwen3.5-9b-seed2"` | laptop |
| Figures, tables, `hypotheses.json`, `numbers.tex` from the seed folders' `eval/*.csv` (primary: A2 zero-call blocks excluded) | `make analysis RUN="results/2026-11-25-core-qwen3.5-9b-seed1-dtai results/2026-11-25-core-qwen3.5-9b-seed2" ANALYSIS_OUT=results/<merged>/analysis` | laptop |
| Same with the A2 blocks kept (sensitivity), listing verdicts that differ | add `KEEP_A2=1 ANALYSIS_OUT=results/<merged>/analysis-keepA2 COMPARE_WITH=results/<merged>/analysis` | laptop |
| Rebuild eval and analysis of one committed run as well | `make reproduce RUN=results/2026-11-25-core-qwen3.5-9b-seed2` | laptop |

Run `make eval` on each seed folder before `make analysis`. With more than one folder,
`ANALYSIS_OUT` is required. `make a2` records the seeds it scanned in `exclusions.json`, and
`make analysis` stops on any seed it has not scanned (e.g. a new seed 3): run `make a2` with
every seed folder and commit the file.

Episode specs and shards can be listed without running anything:
`uv run python -m harness.sweep list --manifest manifests/core-qwen3-8b.json --shard 0/10`.

## Runs

The study runs Qwen3.5-9B (agent and user simulator) on 129 tasks × 13 conditions = 1,677
episodes per seed. Each run folder has its own README. The raw logs and traces contain the
cluster username in paths such as `/u/<user>`; they were left unaltered so the committed
data stays exactly as the runs wrote it.

| Folder | What |
|---|---|
| [`results/2026-11-25-core-qwen3.5-9b-seed1-dtai/`](results/2026-11-25-core-qwen3.5-9b-seed1-dtai/) | Seed 1, all 1,677 episodes, DeltaAI GH200 (D54) |
| [`results/2026-11-25-core-qwen3.5-9b-seed2/`](results/2026-11-25-core-qwen3.5-9b-seed2/) | Seed 2, all 1,677 episodes, DeltaAI GH200 (D53) |
| `results/2026-11-26-core-qwen3.5-9b-seed3-dtai/` (planned name) | Seed 3, DeltaAI GH200 (D56, PREREG A2): queued (DeltaAI job 3684152, pending since 2026-11-26 17:34 CST); A4 stop 2026-12-01 12:00 CST; the folder will be added when it is done |
| [`results/2026-11-24-core-qwen3.5-9b/`](results/2026-11-24-core-qwen3.5-9b/) | 113 seed-1 episodes on a Delta A40: a cross-check, not analysed (D54) |
| [`results/2026-11-23-smoke-qwen3.5-9b/`](results/2026-11-23-smoke-qwen3.5-9b/) | Smoke test, gate G1 |
| [`results/2026-11-24-pilot-qwen3.5-9b/`](results/2026-11-24-pilot-qwen3.5-9b/) | Pilot and canary, gate G2 |

## Layout

| Path | What |
|---|---|
| `harness/` | Layer 1: runs episodes and writes traces. The policies live in `context_manager.py`. |
| `harness/evaluation/` | Layer 2: offline grading (matching, provenance, view reconstruction). |
| `analysis/study/` | Layer 3: statistics, hypothesis verdicts, figures and tables; `PREREG.md` (approved, frozen). |
| `analysis/feasibility/` | FP2 offline analysis of τ²-bench |
| `budgets/`, `preflight/`, `manifests/` | Frozen inputs of the sweep, one file per model |
| `slurm/` | Delta job scripts and the exact vLLM flags |
| `tests/` | Tests (`uv run pytest -q`) |
| `paper/` | FP2 paper sources |
| `results/` | Finished runs, tracked in git (see its README) |
| `docs/` | Architecture, deviations, design spec and plans, Delta guide, notes, course handouts and submissions |

## AI use

Claude Code (Anthropic) agents wrote most of the code, tests and docs in this repo, and ran the
reviews in `docs/notes/`. Agent commits carry a `Co-Authored-By: Claude` trailer, which is how we
count them: on 2026-11-27, 214 of the 215 non-merge commits on `fp4` dated 2026-11-20 or later had
it (245 of 248 in the whole history). The humans chose the research question and the FP1/FP2
design (`docs/submissions/`), approved decisions U1–U17 on 2026-11-20 (PREREG "Decisions") and the
amendments in PREREG §14, chose the models and compute (DEVIATIONS D45–D47, D52–D54), approved the
draft G2 checks (addendum in `results/2026-11-24-pilot-qwen3.5-9b/gates/g2.md`), unblinded seed 2
on 2026-11-25 (PREREG A4), and hand-checked the 30 request-lexicon rows (30/30, PREREG A3).
No one reviewed the code independently: the 15 pull requests have no reviews, and each was merged
by its own author. No LLM grades results: scoring is deterministic code in `harness/evaluation/`.
