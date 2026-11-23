# context-compaction-bench

Group 3, CS 6983 (Agentic AI, Fall 2026).

**Question:** when an agent's chat history is compacted to fit a token budget, does it still
call tools with the right arguments?

We run τ²-bench customer-service episodes (26 airline + 103 retail tasks) under different
compaction policies, then label each expected write **correct**, **wrong-argument** or
**missing**.

Start here:

- [`docs/FP3_STATUS.md`](docs/FP3_STATUS.md): what is done and what is pending at FP3.
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md): a guided tour of the code, one episode end
  to end, and which test proves what.
- [`docs/DEVIATIONS.md`](docs/DEVIATIONS.md): every departure from the FP2 method and the FP4
  spec, dated, with its effect on results.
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
ollama pull qwen2.5:7b-instruct
```

GPU runs happen on NCSA Delta: set up with [`docs/setup/delta.md`](docs/setup/delta.md), then
submit and watch jobs with [`docs/setup/delta-jobs.md`](docs/setup/delta-jobs.md).

## Run

One episode (Ollama by default; files go to `out/episodes/`):

```bash
uv run python -m harness.run --task 0 --policy L2 --r 0.5 --seed 1
uv run python -m harness.viewer out/episodes/retail_0_L2_r0.5_s1.trace.jsonl.gz   # trace -> HTML
```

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
| Merge a sweep's logs | `make collect RUN=results/sweep/core-qwen3-8b` | anywhere |
| Evaluate a run → `eval/*.csv` (applies `analysis/study/exclusions.json`) | `make eval RUN=results/sweep/core-qwen3-8b` | laptop |
| Figures, tables, `hypotheses.json`, `numbers.tex` from `eval/*.csv` → `<run>/analysis/` | `make analysis RUN=results/sweep/core-qwen3-8b` | laptop |
| Rebuild eval and analysis of a committed run as well | `make reproduce RUN=results/sweep/core-qwen3-8b` | laptop |

Episode specs and shards can be listed without running anything:
`uv run python -m harness.sweep list --manifest manifests/core-qwen3-8b.json --shard 0/10`.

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

## AI-use disclosure (DRAFT — to be checked by the user against the course AI policy)

> This section is a draft written by Claude. The user must check it against the course AI
> policy and correct it before submission.

This project was built by one student developer working with **Claude Code**, Anthropic's
coding agent (Claude models; commits name Claude Opus 4.8, Opus 5.5 and Sonnet 5.5).

**What Claude did**

- **Planning.** Drafted the FP4 design spec and the phase plans
  (`docs/superpowers/specs/`, `docs/superpowers/plans/`) from the FP2 method, for the user
  to review and approve.
- **Code.** Wrote most of the code in `harness/`, `harness/evaluation/`, `analysis/study/`,
  `slurm/` and the Makefile. Each FP3 defect fix has its own test
  (`docs/ARCHITECTURE.md` §9).
- **Tests.** Wrote the test suite in `tests/`.
- **Docs.** Wrote most documentation, including `docs/ARCHITECTURE.md`,
  `docs/DEVIATIONS.md`, `docs/setup/delta.md`, the pre-registration draft (approved by the
  user as `analysis/study/PREREG.md`) and this README.
- **Parallel subagents.** Several Claude agents often worked at the same time on separate
  git worktrees and branches (for example the evaluator, the viewer and the analysis), and
  their work was merged into `fp4`.
- **Record.** Commits made with Claude carry a `Co-Authored-By: Claude …` line: 131 of the
  141 commits up to `6879b64` (2026-11-20), including all 101 commits since the FP4 spec
  (2026-11-19).

**What the student did**

- Made the study decisions (the "user-approved" decisions in spec §2: scope, model decision
  tree, preload, hypothesis rules, annotation plan) and decides the open PREREG questions.
- Reviews the work at the phase checkpoints (spec §2, §13).
- Does the NCSA Delta setup (spec §13, phase P0), submits and monitors the GPU jobs, and
  brings the results back.
- Owns the hand-checks marked "pending (user)" (e.g. the request-before-first-fire hand-check)
  and the approval of `PREREG.md`.
- Is responsible for every claim and number, and must be able to explain all of the code at
  the FP7 walkthrough (`docs/ARCHITECTURE.md` is written for that).

**Scope of this disclosure:** this repository only. The paper text is written outside it.
Inside the study, no LLM grades results: labels come from code (`harness/evaluation/`); the
models under study are open Qwen models served on Delta.

**To check (user):** that the list above matches what actually happened (in particular who
wrote the FP0–FP2 material and the teammates' share), and what the course policy requires
a disclosure to contain.
