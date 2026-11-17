# context-compaction-bench — Group 3, CS 6983 (Agentic AI, Fall 2026)

How do context-compaction policies affect whether a user-facing tool agent writes the
*right arguments*? We run τ²-bench customer-service episodes under different compaction
policies and budgets, then label every gold write **correct / wrong-argument / missing**.

## Repo map

```
harness/              the FP3 harness (Python package): context policies, agent, evaluator, traces
tests/                pytest suite for the harness
analysis/feasibility/ FP2 offline τ²-bench analysis: scripts + JSON outputs + write-up (README)
paper/fp2/            FP2 paper sources (Markdown, figure, docx build script)
results/              finished, tracked experiment runs (see results/README.md)
docs/
  design/             spec + implementation plan for the harness, FP2 design review
  notes/              τ²-bench API notes, session learnings, FP4 next steps
  literature/         literature reviews behind the related-work section
  ideation/           project-selection research (how this topic was chosen)
  handouts/           course-issued handouts and templates
  submissions/        what the team submitted (FP0 contract, FP1 proposal, FP2)
out/                  scratch runs (gitignored)
tau2bench/            pinned τ²-bench clone @ 96a3ef9 (gitignored; see Setup)
```

# FP3 Agentic Harness

A working harness that runs **retail τ²-bench episodes** under three context-compaction
policies (**L0** full history, **L1** truncation, **L2** observation masking), driven by a
local model, labels each gold write **correct / wrong-argument / missing**, logs a JSONL
trace per episode, and renders it to HTML.

This is the FP3 deliverable: the *machinery* (pipeline + agentic system + evaluation). The
full study — all five policies, both domains, provenance labeling, the compute sweep on
NCSA Delta — is FP4. See `docs/design/spec.md` for the exact scope boundary and `docs/design/plan.md`
for the build plan. `docs/notes/fp4-next-steps.md` lists what FP4 adds.

## What it does

```
tasks.json
   -> account preload (profile -> orders -> product details, injected via
      task.initial_state.message_history; every preloaded read == the live read-tool output)
   -> CompactingAgent (subclass of tau2 LLMAgent; a ContextManager compacts the
      history VIEW before each model call; the stored trajectory stays complete)
   <-> tau2 retail environment + user simulator
   -> JSONL trace (compaction events, token counts, reward)
   -> evaluator (match agent writes <-> gold writes -> correct/wrong-argument/missing)
   -> results CSV + HTML trace viewer
```

The whole experimental lever is one seam: `harness/context_manager.py`. Everything
tau2-specific is isolated in `harness/tau2_adapter.py`.

## Setup

```bash
# 1. Model (local, free, no API keys) — start the download first
brew install ollama && ollama serve &
ollama pull qwen2.5:7b-instruct

# 2. tau2-bench at the pinned commit, cloned at the repo root (gitignored)
git clone https://github.com/sierra-research/tau2-bench tau2bench
cd tau2bench && git checkout 96a3ef9 && uv sync
uv pip install --python .venv/bin/python websockets

# 3. install our harness INTO the tau2 venv (so one env has both tau2 and harness)
uv pip install --python .venv/bin/python -e ..
cd ..
```

Everything runs from the **tau2 venv** (`tau2bench/.venv`), which now has `tau2`,
`harness`, `tiktoken`, and `pytest`. From the repo root, invoke it as
`./tau2bench/.venv/bin/python ...`.

> If you move the repo or the `tau2bench/` folder, re-run `uv sync` and the two
> `uv pip install` lines: the venv records absolute paths.

## Run

```bash
# from the repo root

# one episode (the demo)
./tau2bench/.venv/bin/python -m harness.run --task 0 --policy L2 --r 0.5 --seed 1

# render its trace to HTML
./tau2bench/.venv/bin/python -m harness.viewer out/retail_0_L2_r0.5_s1.jsonl
open out/retail_0_L2_r0.5_s1.html

# the full dry run (5 tasks x {L0,L1,L2}) -> out/dryrun_results.csv
./tau2bench/.venv/bin/python -m harness.dryrun --n-tasks 5 --max-steps 20

# tests (15 pure-Python + 3 integration)
./tau2bench/.venv/bin/python -m pytest tests -q
```

Swap the model with `--model` (e.g. `hosted_vllm/<model>` once NCSA Delta is up — **no
code change**, just the string).

## Modules (`harness/`)

| File | Responsibility | tau2 dep? |
|---|---|---|
| `config.py` | `RunConfig` (domain, policy, r, seed, model, …) | no |
| `tokens.py` | token counting (cl100k proxy; Qwen tokenizer for FP4) | no |
| `context_manager.py` | `ContextManager` + **L0/L1/L2** policies, never-compact-newest, orphan-tool stripping | no |
| `evaluator.py` | `label_writes` — correct / wrong-argument / missing | no |
| `trace.py` | JSONL episode logger | no |
| `viewer.py` | JSONL trace → HTML | no |
| `tau2_adapter.py` | all tau2 access + the Message↔dict bridge + `run_episode` | **yes** |
| `agent.py` | `CompactingAgent` (overrides `_generate_next_message`) | **yes** |
| `episode.py` | retail preload builder + assertion + `run_one` | **yes** |
| `run.py` / `dryrun.py` | CLI + dry-run matrix | **yes** |

## Scope: FP3 vs FP4

**In FP3:** retail; L0/L1/L2; correct/wrong-argument/missing; account preload; one-command
run; JSONL traces; HTML viewer; 5×3 dry run.

**Deferred to FP4:** L3 (LLM summarization) & L4 (hybrid); airline; provenance labeling,
same-customer-confusion, re-lookups/re-asks; full Hungarian matching; mixed-effects
regressions & bootstrap CIs; self-hosting on **NCSA Delta / vLLM** (allocation CIS261787).

**Note on model quality:** FP3 runs on a 7B local model, which is a weak tool-caller (it
often drops the `#` on order ids, or picks the wrong write tool). So dry-run gold-write
labels skew to `missing` / `wrong-argument`. That is correct — FP3 proves the harness
*measures* this; strong scores are an FP4 concern (bigger model on Delta). The evaluator is
verified against gold replay (`tests/test_evaluator.py`): known-correct input → all `correct`.
