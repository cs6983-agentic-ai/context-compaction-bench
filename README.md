# context-compaction-bench

Group 3, CS 6983 (Agentic AI, Fall 2026).

When an agent's chat history is compacted to fit a token budget, does it still call tools with
the right arguments?

We ran 129 τ²-bench customer-service tasks (26 airline, 103 retail) with Qwen3.5-9B as both the
agent and the simulated customer. Each task ran with the full history and under four compaction
policies at three budget levels, with three seeds. For every write the task expects, such as
booking a flight, we labelled what the agent did: **correct**, **wrong argument**, or **missing**
(never made).

| Policy | What it does to the history |
|---|---|
| L0 | Nothing: full history (the baseline) |
| L1 | Truncation: drops the oldest turns |
| L2 | Observation masking: replaces old tool outputs with a one-line placeholder |
| L3 | LLM summarization |
| L4 | Mask, then summarize |

Compaction fires when the history exceeds the task's budget B and cuts it to r·B, with
r = 0.3, 0.5 or 0.7.

## What we found

Compaction costs accuracy. With the full history, the agent made 68.2% of a task's expected
writes correctly on average; under compaction it made 60.7%, a drop of 7.5 percentage points
(95% CI 4.1 to 11.4). Airline loses far more (23.1 pp) than retail (3.4 pp, CI includes zero).

The agent loses accuracy by skipping writes, not by filling them in wrong. The share of missing
writes rises 8.9 pp, while the share with a wrong argument barely moves (+0.2 pp).

No policy beat another after Holm correction. Of the six pre-registered hypotheses, one (H2, a
crossover between masking and summarization) is disconfirmed and five are inconclusive.

Compaction did not save tokens per successful task. Counting cached prompt tokens at 0.1× their
price, every policy cost more than the full history, because compaction breaks the prompt cache.

Only 3.9% (CI 2.5 to 5.6) of the high-information values the agent needed were last seen more
than 4k tokens before the write, below the pre-registered 5% threshold. So we report this as a
study of the cost of recovering compacted state, not of lost memory.

The hypothesis table, confidence intervals and caveats are in
[`docs/STUDY.md`](docs/STUDY.md#findings).

## Where to look

- **Paper:** [`paper/fp4/`](paper/fp4/)
- **Final results:** [`results/final-2026-11-28/`](results/final-2026-11-28/) (`report.pdf`,
  tables, figures; verdicts in `analysis-primary/tables/T9_verdicts.md`)
- **Pre-registration:** [`analysis/study/PREREG.md`](analysis/study/PREREG.md)
- **Deviations from the plan:** [`docs/DEVIATIONS.md`](docs/DEVIATIONS.md)
- **Code tour:** [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md), one episode end to end
- **Study details:** [`docs/STUDY.md`](docs/STUDY.md), full findings, the study pipeline step
  by step, and every run folder

## Setup

Needs [uv](https://docs.astral.sh/uv/) and network access once.

```bash
make setup    # τ²-bench at the pinned commit, the Python env, the Qwen tokenizers
make test     # unit tests: no GPU, no LLM, no network
make help     # every other target
```

Reproduce the primary analysis from the committed CSVs. The results were made at `a91ca57`;
later commits refactored the analysis code, so check out `a91ca57` to reproduce them exactly:

```bash
SEEDS="results/2026-11-25-core-qwen3.5-9b-seed1-dtai results/2026-11-25-core-qwen3.5-9b-seed2 results/2026-11-26-core-qwen3.5-9b-seed3-dtai"
make analysis RUN="$SEEDS" ANALYSIS_OUT=out/final-check   # compare with results/final-2026-11-28/analysis-primary/
```

To run single episodes locally or on a vLLM server, see
[`docs/STUDY.md`](docs/STUDY.md#running-episodes-and-the-study).

## Layout

| Path | What |
|---|---|
| `harness/` | Runs episodes and writes traces. The policies are in `context_manager.py`. |
| `harness/evaluation/` | Grades episodes offline with deterministic code |
| `analysis/study/` | Statistics, hypothesis verdicts, figures and tables |
| `analysis/feasibility/` | FP2 offline analysis of τ²-bench |
| `budgets/`, `preflight/`, `manifests/` | Frozen inputs of the sweep |
| `slurm/` | Delta job scripts and vLLM flags |
| `tests/` | Tests (`uv run pytest -q`) |
| `paper/` | FP2 method (`fp2/`) and the FP4 paper (`fp4/`, LaTeX) |
| `results/` | Finished runs, tracked in git |
| `docs/` | Architecture, deviations, study details, Delta guide, FP1/FP2 submissions |
