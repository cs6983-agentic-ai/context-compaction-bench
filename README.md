# context-compaction-bench

Group 3, CS 6983 (Agentic AI, Fall 2026).

**Question:** when an agent's chat history is compacted to fit a token budget, does it still
call tools with the right arguments?

We run τ²-bench customer-service episodes under different compaction policies, then label each
expected write **correct**, **wrong-argument** or **missing**.

## Setup

Needs [uv](https://docs.astral.sh/uv/) (it fetches Python 3.12 itself).

```bash
scripts/setup_tau2.sh   # clone τ²-bench at the pinned commit into tau2bench/
uv sync                 # one venv: τ² (editable, from the clone) + harness + tests
uv run pytest -q
```

For local runs, also install a model server:

```bash
brew install ollama && ollama serve &
ollama pull qwen2.5:7b-instruct
```

GPU runs happen on NCSA Delta: set up with [`docs/setup/delta.md`](docs/setup/delta.md), then
submit and watch jobs with [`docs/setup/delta-jobs.md`](docs/setup/delta-jobs.md).

## Run

```bash
uv run python -m harness.run --task 0 --policy L2 --r 0.5 --seed 1   # one episode (Ollama)
uv run python -m harness.viewer out/retail_0_L2_r0.5_s1.jsonl        # trace -> HTML
uv run pytest -q                                                     # tests
```

Against a vLLM server, add `--model hosted_vllm/qwen3-8b --api-base http://127.0.0.1:8000/v1`.

Policies: **L0** full history, **L1** truncation, **L2** observation masking.

## Layout

| Path | What |
|---|---|
| `harness/` | The harness. The policies live in `context_manager.py`. |
| `tests/` | Tests |
| `analysis/feasibility/` | FP2 offline analysis of τ²-bench |
| `paper/` | Paper sources |
| `results/` | Finished runs, tracked in git (see its README) |
| `docs/` | Design spec, notes, literature, course handouts and submissions |

Next steps for FP4: [`docs/notes/fp4-next-steps.md`](docs/notes/fp4-next-steps.md).
