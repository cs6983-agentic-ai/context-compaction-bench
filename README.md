# context-compaction-bench

Group 3, CS 6983 (Agentic AI, Fall 2026).

**Question:** when an agent's chat history is compacted to fit a token budget, does it still
call tools with the right arguments?

We run τ²-bench customer-service episodes under different compaction policies, then label each
expected write **correct**, **wrong-argument** or **missing**.

## Setup

```bash
# local model
brew install ollama && ollama serve &
ollama pull qwen2.5:7b-instruct

# τ²-bench (pinned) + our harness, in one venv
git clone https://github.com/sierra-research/tau2-bench tau2bench
cd tau2bench && git checkout 96a3ef9 && uv sync
uv pip install --python .venv/bin/python websockets -e ..
cd ..
```

## Run

```bash
PY=./tau2bench/.venv/bin/python

$PY -m harness.run --task 0 --policy L2 --r 0.5 --seed 1   # one episode
$PY -m harness.viewer out/retail_0_L2_r0.5_s1.jsonl        # trace -> HTML
$PY -m harness.dryrun --n-tasks 5 --max-steps 20           # 5 tasks x L0/L1/L2
$PY -m pytest tests -q                                     # tests
```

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
