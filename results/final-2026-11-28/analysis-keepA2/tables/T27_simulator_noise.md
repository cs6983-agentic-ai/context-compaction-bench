**Simulator non-determinism (descriptive; no verdict). Blocks (domain, task, seed) with a complete episode in every condition whose first user-simulator message (reply to the fixed greeting, same input and seed in every condition) is not the same in all conditions; every block counts, A2 blocks included. Cross-check rows: the same episode ids re-run on another GPU, compared episode by episode. The differences come from vLLM batching (see T27_engine_settings).**

| Comparison | Seed | Units | N | Differ | Differ % |
|---|---|---|---|---|---|
| conditions of a block | 1 | blocks | 129 | 89 | 69.0 |
| conditions of a block | 2 | blocks | 129 | 82 | 63.6 |
| conditions of a block | 3 | blocks | 129 | 82 | 63.6 |
| results/2026-11-24-core-qwen3.5-9b vs results/2026-11-25-core-qwen3.5-9b-seed1-dtai | 1 | episodes | 113 | 64 | 56.6 |
