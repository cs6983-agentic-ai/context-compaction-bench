**vLLM engine settings resolved at start-up, per job, from vllm.log (not set by the serve command). Batched tokens: max_num_batched_tokens (* inferred from the compile range, which vLLM sets to it; the A40 log has no scheduler line). Decode graphs up to: largest decode batch (requests) with a captured CUDA graph. Concurrency: requests of the full context length the KV cache holds.**

| Run | Job | GPU | Batched tokens | Decode graphs up to | KV cache tokens | Concurrency |
|---|---|---|---|---|---|---|
| 2026-11-25-core-qwen3.5-9b-seed1-dtai | 3679358_0 | NVIDIA GH200 120GB | 8192 | 512 | 1815387 | 44.32 |
| 2026-11-25-core-qwen3.5-9b-seed2 | 3678714_0 | NVIDIA GH200 120GB | 8192 | 512 | 1815387 | 44.32 |
| 2026-11-26-core-qwen3.5-9b-seed3-dtai | 3684152_0 | NVIDIA GH200 120GB | 8192 | 512 | 1815387 | 44.32 |
| 2026-11-24-core-qwen3.5-9b | 24488165_0 | NVIDIA A40 | 2048* | 256 | 625952 | 15.28 |
