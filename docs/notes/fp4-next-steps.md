# FP4 next steps

*Group 3 — CS 6983. Written 2026-11-14. Builds on the FP3 harness (`project/fp3-harness`)
and the FP2 method (`docs/design/spec.md`, `docs/submissions/FP2_Group3_Related_Work_Method.pdf`).*

FP4 = the study + repo + paper. The FP3 harness runs end-to-end; FP4 turns it into
credible, comprehensive results. Items are ordered by impact on result quality.

## A. Delta / vLLM bring-up (unblocks everything else)

You are added to ACCESS allocation **CIS261787** (NCSA Delta). Steps:

1. **Account + SSH.** Create/confirm an ACCESS ID, accept the Delta allocation, then
   `ssh <user>@login.delta.ncsa.illinois.edu`. Confirm GPU queue access (`sinfo`, `accounts`).
2. **Environment.** Clone the repo (or just τ²-bench + `harness`) into project space, `uv sync`
   τ²-bench, `uv pip install -e ..` the harness, as locally. Load a CUDA module; install vLLM
   into the venv.
3. **Serve a model with vLLM** on a GPU node via SLURM (`srun`/`sbatch`), exposing the
   **OpenAI-compatible** endpoint:
   `vllm serve Qwen/Qwen3-8B --port 8000 --max-model-len 40960` (the method's 40,960-token
   window; no RoPE scaling needed).
4. **Point the harness at it** — no code change, just the model string and api base:
   `--model hosted_vllm/Qwen/Qwen3-8B` (set `api_base=http://<node>:8000/v1` in `RunConfig`
   / `llm_args`). Run the smoke + one dry-run cell first to confirm tool-calling parity.
5. **Budget check.** Core sweep estimate is 10–32 GPU-hours; the allocation has ~11k
   GPU-hour-equivalents (743k credits ÷ 66.7). Log GPU-hours per tier.

## B. Gaps to close (prioritized by impact on result quality)

1. **Stronger model (biggest lever).** The 7B produces all-0.0 rewards and the empty-message
   flake. Qwen3-8B/9B (method's core model) on Delta will actually solve a share of tasks, so
   policy *differences* become measurable. Serves **every RQ** — without non-zero success, RQ1
   (kept-fraction × accuracy) and RQ4 (tokens/success) have no signal.
2. **Richer traces + viewer.** Log the **full compacted view** sent each call and the
   **gold-write match detail**; have the viewer render context **before/after each compaction**
   and each gold write's label with its matched call. Needed for the FP5/FP7 demo and for
   debugging provenance. (Trace currently logs counts + the compaction event, not the full view.)
3. **Full evaluator** (RQ2/RQ3). Add: **Hungarian** matching (optimal, replacing greedy);
   **same-customer-confusion** (a write targeting another of the customer's records);
   **provenance labels** per gold-write leaf (dialogue / record-only / derived) + instruction
   source (user/tool/both/derived); **re-lookups** (re-reading a seen record) and **re-asks**
   (asking the user to restate); **tokens-per-successful-episode**. These are the measures RQ2
   (provenance crossover) and RQ3 (failure/recovery) are defined on.
4. **Real Qwen tokenizer** (replaces the cl100k proxy in `tokens.py`). B and the kept fractions
   must be computed with the agent's own tokenizer, per the method; load `Qwen/Qwen3-*`
   `tokenizer.json`. Affects where compaction fires → affects every result. One-line swap of `_ENC`.
5. **L3 (LLM summarization) + L4 (hybrid).** Implement the two deferred policies: fold oldest
   messages into a running summary capped at `min(512, 0.25·r·B)`, role-typed input, OpenHands
   condenser prompt (method §2.3). Required for RQ1's full 13-condition ranking and RQ4's hybrid.
6. **Scale to the full design.** Both domains (airline + retail), all 129 tasks (26 airline +
   103 retail), 2–3 seeds, 13 conditions (L0 + L1–L4 × r∈{0.3,0.5,0.7}). Parallelize — B is
   fixed in advance, so all conditions replay independently (method §2.6).
7. **Determinism / reproducibility.** vLLM is not bitwise-deterministic and the user sim runs at
   T=0.7, so reproduce by **replaying logged traces**, not re-running. Ensure the harness logs
   seeds, model versions, configs, and full raw traces (FP4 is graded on this).
8. **Verify compaction firing-rate ≥ 70%** on the real tokenizer (method threshold, §2.7). If
   below, lower the 0.25 factor before the sweep. Currently with the cl100k proxy, L1/L2 fire
   on the retail preloads — re-check once the Qwen tokenizer is in.
9. **Empty-message robustness.** Bump `num_retries` in `llm_args` (or retry the turn) so the
   nondeterministic empty-AssistantMessage flake doesn't drop episodes. Rarer on a stronger
   model but worth hardening for a clean sweep.
10. **Preload per-order products.** `build_preload` currently dedupes products **globally**; the
    method describes products listed **per order**. Switch to per-order (accept repeats) for
    fidelity, or document the dedup as an intentional token-saving deviation.

## C. Mapping to the FP2 research questions

- **RQ1 (policy × kept fraction):** needs #1 (signal), #5 (L3/L4), #6 (13 conditions), #4 (tokenizer).
- **RQ2 (provenance crossover):** needs #3 (provenance labels + same-customer-confusion).
- **RQ3 (failure & recovery):** needs #3 (missing vs wrong-argument given matched, re-lookups, re-asks).
- **RQ4 (cost):** needs #3 (tokens-per-success) + #1 (non-zero success to normalize against).

## D. Suggested order

Delta up (A) → stronger model + tokenizer (#1, #4) → re-run the 5×3 dry run to confirm non-zero
rewards and firing-rate → full evaluator (#3) + richer traces (#2) → L3/L4 (#5) → full sweep (#6)
→ analysis + paper (reproducibility #7 throughout).
