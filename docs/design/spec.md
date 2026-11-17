# FP3 Agentic Harness — Design Spec

*CS 6983 Agentic AI — Group 3. Written 2026-11-14. Deliverable due ~2026-11-21.*

## 1. Purpose and scope

FP3 is the **agentic harness**: a working pipeline with agentic tasks, an agentic
AI system, and an evaluation component. It is **not** the experiment (that is FP4).

This spec implements the **representative slice** of the FP2 method — enough to
demonstrate a complete, honest, demoable harness that is the exact skeleton the
full study (FP4) extends.

### In scope (FP3)
- Domain: **retail only**.
- Context policies: **L0** (full history), **L1** (truncation), **L2** (observation masking).
- Evaluator labels: **correct / wrong-argument / missing** per gold write.
- **Account preload** episode builder with correctness assertions.
- One-command runner, JSONL trace logging, minimal HTML trace viewer.
- Dry run: 5 tasks × {L0, L1, L2} × {r = 0.5} × 1 seed = **15 episodes**.

### Out of scope (deferred to FP4)
- L3 (LLM summarization) and L4 (mask-and-summarize hybrid).
- Airline domain.
- Provenance labeling, same-customer-confusion, re-lookups / re-asks.
- Stretch tiers, mixed-effects regressions, bootstrap CIs, two-annotator κ.
- Self-hosting on NCSA Delta / vLLM (parallel non-blocking track; FP4 concern).

### Non-goals
- Clean scientific results. FP3 proves the machinery runs and produces correct
  labels on known-good input. Agent quality under a small local model is not judged.

## 2. Backend decision

- **Dev backend: Ollama + Qwen2.5-7B-Instruct, local on the Mac.** Free, no quota
  burn, no bureaucracy. Fallback model: Llama-3.2-3B if RAM-constrained.
- τ²-bench talks to models through **LiteLLM**. Both Ollama (now) and vLLM (later,
  on Delta) expose the same OpenAI-compatible endpoint, so the model is a **config
  string** (`ollama_chat/qwen2.5:7b` now → `hosted_vllm/Qwen3.5-9B` later). The
  harness code does not change when moving to Delta.
- **No API keys** (no OpenAI/Anthropic); the Google/Gemini free-tier quota is
  scarce and reserved for other coursework, so it is not used here.

## 3. Architecture

```
tasks.json
   │
   ▼
[episode builder] ── preload (retail: profile → each order → product details,
   │                 injected via task.initial_state.message_history)
   ▼
[CompactingAgent] ◄──► [τ²-bench environment]   (read/write tools, user simulator)
   │   subclass of τ²-bench's LLM agent; before each model call,
   │   runs ContextManager.compact(history)
   ▼
[trace logger] ── JSONL: compacted view, tool calls/results, compaction events, token counts
   │
   ▼
[evaluator] ── match agent writes ↔ gold writes → {correct, wrong-argument, missing}
   │
   ├──► results table (CSV/JSON)
   └──► [viewer] ── static HTML: context before/after each compaction + each gold write's outcome
```

The entire experimental lever is **one seam**: a `ContextManager` that rewrites
the history the agent sees before each model call. The pinned system prompt,
domain policy, and tool schemas are never compacted.

## 4. Components

### 4.1 `context_manager.py`
- `ContextManager` interface: `compact(messages) -> (compacted_messages, compaction_event | None)`.
- Constructed with `trigger_budget_B` and kept fraction `r`.
- **L0** — identity, no compaction (reference condition).
- **L1 — truncation** — if `tokens(history) > B`, drop oldest messages until `≤ r·B`.
- **L2 — observation masking** — replace oldest *tool results* with a one-line
  placeholder that keeps tool name + args (IDs stay visible), until `≤ r·B`; if
  masking every eligible result still exceeds the target, truncate the oldest turns.
- **Never-compact-newest rule:** the newest tool call + its result, and the pinned
  prefix, are never compacted; if they alone exceed `r·B`, log the overshoot.
- **Token counting:** `tiktoken` cl100k_base as a proxy (reuses FP2 `common.py`
  discipline). The real Qwen tokenizer swaps in for FP4 — a one-line change.
- Each firing returns a `compaction_event` (policy, r, tokens before/after, rule applied).

### 4.2 `agent.py`
- `CompactingAgent`: subclass of τ²-bench's LLM function-calling agent.
- Overrides the **single** method that assembles the message list sent to the
  model, inserting `ContextManager.compact()` and logging the event.
- **Exact base class + method name is a Day-1 discovery task** against the pinned
  clone (`96a3ef9`). Not guessed here.

### 4.3 `episode.py`
- **Preload builder (retail):** scripted prefix of read-only lookups — user
  profile, then each order followed by its products' details — as assistant
  tool-call turns + tool outputs, ending with the standard greeting. Injected via
  `task.initial_state.message_history`.
- **Assertion:** each preloaded output equals the domain read tool's output on the
  initial DB (the FP2 feasibility claim, actually verified in code).
- **Single-episode runner:** builds the episode, runs agent ↔ environment ↔ user
  simulator to termination, hands the trace to the logger.
- `B` per task from a helper `B = P + 0.25 · D_ref`, reusing FP2 `out/` budget data.

### 4.4 `evaluator.py`
- Match agent write-calls to gold writes of the same tool (greedy/Hungarian).
- Normalized multiset comparison of argument leaves; canonicalize newly created IDs first.
- Label each gold write: `correct` (matched, all leaves equal) / `wrong-argument`
  (matched, ≥1 leaf differs) / `missing` (not matched).
- Output per-episode JSON. No LLM judge.

### 4.5 `trace.py`
- JSONL logger, one record per agent step: compacted view sent, model tool
  calls/results, compaction events, token counts, final reward.
- Reproducibility backbone (FP4 grading) and the viewer's input.

### 4.6 `run.py`
- CLI: `python -m harness.run --domain retail --task 37 --policy L2 --r 0.5 --seed 1 --model ollama_chat/qwen2.5:7b`
- One episode → trace JSONL + result JSON in `out/`.

### 4.7 `viewer.py`
- Renders a JSONL trace to a static HTML page: context before/after each
  compaction, and each gold write's outcome with its label. Satisfies the method's
  one-command demo requirement for FP5/FP7.

### 4.8 `dryrun.py`
- Loops 5 tasks × {L0, L1, L2} × {r = 0.5} × seed 1 = 15 episodes → results table (CSV/JSON).

## 5. Project layout

Paths are from the repo root. The harness was built under `00-project/research/fp3/` and moved to the
repo root in the 2026-11-17 restructure.

```
tau2bench/              # the pinned clone (gitignored), shared with analysis/feasibility
harness/
  __init__.py
  config.py             # model string, api_base, domain, policy, r, seed, budget
  context_manager.py
  agent.py
  episode.py
  evaluator.py
  trace.py
  run.py
  viewer.py
  dryrun.py
tests/
  test_context_manager.py
  test_evaluator.py
  test_episode_preload.py
out/                    # scratch traces, results (gitignored)
docs/design/spec.md     # this file
README.md
```

## 6. Data flow

`tasks.json` → episode builder (preload) → `CompactingAgent` (ContextManager
compacts history each turn) ↔ τ²-bench environment (read/write tools, user
simulator) → trace logger (JSONL) → evaluator (labels) → results table + viewer.

## 7. Testing

- `test_context_manager.py`: token math; never-compact-newest; `≤ r·B` target met;
  L2 preserves tool names/args.
- `test_evaluator.py`: feed the gold trajectory → every write labeled `correct`
  (gold replay scores 1.0, a known-good oracle); corrupt one arg → `wrong-argument`;
  drop one write → `missing`.
- `test_episode_preload.py`: preloaded output == read-tool output on initial DB.
- Integration: the 15-episode dry run completes and produces a table.

## 8. Week plan (today = Fri 11/14 → due ~Fri 11/21)

| Day | Target | De-risks |
|---|---|---|
| 1 (today) | Reuse τ²-bench clone; `uv sync`; Ollama + Qwen2.5-7B; run ONE unmodified retail task through the stock agent → native reward + trace. Email Caglar Yildirim for Delta access (parallel). | The agent loop |
| 2 | `ContextManager` + L0 + `CompactingAgent`; confirm L0 == stock; start L1. | The seam |
| 3 | L1 + L2 + unit tests + token counting. | The policies |
| 4 | Evaluator + tests against gold replay. | The hardest module |
| 5 | Preload builder + assertions; one-command runner; JSONL traces. | The design's core |
| 6 | Dry run (15 episodes); minimal HTML viewer; results table. | The deliverable |
| 7 | Buffer, README, FP3 writeup, demo rehearsal. | Slack |

**Fallback if a wall appears:** collapse to L0 vs L1 on one task with τ²-bench's
native reward — still a valid FP3.

## 9. Team split (4 people, one machine → git branches + module ownership)

- **A:** env + agent loop + ContextManager (the seam).
- **B:** evaluator + tests.
- **C:** episode builder/preload + runner CLI.
- **D:** trace logger + viewer + Delta access track + README/writeup.

## 10. Risks and mitigations

- **τ²-bench agent seam unknown** → Day-1 discovery task; abstract interface so the
  override point is isolated.
- **Small local model tool-calls poorly** → FP3 does not judge agent quality;
  evaluator is tested on gold replay, not on the model's output.
- **Compaction rarely fires at these budgets** → log firing rate in the dry run;
  it is a reported diagnostic, not a blocker for FP3.
- **Delta access slips** → fully decoupled; FP3 runs entirely on the local Mac.
- **Beginner team, holiday approaching** → Day-7 buffer + explicit fallback scope.
