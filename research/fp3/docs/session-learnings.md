# FP3 session learnings

*Group 3 — CS 6983. Written 2026-11-14. Branch `project/fp3-harness`.*

A technical record of what the FP3 harness is, how it is built, the decisions and
bugs behind it, and what the first dry run proved. Honest and specific so FP4 can
build on it without re-deriving anything.

## 1. What was delivered

A working **representative-slice** harness (FP3 = the machinery, not the study):

- **Five pure-Python modules** (no τ²-bench / GPU / API dependency), built TDD-first:
  - `harness/tokens.py` — token counting (cl100k proxy).
  - `harness/trace.py` — JSONL episode logger.
  - `harness/context_manager.py` — `ContextManager` + **L0/L1/L2** policies.
  - `harness/evaluator.py` — gold-write labels: correct / wrong-argument / missing.
  - `harness/viewer.py` — JSONL trace → HTML.
- **τ²-bench integration spine** (`harness/tau2_adapter.py`, `agent.py`, `episode.py`,
  `run.py`, `dryrun.py`).
- **One-command runner** (`python -m harness.run --task 0 --policy L2 --r 0.5`) and a
  **dry-run matrix** (`python -m harness.dryrun`).
- **HTML trace viewer** for the demo (FP5/FP7).
- **18 tests** (15 pure + 3 integration: preload + 2 bridge).

Commits (on `project/fp3-harness`): `cd5540c` tokens+trace, `eeb0ff9` ContextManager,
`c95c46c` orphan-tool fix, `00c8e8d` evaluator, `c0a3010` viewer, `d70010d` scaffold+spec+plan,
`fb63bbb` τ²-API notes + smoke test, `5911192` adapter/agent/preload/runner/dryrun,
`6dd358f` README, `95f2f41` distinct-user dry run.

## 2. Architecture

**One seam.** The entire experiment is a `ContextManager` that rewrites the history the
agent sees before each model call. We subclass τ²-bench's `LLMAgent` and override the
single method that assembles the model's messages — `_generate_next_message`
(`tau2bench/src/tau2/agent/llm_agent.py:115`). `state.system_messages` (pinned policy) is
never compacted; only the view of `state.messages` sent to the model is. The stored
trajectory (`state.messages`) stays complete, so τ²-bench's own bookkeeping is untouched.

**Adapter isolation.** Every τ²-bench-specific call lives in `harness/tau2_adapter.py`:
task loading, gold-write extraction, environment construction, read-tool calls, the
hand-wired `Orchestrator`, and `run_episode`. The other modules see only plain dicts, so
they stay testable without τ²-bench.

**The dict↔Pydantic-Message bridge** (`tau2_adapter.to_dicts` / `from_dicts` /
`compact_view`). τ²-bench uses Pydantic `Message` objects; our tested ContextManager uses
OpenAI-style dicts. The bridge:
1. **Projects** each `Message` to a dict carrying `"_idx"` (its original position), resolving
   each `ToolMessage`'s tool name from the matching `ToolCall.id` (a `ToolMessage` has no
   `name` field).
2. Runs the **unchanged** `compact()` on the dicts.
3. **Maps back** by `"_idx"`: a kept dict → the original `Message` object; a masked tool dict
   (content starts with `"[output hidden:"`) → a `model_copy(deep=True)` of the `ToolMessage`
   with its content replaced. L1 passes dicts by reference and L2 deep-copies, so `"_idx"`
   survives both and ordering is preserved.

This let the TDD'd compaction logic drive the real agent with zero changes.

## 3. Key decisions and learnings

- **Local Ollama for dev.** No OpenAI/Anthropic keys, and the Gemini free-tier quota is
  reserved for other coursework. `qwen2.5:7b-instruct` runs on the Mac, free and unlimited.
- **LiteLLM OpenAI-compatible endpoint.** τ²-bench talks to models through LiteLLM; both
  Ollama (now) and vLLM (Delta, later) expose the same endpoint, so the model is a **config
  string** (`ollama_chat/qwen2.5:7b-instruct` → `hosted_vllm/<model>`). The harness code does
  not change when moving to Delta.
- **Two-venv setup.** The harness is installed **editable into τ²-bench's venv**
  (`uv pip install -e ..` from `tau2bench/`), so one environment has both `tau2` and
  `harness`. All runs/tests use `./tau2bench/.venv/bin/python`.
- **Preload mechanics.** `episode.build_preload` scripts a read-only prefix — user profile,
  then each order, then each order's product details — as `AssistantMessage(tool_calls)` +
  `ToolMessage` pairs, injected via `task.initial_state.message_history`. It is read-only, so
  τ²-bench's `set_state` skips it on DB rebuild (the graded DB is unchanged — matches the
  method). `assert_preload_matches` verifies every preloaded output equals the live read-tool
  output on the initial DB.
- **Budget** `B = P + 0.25·D_ref` (`episode.budget_B`). Verified per user: P ≈ 5.1k
  (mia_garcia) to 11.4k (fatima_johnson) cl100k tokens; B from 5,553 to 11,876.
- **DB-only evaluation.** We run τ²-bench's evaluator with `EvaluationType.ENV` to get the DB
  reward without the retail NL-assertion LLM judge (which would need an API model and would
  also see the preloaded records). Per-write labels come from our own `evaluator.label_writes`.

## 4. Bugs and edge-cases caught

- **Orphaned tool-result after truncation** (fixed, `c95c46c`). L1 could drop an assistant
  `tool_call` while keeping its `tool` result — which an OpenAI-compatible endpoint rejects
  ("tool message with no preceding tool_calls"). Would have crashed real episodes with a
  cryptic error. Fixed with `_strip_leading_orphan_tools` + a regression test
  (`tests/test_context_manager_pairing.py`). Caught in review, before it hit the live loop.
- **Empty-AssistantMessage model flake** (documented, not patched). The 7B occasionally emits
  a turn with neither content nor tool_calls, which τ²-bench rejects
  (`AssistantMessage must have either content or tool_calls`). It hit task 11 / L0 in the dry
  run. It is **nondeterministic model flakiness, not a compaction bug** — the same task's L1
  and L2 runs completed, and L0 does no compaction. `dryrun.py` caught it, recorded `ERROR`,
  and finished the matrix. FP4 mitigation: bump `num_retries`; rarer on a stronger model.

## 5. Dry-run results (5 distinct users × {L0, L1, L2}, seed 1, `out/dryrun_results.csv`)

| task | user | B | policy | reward | labels | agent writes |
|---|---|---|---|---|---|---|
| 0 | yusuf_rossi | 9449 | L0/L1/L2 | 0.0 | missing | 6/1/1 |
| 5 | mei_kovacs | 9431 | L0/L1/L2 | 0.0 | missing | 1/1/1 |
| 11 | mia_garcia | 5553 | **L0 crashed** / L1 / L2 | 0.0 | wrong-arg + missing | —/1/1 |
| 15 | fatima_johnson | 11876 | L0/L1/L2 | 0.0 | missing | 0 |
| 18 | mei_davis | 8335 | L0/L1/L2 | 0.0 | missing | 0 |

**What it confirms:**
- **The manipulation is real and policy-dependent:** across traces, **L0 never compacts
  (0 events)** while **L1 and L2 fire repeatedly** — the designed contrast.
- **Per-task budgets vary** with account size (B 5,553–11,876), demonstrating `B = P + 0.25·D_ref`.
- **The evaluator differentiates** `missing` vs `wrong-argument` from real agent behavior, and
  is verified against gold replay (`tests/test_evaluator.py`: known-correct → all `correct`).
- **All rewards are 0.0** — expected and documented: the 7B is a weak tool-caller (it drops the
  `#` on order ids and picks wrong write tools). FP3 proves the harness *measures* faithfully;
  good scores are an FP4 concern (stronger model on Delta).

## 6. Scope boundary

In FP3: retail; L0/L1/L2; correct/wrong-argument/missing; account preload; one-command run;
JSONL traces; HTML viewer; 5×3 dry run. Deferred to FP4: L3/L4, airline, provenance labeling,
same-customer-confusion, re-lookups/re-asks, full Hungarian matching, the compute sweep on
NCSA Delta. See `fp4-next-steps.md`.
