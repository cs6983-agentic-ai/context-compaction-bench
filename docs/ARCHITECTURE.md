# Architecture: a guided tour

This is the map for the FP7 live code walkthrough. It says what each file does, how the files
hand data to each other, and how one episode moves through the code from a manifest row to a
row in a CSV. Every function and file named here exists in the repo at the time of writing
(branch `fp4`, after commit `6879b64`). Parts that are planned but not built yet are marked
**not built** or **in progress**.

The design behind it is `docs/superpowers/specs/2026-11-19-fp4-design.md` (cited "spec §n").
The method it implements is `paper/fp2/method.md` (cited "FP2 §n"). Every place where the code
departs from either one is listed in `docs/DEVIATIONS.md` (cited "D1"–"D67").

*Update 2026-11-28:* the state table in §2 and the run and seed lines below are current as of
the final analysis (seeds 1-3, `results/final-2026-11-28/`). Other sections still describe the code at `6879b64`.

Contents

1. [The big picture: three layers and their files](#1-the-big-picture-three-layers-and-their-files)
2. [What is built and what is not](#2-what-is-built-and-what-is-not)
3. [Layer 1: the harness (`harness/`)](#3-layer-1-the-harness-harness)
4. [Layer 2: the evaluator (`harness/evaluation/`)](#4-layer-2-the-evaluator-harnessevaluation)
5. [Layer 3: the analysis (`analysis/study/`)](#5-layer-3-the-analysis-analysisstudy)
6. [Running on Delta: `slurm/` and the Makefile](#6-running-on-delta-slurm-and-the-makefile)
7. [The life of one episode](#7-the-life-of-one-episode)
8. [The trace format](#8-the-trace-format)
9. [How to verify the claims: which test proves what](#9-how-to-verify-the-claims-which-test-proves-what)
10. [Frozen artefacts and where they live](#10-frozen-artefacts-and-where-they-live)
11. [Module sizes](#11-module-sizes)
12. [Known gaps between the spec and the code](#12-known-gaps-between-the-spec-and-the-code)

---

## 1. The big picture: three layers and their files

The study asks one question: when an agent's chat history is compacted to fit a token budget,
does it still call tools with the right arguments? To answer it, the code runs τ²-bench
customer-service conversations under five context policies (L0–L4), saves everything that
happened, then grades and analyses the saved files.

The code is split into three layers, and they talk to each other only through files on disk.
We chose this because layer 1 needs a GPU and layers 2 and 3 do not, so the evaluator and the
analysis can be built, fixed and re-run on a laptop from committed traces (spec §5).

```
  inputs (committed)                       LAYER 1  harness/            needs vLLM on a GPU
  ───────────────────                      ─────────────────────────────────────────────
  manifests/core-<model>.json  ─┐          sweep.py   manifest -> episode specs -> shards
  budgets/<model>.json          ├────────► episode.py run_one(): preload, budget, manager,
  preflight/<model>.json       ─┘                     CompactingAgent, τ² orchestrator
  tau2bench/ (pinned clone)                agent.py + context_manager.py + summarizer.py
                                                       │
                                                       │  results/<run>/episodes/
                                                       │    <id>.sim.json.gz     (τ² trajectory)
                                                       │    <id>.trace.jsonl.gz  (our records)
                                                       │    <id>.result.json     (quick summary)
                                                       │  results/<run>/run.json, attempts.csv
                                                       ▼
                                           LAYER 2  harness/evaluation/   laptop, no GPU
                                           ─────────────────────────────────────────────
                                           matching.py   gold write <-> agent call, labels
                                           provenance.py where each gold value came from
                                           measures.py   view reconstruction (+ more, planned)
                                           run_eval.py   CLI (in progress)
                                                       │
                                                       │  results/<run>/eval/
                                                       │    episodes.csv  gold_writes.csv
                                                       │    leaves.csv    agent_writes.csv
                                                       ▼
                                           LAYER 3  analysis/study/       laptop, no GPU
                                           ─────────────────────────────────────────────
                                           stats.py       paired cluster bootstrap, Holm, TOST
                                           hypotheses.py  verdict per hypothesis (PREREG rules)
                                           figures.py     F1 F3 F5 F7, tables T1 T9
                                           __main__.py    python -m analysis.study --run ...
                                                       │
                                                       ▼
                                           results/<run>/analysis/figures/*.png|pdf|csv
                                           results/<run>/analysis/tables/*.csv|tex|md
```

The file contracts between the layers:

| Contract | Written by | Read by | Defined in |
|---|---|---|---|
| `<id>.sim.json.gz`: τ²'s `SimulationRun` (every message, tool errors, usage, termination) | `episode.run_one` | `measures.reconstruct_view`, `tau2_adapter.load_simulation`, the evaluator | τ²'s data model; spec §6.7 |
| `<id>.trace.jsonl.gz`: our records (`meta`, `compaction`, `summarizer_call`, `model_call`, `early_end`, `end`) | `trace.TraceWriter` | `measures.reconstruct_view`, `viewer.py`, `sweep.py` (resume) | `harness/trace.py` docstring, schema version 1 (frozen) |
| `run.json`, `attempts.csv` | `runlog.RunRecord`, `runlog.AttemptLog`, merged by `runlog.collect` | the user (provenance, SU) | `harness/runlog.py` docstring |
| `eval/*.csv` | `run_eval.py` (in progress) using `matching.episode_rows` | `analysis/study/__main__.py` | column lists in the `matching.py` docstring and the `figures.py` docstring |

Layers 2 and 3 still need the τ² clone, because the evaluator reads the initial databases and
the gold writes from it (spec §7).

---

## 2. What is built and what is not

| Part | Spec tier | State |
|---|---|---|
| Defects 1–9 fixed, each behind a test | MUST | built (see §9) |
| Tokenizer in the model's chat format, frozen budgets, step cap | MUST | built; `budgets/` committed |
| Airline + per-order retail preload, preflight over 129 tasks | MUST | built; `preflight/` committed |
| L0–L4 policies, L3/L4 summarizer with the system-block summary | MUST | built |
| Agent robustness (empty reply, overflow, infra errors) | MUST | built |
| Trace format v1 + exact view reconstruction | MUST | built |
| Resumable sweep, `run.json`, `attempts.csv`, SLURM scripts | MUST | built |
| Offline firing replay + `make reproduce` for budgets and replay | MUST | built; `results/replay/` committed |
| Smoke test runner (`harness/smoke.py`, `slurm/smoke.sbatch`) | MUST | built; run in `results/2026-11-23-smoke-qwen3.5-9b/` (gate G1) |
| Pilot and sweep runs | MUST | pilot + canary in `results/2026-11-24-pilot-qwen3.5-9b/` (gate G2); sweep seeds 1–3 done (`results/2026-11-25-core-qwen3.5-9b-seed1-dtai/`, `-seed2/`, `results/2026-11-26-core-qwen3.5-9b-seed3-dtai/`; D53, D54, D56); final analysis in `results/final-2026-11-28/` (PREREG A4) |
| Evaluator: matching, labels, leaf scoring | MUST | built (`matching.py`) |
| Evaluator: instruction-level provenance, `CustomerIndex` | MUST | built (`provenance.py`) |
| Evaluator: per-episode provenance label (H2's primary stratifier) | MUST | built (`provenance.episode_labels`) |
| Evaluator: value-in-context, under-pressure, tokens-since-visible, confusion rates, success, tokens | MUST | built (`measures.py`, `run_eval.py`) |
| `run_eval.py` CLI writing `eval/*.csv` | MUST | built (`make eval`) |
| Statistics core, hypothesis verdicts, F1/F3/F5/F7/T1/T9 | MUST | built; verdict thresholds follow the approved `PREREG.md` |
| `analysis/study/PREREG.md` (approved, frozen) | MUST | done: approved 2026-11-20, frozen before the pilot (commit `ee1160d`) |
| Viewer showing the context before/after each compaction | SHOULD | minimal FP3 table viewer; the full viewer is in progress |
| Annotation tooling (`analysis/annotate/`) | SHOULD | built; labelling not done yet (needs teammates) |
| `numbers.tex`, remaining figures, GEE | SHOULD | built (`numbers.py`, `present.py`, `gee.py`) |

---

## 3. Layer 1: the harness (`harness/`)

Read the modules in this order: config → tau2_adapter → tokens → budgets → episode →
context_manager → summarizer → agent → errors → trace → sweep. The rest are helpers and CLIs.

### `config.py` — one episode's settings (54 lines)
- **Purpose:** `RunConfig`, a frozen dataclass holding everything one episode needs: domain,
  task, policy, r, seed, models, endpoints, limits, tokenizer, budgets file, HF revisions.
  `TAU2_SHA` pins the τ²-bench commit.
- **Key functions:** `llm_args(cfg)` builds **new** agent and user-simulator argument dicts for
  every episode (agent T = 0, max_tokens 2048; simulator T = 0.7). They must be new because
  τ²'s `set_seed` writes into them (defect 3). `summarizer_args(cfg)` gives L3/L4's
  summarizer the agent's model, endpoint and seed.
- **Spec:** §6.1, §6.6.

### `tau2_adapter.py` — the only door to τ²-bench (425 lines)
- **Purpose:** every import of τ² lives here, so the rest of the harness works on plain
  OpenAI-style dicts. Two jobs: load tasks, gold writes and environments and run an episode;
  and translate τ²'s Pydantic messages to dicts and back.
- **Key functions to show:**
  - `to_dicts(messages)` / `from_dicts(compacted, original)`: the bridge. Each dict carries
    `_idx`, its position in the full history, so `from_dicts` can hand τ² the original
    message objects. Masked tool results become deep copies with the placeholder text; the
    user-query stub becomes a fresh `UserMessage` that never enters the trajectory.
  - `run_episode(...)`: builds the `CompactingAgent`, τ²'s user simulator and an
    `Orchestrator`, runs it, and turns an agent-side exception into a recorded ending with
    `close_early`.
  - `replay_gold(...)`: replays the gold writes after the preload and raises
    `GoldReplayError` if one fails (defect 4; τ²'s own evaluator swallows these errors).
  - `WRITE_TOOLS`, `extract_agent_writes`, `message_stats` (tool-call parse failures, usage).
- **Spec:** §5 ("the ONLY module importing τ²-bench"), §6.5, §6.6.

### `tokens.py` — counting tokens the way the model sees them (229 lines)
- **Purpose:** count the history in the agent model's own chat format. `configure(spec)`
  picks the tokenizer once per process: `cl100k` (tests), a local `tokenizer.json`, or
  `hf:<repo>@<sha>`; the short names `qwen3-8b` and `qwen3.5-9b` map to pinned revisions.
- **Key functions:** `render_message` (ChatML; Qwen3 renders tool calls as JSON, Qwen3.5 as
  XML), `count_tokens(messages)`, `count_text`, `tokenizer_sha256`, `fetch` (download the
  pinned tokenizers: `python -m harness.tokens fetch`).
- **Spec:** §6.2; D6 (calibrated to within 0.06% of the real chat templates).

### `budgets.py` — the frozen trigger budget B per task (275 lines)
- **Purpose:** compute and freeze each task's budget. P is the preload's tokens, D_ref the
  median live-dialogue tokens over τ²'s four gpt-4.1 reference trials (re-fetches of preloaded
  records removed), and **B = P + 0.25·D_ref**. The targets are r·B for r ∈ {0.3, 0.5, 0.7}.
  Also computes the step cap: ceil(p99 of reference step counts) + 1 = 44 (D5).
- **Inputs/outputs:** reference trajectories in the τ² clone + `episode.build_preload` →
  `budgets/<model-slug>.json` (header with tokenizer hash, τ² SHA, git SHA; one row per task).
- **Key functions:** `task_record`, `live_dialogue`, `budget_B`, `build_budgets`, and
  `episode_budget(cfg, preload)`, which `run_one` calls: it reads B, the target and the step
  cap from the file and refuses a file built with another tokenizer or another preload
  (`BudgetMismatch`). This replaced FP3's hard-coded `d_ref_tokens=1900`, `max_steps=30`
  (defect 5).
- **CLI:** `python -m harness.budgets --tokenizer qwen3.5-9b --out budgets/qwen3.5-9b.json`.
- **Spec:** §6.2, §6.6; FP2 §2.4; D5, D6, D7.

### `replay.py` — does compaction actually fire? (164 lines)
- **Purpose:** an offline check with no GPU and no LLM. Each reference trial is replayed as an
  episode would see it, through `make_manager("L1", B, r).compact`, to report the firing rate
  (FP2 threshold ≥ 70%) and whether the customer had stated a request before the first firing
  (new gate, D8).
- **Key functions:** `replay_trial`, `replay_all`, `request_match` with `REQUEST_TERMS`.
- **Output:** `results/replay/<model>.json` and `<model>.first_fire.csv` (committed).
- **Spec:** §6.2, §11 gate G2.

### `preflight.py` — checks over all 129 tasks before any GPU run (200 lines)
- **Purpose:** prove the inputs are sound before spending SU. Per task (`check_task`): every
  preloaded output equals the live read; every effective gold write succeeds after the preload
  and the excluded ones fail; the gold trajectory scores 1.0 and the preload alone scores 0.0.
  Then `overflow_check` (worst case P + pinned prompt + 2·D_ref under the 40,960 window) and
  `check_clone` (τ² at the pinned SHA, clean tree).
- **Key function for the sweep:** `require_preflight(path, tokenizer)` exits unless the
  report exists, says `ok`, and matches the τ² SHA and tokenizer.
- **Output:** `preflight/<model>.json` (committed; both are `ok`).
- **Spec:** §6.5; D2, D4.

### `episode.py` — study tasks, preload, and `run_one` (319 lines, over the 300 target)
- **Purpose:** what an episode is. The study tasks (26 airline + 103 retail with an effective
  gold write), `EXCLUDED_GOLD` and `NOOP_GOLD`, the account preload, and `run_one`, which runs
  one episode and writes its files.
- **Preload:** `build_preload` scripts READ-only lookups at the start of the conversation:
  airline = profile then every reservation; retail = profile then each order followed by that
  order's product details (D3). It ends with an agent greeting. `assert_preload_matches`
  checks every output against the live tool.
- **Key functions:** `task_ids`, `effective_gold_writes`, `_resolve_user_id` (airline tasks
  that name only a reservation), `build_preload`, `episode_meta`, `run_one`. §7 walks through
  `run_one` line by line.
- **Spec:** §6.5, §6.7; FP2 §2.2.

### `context_manager.py` — the five policies (405 lines, over the 300 target)
The policies under test. One stateful manager per episode.

- **Input/output:** `compact(history)` gets the full history as dicts before every model call
  and returns `(view, event_or_None)`: what the model sees after the pinned system prompt,
  plus a compaction event if a round fired.
- **The trigger (defect 1):** fire only when the *visible* history (plus any summary) exceeds
  B; then compact it to at most r·B and count one round. The view then grows back to B before
  the next round. That is the sawtooth of FP2 §2.3 (diagram in §7). FP3 compared the *full*
  history to B, so once past B it fired on every call (a sliding window).
- **State:** `dropped`, `masked`, `summarized`, `summary`, `rounds`, `stub_inserts`, all keyed
  by message index. History only grows, so an index never changes meaning.
- **Units (defect 6):** `units(history)` groups an assistant message with all of its tool
  results. Units are dropped whole, so a view never holds an orphan result.
  `protected(...)` keeps the newest unit and the newest tool unit (D11).
- **User-query guard (defect 7):** `render_view` puts `STUB_USER_TEXT` first if no user turn is
  visible, because Qwen3.5's chat template rejects such a view (D10).
- **Policies:**
  - `L0`: never fires (the reference).
  - `L1`: drop the oldest units (`_truncate_oldest`).
  - `L2`: replace the oldest tool results with `placeholder(...)` text
    `[output hidden: tool({...args})]`; if still over r·B, truncate (defect 2: always, D12).
  - `L3` and `L4`, via `SummarizingManager`: fold the oldest units into a running summary.
    L3 folds any unit; L4 folds only tool units and keeps customer turns and agent messages
    without tool calls verbatim. Text the agent writes in a tool-call message is folded with
    its unit (87% of live tool-call messages carry text; D20 correction).
    The summary cap C is reserved *before* the call (`_choose_fold`), the summary is
    returned by `summary_block()` and placed in the system message (D16, D17, D20).
- **Key functions to show:** `ContextManager.compact`, `_fire`, `L2._compact_round`,
  `SummarizingManager._compact_round`, `snapshot`, `render_view`, `make_manager`.
- **Spec:** §6.3, §6.4; FP2 §2.3; D9–D12, D16, D17, D20.

### `summarizer.py` and `prompts/` — L3/L4 summaries (290 lines)
- **Purpose:** `summarize(...)` builds the summarizer's input as role-typed, escaped
  `<EVENT role=...>` blocks plus the still-visible dialogue as read-only `<CONTEXT>`
  (`build_input`, `render_events`), makes one request per round (max_tokens = C), and handles
  failures: `finish_reason == length` → the text is used as written, with no re-ask
  (`Outcome.length` records it; D49 replaced D18's half-limit re-ask); any accepted text is
  hard-cut to the cap C with our tokenizer (`cut_to`); empty reply or exception, infrastructure errors included → return `text=None` (`infra`
  set for an endpoint failure), so the manager keeps the old summary and drops the units it
  would have folded; the episode goes on and is not re-run (D39, which replaces D19).
- **Implementations:** `Summarizer` is a protocol. `FakeSummarizer` is scripted (tests).
  `LiteLLMSummarizer` calls the agent's own model at T = 0 with the episode seed.
- **Cap:** `summary_cap(B, r)` = min(512, ⌊0.25·r·B⌋).
- **Prompts:** `harness/prompts/summarize_L3.txt`, `summarize_L4.txt`; hashed by
  `prompt_sha256` into the trace meta.
- **Spec:** §6.4; FP2 §2.3.

### `agent.py` — `CompactingAgent` (121 lines)
- **Purpose:** τ²'s `LLMAgent`, with one method overridden: `_generate_next_message`. Before
  each model call it turns `state.messages` into dicts, asks the manager for the view, writes
  a `compaction` record if a round fired, and sends the pinned system prompt + view to the
  model. `state.messages` itself stays the complete trajectory.
- **Key functions:** `_generate_next_message`; `_system_messages` (appends the L3/L4 summary
  block to the one system message, leaving the pinned text byte-identical);
  `_generate_with_retries` (empty reply → retry with seed + k, up to `EMPTY_RETRIES` = 2, then
  `EmptyAgentResponse`; LiteLLM errors go through `classify_llm_error`).
- **Trace:** a `model_call` record for every call, in a `finally` block, so failed calls are
  logged too. It includes `view_sha256`.
- **Spec:** §6.3, §6.6, §6.7 (defects 1, 7, 8).

### `errors.py` — how an agent-side failure ends an episode (85 lines)
- **Purpose:** `AgentTermination` subclasses name the ending: `EmptyAgentResponse`
  (`agent_empty`), `ContextOverflow` (τ²'s `CONTEXT_WINDOW_EXCEEDED`), `InfraError`
  (connection, timeout, 5xx; the only retryable one), `ModelError` (malformed output).
  `classify_llm_error(exc)` maps a LiteLLM exception to one of them, or `None` to re-raise.
- **Why:** at the pinned τ² SHA an exception inside the agent escapes the orchestrator and
  the trajectory is lost. `tau2_adapter.close_early` catches it and closes the run properly.
- **Spec:** §6.6 (defect 8).

### `trace.py` — the per-episode trace (153 lines)
- **Purpose:** `TraceWriter` writes the gzipped JSONL trace as `<path>.partial` and renames it
  when the `end` record is written. `is_complete(path)` is the definition of "done" that the
  sweep uses to resume.
- **Canonical view hash:** `model_view`, `canonical_view`, `canonical_json`, `view_sha256`.
  The agent and `measures.reconstruct_view` hash the view with the same functions (D13).
- **Other:** `episode_paths`, `read_trace`, `write_gz_atomic`.
- **Spec:** §6.7; record list in §8 below.

### `sweep.py` — manifest to shards to episodes (484 lines, over the 300 target)
- **Purpose:** run the study. `load_manifest` + `expand` turn a manifest into 3,354 episode
  specs with ids `{domain}_{task}_{policy}_r{r}_s{seed}` (L0 uses r1.0, D21), ordered seed by
  seed and in task blocks (all 13 conditions of one task and seed together). `select` takes
  one shard: a contiguous run of whole task blocks of one seed (D24).
- **Guards (`guard`):** refuses to start without a passing preflight (`require_preflight`),
  the exact budgets file the manifest pins (`check_budgets`, by sha256), and a vLLM server
  that serves the manifest's model at the pinned revision (`check_server`, `check_revision`).
- **Running (`run_shard`, `run_episode`):** a thread pool runs not-yet-complete episodes
  against one server. Retryable endings are moved to `episodes/infra/` (`set_aside`) and
  re-run up to twice; `Stopper` stops after a deadline or 5 failures in a row (D23).
- **CLI:** `python -m harness.sweep list | run | collect | profile`.
- **Spec:** §6.8; D21–D24.

### `runlog.py` — bookkeeping (224 lines)
- **Purpose:** each sweep invocation writes its own `runs/<run_key>/run.json` (`RunRecord`;
  provenance from `provenance()`: git and τ² SHAs, versions, manifest, budgets and preflight
  hashes, SLURM ids, SU) and `attempts.csv` (`AttemptLog`). `collect` merges them (D22).
  `su_used` estimates SU from wall time and the partition's `charge_factor` (D25).
- **Spec:** §6.8, §8, §11.

### Smaller files
| File | Lines | What it does |
|---|---|---|
| `run.py` | 127 | `python -m harness.run --task 0 --policy L2 --r 0.5 --seed 1` runs one episode (`--study`: the core manifest's tokenizer, budgets and step cap; thinking off for Ollama models); `python -m harness.run sweep|preflight|budgets|replay ...` forwards to those modules. |
| `smoke.py` | 234 | the Nov 21 smoke test (spec §10): n retail tasks × {L0, L2} at seed 0, vLLM metrics before/after, projected sweep cost (`summarize`, `metric_deltas`). |
| `reproduce.py` | 84 | `compare_budgets`, `compare_replay`: rebuilt files must equal the committed ones (`make reproduce`, spec §8, D26). |
| `viewer.py` | 38 | trace → one HTML table, one row per record (FP3 viewer; the before/after viewer is in progress). |

---

## 4. Layer 2: the evaluator (`harness/evaluation/`)

### `matching.py` — gold writes vs agent calls (491 lines, over the 300 target)
- **Purpose:** decide, for each expected (gold) write, whether the agent made it correctly,
  with wrong arguments, or not at all.
- **How:** per write tool, `match_writes` pairs gold writes with the agent's *successful* calls
  by exact assignment (`assign`, a DP over subsets: at most 5 writes per tool per task). The
  cost is the number of disagreeing argument leaves; a pair whose primary record
  (`order_id`, `reservation_id`, or `user_id`) differs is forbidden. `norm_scalar` normalizes
  values (`500` = `500.0` = `"500"`); `compare_args` compares nested arguments leaf by leaf.
- **Labels:** correct (cost 0), wrong-argument (matched, cost > 0), missing (unmatched);
  unmatched successful calls are extra writes; failed calls are logged but never matched.
- **Output:** `episode_rows(...)` returns the rows of `gold_writes.csv`, `leaves.csv`,
  `agent_writes.csv` and the write columns of `episodes.csv` (column lists in the module
  docstring). `evaluate_task_episode` applies it to one episode with the effective gold.
- **Spec:** §6.10 Matching, Leaf scoring; FP2 §2.5.

### `provenance.py` — where did each gold value come from? (419 lines, over the 300 target)
- **Purpose:** label each gold argument value (leaf) by where it appears: in the customer's
  instructions (`user`), in a read-tool output (`tool`), both, or neither (`derived`).
  Ported from `analysis/feasibility/scripts/provenance.py`.
- **Key functions:** `in_text`, `leaf_values`, `label_leaf`, `instruction_labels`,
  `domain_report`; `CustomerIndex.build` / `customer_index` (all of the customer's records on
  the initial DB, for same-customer confusion).
- **Not built:** `episode_labels` (the per-episode label H2 uses) raises `NotImplementedError`.
- **Spec:** §6.10 Provenance, Same-customer confusion; §14 regression test.

### `measures.py` — per-episode measures (51 lines)
- **Built:** `reconstruct_view(trace_records, sim, call)` rebuilds exactly what the agent saw at
  any model call: the last compaction snapshot before the call plus every message appended
  since, rendered by the manager's own `render_view` (D14).
- **Not built:** value-in-context, under-pressure, tokens-since-visible, re-lookups, success
  and token columns (spec §6.10).

### `run_eval.py` — the evaluator CLI
`python -m harness.evaluation.run_eval --run results/<run>` walks `results/<run>/episodes/`, calls the functions above and
writes `results/<run>/eval/*.csv` (dictionary: `docs/evaluation-csv.md`). It applies the
pre-registered exclusions in `analysis/study/exclusions.json` (`analysis/study/exclusions.py`,
PREREG §11, U14/U17, A2) to every condition and records them in `eval/exclusions.json`. A2
zero-call blocks are the exception. They are evaluated, and the analysis drops them (primary)
or keeps them (`--keep-a2`, sensitivity).

---

## 5. Layer 3: the analysis (`analysis/study/`)

Layer 3 reads only the eval CSVs. It does not import τ² or read traces.

### `stats.py` — the statistics core (481 lines, over the 300 target)
- **Purpose:** a paired, task-clustered, domain-stratified bootstrap. `weights(...)` draws one
  weight matrix `[2000, n_tasks]` (seed 20261207) that every condition shares, so contrasts
  are paired by task. A condition (`Cond(policy, r)`) reduces to per-task sums, and every
  estimate is a ratio of sums: `point = Σnum / Σden`, `dist = (W @ num) / (W @ den)`.
- **Key functions:** `boot_mean`, `boot_ratio`, `contrast`, the `Boot` class (arithmetic on
  bootstrap distributions, `.ci()`, `.p_two_sided()`), `percentile_ci`, `tost_p`, `select` and
  `gap` (best/worst policy re-chosen inside every replicate), `holm`, `cohen_kappa`,
  `check_paired`, `complete_seeds`.
- **Spec:** §6.11; PREREG §4–§5.

### `hypotheses.py` — verdicts (540 lines, over the 300 target)
- **Purpose:** one pure function per hypothesis (`h1a`, `h1b`, `h2`, `h3a`, `h3b`, `h4`) plus
  `precondition` (assay sensitivity: is L0 − L1 at r = 0.3 big enough to test anything?). They
  take estimates (`Est`: point, CI, p) and return a `Result` with a `Verdict` (supported /
  disconfirmed / partial / inconclusive) and a reason. `evaluate(df, W)` computes every
  contrast with `stats.py` and returns all verdicts; with `untestable=True` (decision-tree
  branch 4) H1a and H4 come back inconclusive with the reason "untestable".
- **Thresholds:** `DEFAULT_RULES` holds the values of the approved `PREREG.md` (U1–U17); a
  change needs a dated PREREG §14 amendment.
- **Spec:** §6.11, §9.

### `figures.py` and `__main__.py` — figures and tables (628 + 73 lines)
- **Purpose:** `prepare` checks and tidies the CSVs; `condition_estimates` gets every plotted
  number from `stats.py`. Figures: `fig_accuracy` (F1, accuracy vs r with the L0 band),
  `fig_provenance` (F3, crossover), `fig_failures` (F5), `fig_tokens_per_success` (F7). Tables:
  `table_contrasts` (T1), `table_verdicts` (T9). Each figure is saved as PNG + PDF + a CSV of
  the plotted numbers; each table as CSV + LaTeX + Markdown.
- **CLI:** `uv run python -m analysis.study --run results/<run>` reads `<run>/eval/` and writes
  `<run>/analysis/{figures,tables}/`. One `hypotheses.evaluate` result is written to
  `<out>/hypotheses.json` (`hypotheses.to_json`) and feeds both T9 and `numbers.tex`; it needs
  every `hypotheses.Columns` column in `episodes.csv` (`--verdicts` overrides T9's input).
- **Spec:** §6.11 (MUST figures).

### `PREREG.md`
The pre-registration: decision rules, the nine family-A contrasts, gates, and the 17 user
decisions (U1–U17). Approved 2026-11-20 and frozen before the pilot; it is never edited, and
any change is a dated amendment appended in its §14 (spec §9).

---

## 6. Running on Delta: `slurm/` and the Makefile

| File | What |
|---|---|
| `slurm/common.sh` | shared paths and environment for every job |
| `slurm/serve_vllm.sh` | `start_vllm`, `wait_vllm`, `stop_vllm`, `model_revision`, `server_info`: every vLLM flag lives here (spec §6.9) |
| `slurm/models/qwen3-8b.env`, `qwen3.5-9b.env` | per-model repo, served name, tool parser, extra flags |
| `slurm/serve_check.sbatch` | one short job: start the server, answer `/v1/models` |
| `slurm/smoke.sbatch` | the smoke test job (`harness.smoke`) |
| `slurm/sweep.sbatch` | 10-task array; each task serves the model on 1 GPU and runs one shard |
| `slurm/fp4jobs.sh` | login-node helper: `status`, `watch`, `submit`, `out`, `info`, `history`, `cancel` |

The harness runs inside the same SLURM job as vLLM and talks to it on `127.0.0.1:8000`.
The step-by-step guide is `docs/setup/delta.md`; job handling is `docs/setup/delta-jobs.md`.

Makefile targets (`make help` lists them):

| Target | Where | What |
|---|---|---|
| `setup` | laptop | pinned τ² clone, `uv sync`, pinned tokenizers |
| `test` / `test-integration` | laptop | unit tests / tokenizer calibration and all-129-task checks |
| `preflight MODEL=...` | laptop | writes `preflight/<model>.json` |
| `budgets`, `replay` | laptop | rebuild into `out/reproduce/` and compare with the frozen files |
| `reproduce [RUN=...]` | laptop | `replay` for both models (budgets → firing replay); with `RUN=`, also `eval` and `analysis` of that run |
| `sweep-local` | laptop + server | first `LIMIT` episodes against `API_BASE` |
| `smoke`, `sweep SEEDS=1` | Delta login node | `sbatch` the smoke job / the sweep array |
| `collect RUN=...` | anywhere | merge a sweep's per-invocation logs |
| `eval RUN=...` | laptop | `run_eval` → `<run>/eval/*.csv` + `eval/exclusions.json` (`TOKENIZER=`, `EXCLUSIONS=`) |
| `a2 RUN=...` | laptop | `analysis.study.first_turn --write` → rule A2 entries and the scanned seeds (`a2_scanned_seeds`) in `analysis/study/exclusions.json`; `analysis` refuses a seed not scanned |
| `analysis RUN=...` | laptop | `analysis.study` → `<run>/analysis/` figures, tables, `hypotheses.json`, `numbers.tex` (`N_BOOT=`) |

---

## 7. The life of one episode

Take `retail_0_L2_r0.5_s1`: retail task 0, observation masking, r = 0.5, seed 1, Qwen3.5-9B.
From `budgets/qwen3.5-9b.json`: P = 12,587, D_ref = 1,863, so B = 12,587 + ⌊0.25 × 1,863⌋ = 13,052
and the target is r·B = 6,526 tokens.

```
manifest row ──► sweep.expand / select ──► sweep.run_config ──► RunConfig
                                                                   │
episode.run_one(cfg) ◄─────────────────────────────────────────────┘
  1 tokens.configure          5 make_manager("L2", B, r)       8 write .sim.json.gz
  2 load task, fresh env      6 TraceWriter.meta               9 write .result.json
  3 build_preload + assert    7 tau2_adapter.run_episode ──┐  10 TraceWriter.end -> rename
  4 budgets.episode_budget                                 │
                                                           ▼
          τ² Orchestrator: user simulator ⇄ CompactingAgent ⇄ tools (DB)
                                     │ every agent turn
                                     ▼
          to_dicts(state.messages) → ContextManager.compact → (view, event)
          event? → trace "compaction" (event + snapshot)
          pinned system prompt (+ summary block) + view → vLLM → reply
          trace "model_call" (tokens, latency, view_sha256)
```

Step by step, with file:line at commit `6879b64`:

1. **Spec to config.** `sweep.expand` (`harness/sweep.py:121`) makes the spec; `cmd_run`
   (`sweep.py:401`) calls `run_shard` (`sweep.py:324`), which calls `run_one` once per
   unfinished episode with a `RunConfig` from `run_config`.
2. **Tokenizer.** `run_one` (`harness/episode.py:233`) calls `tokens.configure` (`:238`).
3. **Preload.** `build_preload` (`:241`) scripts the account lookups; `assert_preload_matches`
   (`:242`) checks each one against the live read tool. The preload is injected as τ²'s
   `initial_state.message_history`.
4. **Budget.** `budgets.episode_budget` (`:252`) reads B, the target and `max_steps` = 44 from
   the budgets file, and checks the tokenizer hash and preload hash against it.
5. **Manager.** `make_manager` (`:259`) makes a **new** L2 manager (state starts empty).
6. **Trace meta.** `log.meta(episode_meta(...))` (`:261`): config, B, target, model ids,
   tokenizer, prompt and preload hashes, git and τ² SHAs.
7. **Run.** `llm_args` (`:262`) builds fresh argument dicts; `t.run_episode` (`:263`,
   `harness/tau2_adapter.py:359`) creates the `CompactingAgent` (`:383`), attaches the manager
   (`:389`), builds the `Orchestrator` (`:397`) and runs it (`:408`). On every agent turn,
   `CompactingAgent._generate_next_message` (`harness/agent.py`):
   - `to_dicts(state.messages)` (`agent.py:53`) returns the full history so far;
   - `self._mgr.compact(history)` (`:54`) fires only if the visible history is over B;
   - if a round fired, `self._trace.compaction(...)` (`:56`) writes the event and snapshot;
   - `from_dicts` (`:58`) maps the view back to τ² messages;
   - `_generate_with_retries(self._system_messages(state) + view)` (`:63`) calls the model;
   - `self._trace.model_call(...)` (`:75`) logs the call, even if it failed.
   If the agent raises an `AgentTermination`, `close_early` (`tau2_adapter.py:415`) closes the
   run with the right termination reason and keeps the trajectory.
8. **Files.** `write_gz_atomic(sim_path, ...)` (`episode.py:269`) writes the τ² trajectory;
   `<id>.result.json` holds a quick summary with labels from `evaluation/matching.py` (`:271`); `log.end(...)` (`:290`)
   writes the `end` record and renames the trace. Only now is the episode "done".
9. **Evaluation (layer 2, offline).** `matching.evaluate_task_episode` labels the gold writes
   from the sim's messages; `measures.reconstruct_view` can rebuild the view at any call from
   the trace + sim; `run_eval.py` (in progress) writes the CSV rows.
10. **Analysis (layer 3, offline).** `python -m analysis.study --run results/<run>` turns
    `eval/episodes.csv` into F1/F3/F5/F7, T1 and T9.

### The sawtooth (what the L1–L4 managers do)

```
visible history tokens (view + summary)
     B = 13,052 ┤        ╱│        ╱│        ╱│       fires when the view is over B
                │      ╱  │      ╱  │      ╱  │
                │    ╱    │    ╱    │    ╱    │
                │  ╱      │  ╱      │  ╱      │
                │╱        │╱        │╱        │╱
  r·B = 6,526   ┤         └ round 1 └ round 2 └ round 3   compacted to <= r·B
                │
                └──────────────────────────────────────► model calls
   (P alone is 12,587, so the first round must compact part of the preload itself)
```

Between rounds the view grows by about (1 − r)·B tokens, so r controls both how much is kept
and how often compaction fires (spec §6.3). L0 is the flat line because it never fires.

### Where the seed enters
- `RunConfig.seed` → `Orchestrator(seed=...)`, which calls `set_seed` on the agent and the user
  simulator, so the seed goes with every agent and simulator request.
- Empty-reply retries use seed + k (`agent.py:105`).
- `LiteLLMSummarizer` uses the episode seed (`config.summarizer_args`).
- Smoke and pilot use seed 0, the sweep seeds 1, 2 and 3 (manifest `seeds`; seed 3 added by PREREG A2).
- The bootstrap uses `stats.DEFAULT_SEED` = 20261207.
- vLLM is not bitwise-deterministic, so results are reproduced by replaying the logged
  traces, not by re-running the model (spec §8).

---

## 8. The trace format

`<id>.trace.jsonl.gz`, one JSON object per line, schema version 1 (`trace.SCHEMA_VERSION`):

| Record | When | Main fields |
|---|---|---|
| `meta` | first | episode id, config, B, target, max_steps, P, D_ref, models, tokenizer sha, prompt and preload hashes, git and τ² SHAs, manager settings |
| `summarizer_call` | L3/L4, each summarizer request | input, output, usage, latency, finish reason, attempt, ok, error, `error_class`, `infra` (D39) |
| `compaction` | each round, before that call's `model_call` | the event (round, rule, tokens before/after, overshoot, dropped/masked/summarized indices, `compacted`: false when nothing was compactable) and the snapshot (`view_idx`, `masked`, `summary`) |
| `model_call` | every agent call | history_len, view_len, view_tokens, prompt/completion tokens, latency, retries, `retry_usage` (usage of each discarded empty reply), finish_reason, `view_sha256`, stub, error |
| `early_end` | the agent or an endpoint ended the episode | label, retryable, error |
| `end` | last | reward, termination, rounds (compacting only), `noop_rounds`, `cut_rounds` (0 in complete traces since D39), stub inserts, `agent_usage` (retries included), summarizer usage (`failures`, `infra_failures`) |

The trace stores message indices, never message text; the text is in `<id>.sim.json.gz`.

---

## 9. How to verify the claims: which test proves what

`uv run pytest -q` runs the unit tests (no GPU, no LLM, no network; 1,186 passed on
2026-11-27). `uv run pytest -q -m
integration` adds the tokenizer calibration and the all-129-task checks.

| Claim | Test |
|---|---|
| Defect 1: compaction is a sawtooth on the visible history | `tests/test_context_manager_state.py::test_sawtooth_visible_history_grows_from_target_to_B`, `test_no_refire_while_visible_history_is_under_B` |
| Defect 2: L2's fallback truncates to r·B | `test_context_manager_state.py::test_l2_fallback_truncates_when_masking_lands_between_target_and_B` |
| Defect 3: endpoints, user model and limits reach τ² | `tests/test_episode_wiring.py::test_run_one_passes_endpoints_and_limits` |
| Defect 4: gold writes that fail are caught | `tests/test_gold_replay.py::test_replay_raises_when_a_gold_write_fails`, `test_gold_trajectory_scores_1_and_preload_alone_scores_0` |
| Defect 5: B, target and step cap come from the budgets file | `tests/test_episode_budgets.py::test_run_one_reads_B_target_and_cap_from_the_file`, `test_file_from_another_tokenizer_is_refused` |
| Defect 6: units are never split | `test_context_manager_state.py::test_newest_multi_call_unit_is_never_compacted`, `test_truncation_never_splits_a_unit` |
| Defect 7: no system message in the view; stub user turn | `tests/test_context_manager_guard.py`, `tests/test_bridge_guard.py::test_agent_sends_only_the_pinned_system_prompt` |
| Defect 8: empty replies and errors end episodes cleanly | `tests/test_agent_robustness.py`, `tests/test_errors.py`, `tests/test_agent_termination.py` |
| Defect 9: one install path, τ² from the pinned clone | `tests/test_install.py::test_tau2_imported_from_pinned_clone` |
| Token counts match the real chat templates | `tests/test_tokens_calibration.py` (integration) |
| A gold replay scores 1.0 with every write correct | `tests/test_scripted_gold_episode.py` |
| View reconstruction equals the logged hash at every call | `tests/test_trace_reconstruction.py::test_reconstructed_view_hash_equals_logged_hash_at_every_call` |
| L3/L4 summaries: cap, length cuts (no re-ask, D49), failure rules | `tests/test_summarizer.py`, `test_summarizer_rounds.py`, `test_context_manager_summary.py`, `test_scripted_summary_episode.py` |
| Matching labels mutated replays correctly | `tests/test_matching_tau2.py` (dropped write, swapped payment, wrong order) |
| Provenance labeler reproduces the FP2 analysis | `tests/test_provenance_tau2.py::test_rows_reproduce_provenance_json` |
| Bootstrap recovers a planted 15-pp effect; Holm matches statsmodels | `tests/test_stats.py::test_bootstrap_recovers_planted_15pp_effect`, `test_holm_matches_statsmodels` |
| Every hypothesis branch | `tests/test_hypotheses.py` |
| Sweep refuses to start without its inputs; resumes | `tests/test_sweep_guards.py`, `tests/test_sweep_execution.py` |
| Committed budgets and replay are reproducible | `tests/test_reproduce.py`, and `make reproduce` |

---

## 10. Frozen artefacts and where they live

| Artefact | Path | Frozen by |
|---|---|---|
| τ²-bench version | `harness/config.py: TAU2_SHA`, `scripts/setup_tau2.sh` | D1 |
| Budgets per task + step cap | `budgets/qwen3-8b.json`, `budgets/qwen3.5-9b.json` | commit `cb6a00e`; sha256 pinned in each manifest |
| Preflight reports (all 129 tasks, `ok`) | `preflight/qwen3-8b.json`, `preflight/qwen3.5-9b.json` | commit `8eacae5`; the sweep refuses to start without them |
| Manifest (`core-qwen3.5-9b`: 5,031 episodes; seed 3 reached fp4 in `0014cfe`, same content as `7a71618` on `sweep-seed3`) | `manifests/core-qwen3.5-9b.json` | model ids and HF revisions, budgets sha256 |
| Firing replay | `results/replay/<model>.json`, `.first_fire.csv`; hand-check `results/replay/qwen3.5-9b.handcheck.md` (done, PREREG A3) | `make reproduce` |
| Summarizer prompts | `harness/prompts/summarize_L3.txt`, `summarize_L4.txt` | hash in every trace's meta |
| vLLM flags | `slurm/serve_vllm.sh`, `slurm/models/*.env` | recorded per job in `logs/.../server.json` |
| Pre-registration | `analysis/study/PREREG.md` (approved 2026-11-20, frozen) | spec §9 |
| Deviations | `docs/DEVIATIONS.md` | dated entries D1–D67 |
| Runs | `results/<run>/` (see `results/README.md`) | immutable once committed |

---

## 11. Module sizes

Line counts (`wc -l`). The spec aims for about 300 lines per module; the ones over are flagged.

| Module | Lines | | Module | Lines | |
|---|---:|---|---|---:|---|
| `harness/agent.py` | 121 | | `harness/smoke.py` | 234 | |
| `harness/budgets.py` | 275 | | `harness/summarizer.py` | 284 | |
| `harness/config.py` | 54 | | `harness/sweep.py` | 484 | **> 300** |
| `harness/context_manager.py` | 405 | **> 300** | `harness/tau2_adapter.py` | 425 | **> 300** |
| `harness/episode.py` | 319 | **> 300** | `harness/tokens.py` | 229 | |
| `harness/errors.py` | 85 | | `harness/trace.py` | 153 | |
| | | | `harness/viewer.py` | 38 | |
| `harness/preflight.py` | 200 | | `harness/evaluation/matching.py` | 491 | **> 300** |
| `harness/replay.py` | 164 | | `harness/evaluation/provenance.py` | 419 | **> 300** |
| `harness/reproduce.py` | 84 | | `harness/evaluation/measures.py` | 51 | |
| `harness/run.py` | 63 | | `analysis/study/stats.py` | 481 | **> 300** |
| `harness/runlog.py` | 224 | | `analysis/study/hypotheses.py` | 540 | **> 300** |
| `analysis/study/__main__.py` | 73 | | `analysis/study/figures.py` | 628 | **> 300** |

The large ones are long mostly because their docstrings define the contracts (columns, rules,
record fields) in place. If time allows, `figures.py` and `sweep.py` (CLI vs runner) are the
easiest to split.

---

## 12. Known gaps between the spec and the code

Things a reviewer may ask about at the walkthrough. None of them changes a committed number.

- **Evaluator and analysis choices** (exact DP matching, extra items, unanswered calls,
  provenance port, under pressure, re-asks, re-lookups, GEE) are DEVIATIONS D27–D34.
- **Summarizer prompt provenance.** Spec §6.4 says the prompt is the OpenHands condenser prompt,
  committed verbatim with its URL, commit and licence. The prompt files say the wording is
  ours, and those fields are still `TODO(user)`.
- **Rendered prompts per run.** Spec §8 wants the rendered agent and simulator prompts saved
  under `results/<run>/prompts/`; today only their hashes are in each trace's `meta`.
- **vLLM environment freeze.** Spec §6.9 names `env/delta-vllm.txt`; the Delta guide writes it
  to `~/ccb-results/env/` on Delta, and it is not committed in the repo yet.
- **Module sizes.** Nine modules are over the ~300-line target (§11).
