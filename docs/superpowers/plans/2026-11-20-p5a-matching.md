# P5a: Write matching, labels and leaf scoring — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:test-driven-development. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** an offline module that turns one episode (τ² `SimulationRun` messages + task) into
labelled gold writes, scored leaves and agent writes, following FP2 §2.5 and spec §6.10:
- Hungarian-style (exact) matching per write tool, cost = disagreeing normalized leaves,
  forbidden when the primary record differs;
- labels correct / wrong-argument / missing, plus extra writes; error writes logged, not matched;
- leaf scoring: primary (missing-write leaves count as wrong) and matched-only;
- rows for `gold_writes.csv`, `leaves.csv`, `agent_writes.csv` and write counts for `episodes.csv`.

**Architecture:** one new module, `harness/evaluation/matching.py` (layer 2, spec §5). Its core is
pure Python over plain dicts and duck-typed messages, so unit tests need neither τ² nor a GPU.
Only `evaluate_task_episode()` imports `harness.episode` (lazily) for the effective gold writes.

**Spec:** `docs/superpowers/specs/2026-11-19-fp4-design.md` §5, §6.10 (Matching, Leaf scoring),
§14 (mutated replays). Method: `paper/fp2/method.md` "Gold-write outcome", "Argument error by
provenance". Tickets `fp4-5e8.1`, leaf-scoring half of `fp4-5e8.2`.

**Out of scope:** provenance, same-customer confusion, trace-based measures (`measures.py`, P2),
`run_eval.py`, and switching `run_one`/`viewer` from `harness/evaluator.py` to this module
(follow-up; this plan touches no existing module).

**Environment fact:** scipy is not installed, so `linear_sum_assignment` is unavailable. Sizes are
tiny (≤ 5 gold writes per tool per task; ≤ 5 units per argument list), so an exact DP over subsets
of the gold side replaces it. No new dependency.

---

## Design decisions

| # | Decision | Choice |
|---|---|---|
| 1 | Objective with forbidden pairs | Maximize the number of matched pairs, then minimize total cost (= Hungarian with ∞ replaced by a large constant); ties → the lexicographically smallest assignment, i.e. earlier gold writes take earlier agent calls |
| 2 | Scalar normalization | `bool` kept as is; numbers and numeric strings compared as numbers rounded to 2 dp (`500` = `500.0` = `"500"`); other strings stripped of surrounding whitespace, case kept (τ² stores them verbatim, so a case change changes the DB); `None`/absent = absent |
| 3 | Lists | Every list is a list of *units*, matched inside the write by the same exact solver (cost = disagreeing leaves). Scalar lists → one-leaf units (= multiset comparison). `item_ids`/`new_item_ids` → one two-leaf unit per position. Lists of dicts → one unit per dict |
| 4 | Agent leaves with no gold counterpart (extra list units, extra keys) | Add to the pair cost and to `n_extra_leaves`; they make a write wrong-argument but are not gold leaves, so leaf scoring ignores them |
| 5 | Leaves | Same enumeration as `analysis/feasibility/scripts/provenance.py::flatten_args` (same order and count, 1,173 over all gold writes), each with a positional path `flights[1].date` and the provenance join key `flights[].date` |
| 6 | New IDs | IDs created during the episode (`book_reservation` → `HATHAT/HATHAU/HATHAV`; `send_certificate` → `certificate_3221322…`) become `new:<tool>:<k>` where k is the gold index of the creating write; creating tools are matched first (`send_certificate`, then `book_reservation`). Agent-created IDs take the token of the gold write their creating call matched, else `new:<tool>:agent<call>`. Gold IDs follow τ²'s deterministic generator in gold order. No current gold write references a new ID, so this only affects extra writes today |
| 7 | Error writes | A write call whose `ToolMessage.error` is true (or that has no result) is excluded from matching and listed in `agent_writes.csv` with label `error` (`unanswered`) |

## CSV columns (documented in the module docstring)

- `gold_writes.csv`: `episode_id, gold_index, tool, primary_key, primary_value, label, agent_call_index, cost, n_leaves, n_wrong_leaves, n_extra_leaves`
- `leaves.csv`: `episode_id, gold_index, tool, write_label, leaf_index, leaf, arg, gold_value, agent_value, matched, right_primary, right_matched`
- `agent_writes.csv`: `episode_id, call_index, message_index, tool_call_id, tool, primary_key, primary_value, arguments, canonical_arguments, created_id, error, label, gold_index`
- `episodes.csv` (write fields only): `n_gold_writes, n_correct, n_wrong_argument, n_missing, n_extra_writes, n_error_writes, n_leaves, n_wrong_leaves_primary, n_matched_leaves, n_wrong_leaves_matched`

---

## Tasks

### Task 1: exact assignment solver
**Files:** create `harness/evaluation/__init__.py` (empty, if absent), `harness/evaluation/matching.py`; test `tests/test_matching.py`.
- [ ] Failing tests: square/rectangular optimum; forbidden pairs (`None`) never matched; cardinality before cost; lexicographic tie-break; empty sides; guard on > 16 gold.
- [ ] Run, confirm `ModuleNotFoundError`.
- [ ] Implement `assign(n_gold, n_agent, cost) -> list[int | None]` (memoized DP over agent index × gold bitmask).
- [ ] `uv run pytest -q` green; commit.

### Task 2: normalization and leaf comparison
**Test:** `tests/test_matching.py`.
- [ ] Failing tests: `norm_scalar` cases; scalar list as multiset (order-free, duplicates count); `item_ids`/`new_item_ids` pairing (swapped new ids → 2 wrong `new_item_ids` leaves, item ids right); list-of-dicts inner matching (passenger order free; one wrong `dob`); extra list unit and extra key → `n_extra_leaves`; leaf paths and provenance keys for `book_reservation`.
- [ ] Implement `gold_leaves(args)` and `compare_args(gold_args, agent_args) -> (leaf results, n_extra)`.
- [ ] Green; commit.

### Task 3: write matching and labels
- [ ] Failing tests: primary record differs → missing + extra; same record with a wrong leaf → wrong-argument; duplicate gold writes on one record; extra writes of a tool with no gold; error calls excluded; agent repeats a write → second is extra; new-ID canonicalization (agent books two reservations in the opposite order and updates one).
- [ ] Implement `match_writes(gold, calls) -> MatchResult` (labels, pairs, extras, new-ID map).
- [ ] Green; commit.

### Task 4: from messages to rows
- [ ] Failing tests on hand-built message dicts and τ² message objects: `agent_write_calls(messages, write_tools)` pairs calls with results (error flag, message index, created ID); `episode_rows(...)` returns the three row lists + summary with the documented columns; primary leaf scoring counts missing-write leaves as wrong, matched-only excludes them.
- [ ] Implement `agent_write_calls`, `episode_rows`, `evaluate_task_episode(episode_id, domain, task, messages)` (lazy import of `effective_gold_writes`, `WRITE_TOOLS`).
- [ ] Green; commit.

### Task 5: τ² checks and scripted mutated replays
**Test:** `tests/test_matching_tau2.py` (`importorskip("tau2")`).
- [ ] Every study task: gold matched against itself → all correct, 0 extra (both domains).
- [ ] Leaf enumeration over all gold writes equals `provenance.json` rows (count, task, tool, arg, value, order).
- [ ] Scripted episodes (reuse `_scripted` from `tests/test_scripted_gold_episode.py`): gold replay → all correct; dropped write → `missing, correct, correct` with every leaf of the missing write wrong under primary scoring; swapped payment → `wrong-argument`, exactly the `payment_method_id` leaf wrong; **wrong order** (the write goes to another of the customer's orders and succeeds) → `missing` + one extra write (FP3's greedy matcher called this wrong-argument).
- [ ] Green; commit.

### Follow-ups (not in this plan)
- `run_one` / `viewer` switch from `harness/evaluator.py::label_writes` to `matching`.
- `run_eval.py` joins these rows with `measures.py` and writes the CSVs.
- Same-customer confusion reuses `MatchResult` (missing gold + extra write on another record).
