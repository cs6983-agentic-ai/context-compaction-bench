# P5c: Evaluator measures and `run_eval` (layer 2) — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:test-driven-development. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** finish layer 2. From every complete episode of a run (`*.sim.json.gz` + `*.trace.jsonl.gz`),
`python -m harness.evaluation.run_eval --run results/<run>` writes
`results/<run>/eval/{episodes,gold_writes,leaves,agent_writes}.csv` with the per-episode provenance
label (L0-run primary, own-run sensitivity), same-customer confusion, value-in-context,
under-pressure, tokens-since-visible (L0 run), the dependence subset, success, agent tokens and
compaction rounds.

**Spec:** `docs/superpowers/specs/2026-11-19-fp4-design.md` §5 (CSV contract), §6.7 (trace), §6.10
(measures), §8, §14. Method: `paper/fp2/method.md` §2.5. Metric definitions: `analysis/study/PREREG.draft.md`
§3. Tickets: `fp4-5e8.2` (per-episode provenance, L0-run primary), `fp4-5e8.3` (confusion,
value-in-context, under-pressure, tokens-since-visible), `fp4-5e8.4` (success, tokens, rounds);
SHOULD `fp4-5e8.6` only if time remains (Task 6).

**Consumers (layer 3):** `analysis/study/hypotheses.py` `Columns` reads `accuracy, success, tokens,
n_missing, n_gold, confused, wrong_rec, n_rec, wrong_dia, n_dia, n_pressure`; `analysis/study/stats.py`
reads `domain, task, seed, policy, r` (r = NaN for L0); the p6c figures read `agent_tokens`,
`n_gold_writes, n_correct, n_wrong_argument`, and in leaves.csv `low_info`, `provenance_l0`,
`right_primary`. run_eval writes all of these names.

**Out of scope:** hand-grading one real episode (`fp4-5e8.5`, user task), exclusions (U14/U17 are
applied in layer 3 from `termination` and task lists), COULD items, `docs/DEVIATIONS.md` (entries
proposed in the report).

---

## Design decisions

| # | Decision | Choice |
|---|---|---|
| 1 | Where a value "occurs" in a message | One predicate, `provenance.MessageValues`: tool results parsed as JSON are compared leaf-wise (`leaf_values`/`in_values`, numbers as numbers); any other text (user, agent text, summary block, masking placeholder, non-JSON tool output) by `in_text(..., fuzzy=True)`; an assistant message's tool-call arguments leaf-wise. Same normalization as the instruction labeler |
| 2 | Per-episode label | `dialogue` if the value occurs in a user turn before the cutoff (fuzzy = paraphrase counts, flag `user_fuzzy`); else `record-only` if it occurs in a successful read-tool output before the cutoff (preload included; write-tool outputs and error outputs excluded); else `derived`. Cutoff = message index of the matched write call; a missing write uses the episode end |
| 3 | Decision call | Matched write: the last model call whose `history_len` ≤ the write message's index (= the call that produced it). Missing write: the episode's last model call (PREREG §3) |
| 4 | Value in context | At the decision call, the value occurs in `measures.reconstruct_view` (summary block and masking placeholders included; FP2: "arguments kept in masking placeholders count as present") |
| 5 | Under pressure | Per leaf: a compaction record at a call ≤ the decision call dropped, masked or summarized a history message holding the value (`lost_before_decision`). Per gold write: any high-information leaf lost (PREREG §3) |
| 6 | Tokens since visible | On the L0 run of the same (domain, task, seed): `count_tokens(h[:n]) − count_tokens(h[:occ+1])`, h the L0 history without system messages, n the decision call's `history_len`, occ the last message before n holding the value; empty if never visible. Tokenizer from the L0 trace's meta (`--tokenizer` overrides). Dependence subset: `> 4000` |
| 7 | Leaf confusion | A high-information leaf of a matched write whose agent value differs from gold and occurs in a customer record (CustomerIndex) that does not hold the gold value |
| 8 | Record confusion | A missing gold write with a primary record (order/reservation) paired with an extra, successful agent write of the same tool to another of the customer's records (earliest unused extra) |
| 9 | Success | `db_reward` = τ²'s `reward_info.reward` from the sim (EvaluationType.ENV = DB only for these tasks: no env assertions; 0 for premature ends); `communicate_reward` = τ² `CommunicateEvaluator` on the sim's messages (string match, offline); success = db × communicate (airline), db (retail) |
| 10 | Agent tokens | Σ `model_call` prompt + completion tokens + Σ `summarizer_call` usage. Empty-reply retries are not in the trace (only the returned reply's usage), so they are not counted (proposed deviation from PREREG U16) |
| 11 | L0 join | Key (domain, task, seed). Every row of every policy gets the L0 run's `provenance_l0`, `tokens_since_visible_l0`, `dependence_l0` per (gold_index, leaf_index); `has_l0` flags a missing L0 run (fields empty) |
| 12 | Episode strata counts | `n_rec`/`wrong_rec`, `n_dia`/`wrong_dia`: high-information leaves (`not low_info`) by `provenance_l0`; wrong = `not right_primary` (missing writes' leaves wrong). Own-label versions `*_own`. `derived` leaves are in neither stratum |
| 13 | Identity columns | Every CSV starts with `episode_id, domain, task, seed, policy, r` (r empty for L0); `task` is a string |

---

## Tasks

### Task 1: where values occur; per-episode labels (`fp4-5e8.2`)
**Files:** `harness/evaluation/provenance.py`; test `tests/test_provenance_episode.py` (pure, dict histories).
- [ ] Failing tests: `MessageValues` finds a value in JSON tool output (number as number), in user text (fuzzy date), in tool-call arguments, in a masking placeholder; `episode_labels` gives dialogue / record-only / derived, honours cutoffs (value said after the write → not dialogue), `None` cutoff = end, error and write-tool outputs ignored, `user_fuzzy` set for a paraphrase.
- [ ] Implement; `uv run pytest -q`; commit.

### Task 2: same-customer confusion (`fp4-5e8.3`)
**Files:** `harness/evaluation/provenance.py`; tests in `tests/test_provenance_episode.py` (dict DB).
- [ ] Failing tests: `leaf_confusions` flags a swapped payment method and an item of another order, not a typo, not a low-info leaf, not a missing write's leaves; `record_confusions` pairs a missing cancel with an extra cancel of another of the customer's orders, not a stranger's order, not an error call.
- [ ] Implement; tests green; commit.

### Task 3: view measures (`fp4-5e8.3`)
**Files:** `harness/evaluation/measures.py`; test `tests/test_measures_view.py` (pure: synthetic trace records + dict history).
- [ ] Failing tests: `decision_call`; `values_in_view` (present via placeholder, absent after a drop, present in a summary block); `lost_before_decision` (dropped / masked / summarized before the call; a round after the call does not count); `tokens_since_visible` (0 for the newest message, the token difference otherwise, None when never visible).
- [ ] Implement; green; commit.

### Task 4: success, tokens, rounds (`fp4-5e8.4`)
**Files:** `harness/evaluation/measures.py`; tests `tests/test_measures_view.py` (tokens/rounds from records) and the integration test of Task 5 (success, τ²).
- [ ] Failing tests: `episode_usage` sums agent and summarizer usage, None as 0; `rounds` counts compaction records; `task_success` rules per domain.
- [ ] Implement; green; commit.

### Task 5: `run_eval` + CSV contract
**Files:** create `harness/evaluation/run_eval.py`, `docs/evaluation-csv.md`; test `tests/test_run_eval.py` (τ², no LLM).
- [ ] Fixture: a fake run directory from scripted `run_one` episodes (fake `generate`): airline 7 L0 (gold; user names XEHM4B; final text says 1628), airline 7 L1 (dropped write, small B), airline 7 L2 (gold, small B, no 1628), retail 20 L0 (gold), retail 20 L2 (swapped payment, small B), retail 88 L0 (gold), retail 88 L1 (wrong order).
- [ ] Failing tests: exact key columns of all four CSVs (labels, success parts, rounds, confusion, provenance_l0 vs own, value_in_context, under-pressure, NOOP flag, L0 join, r empty for L0); CLI writes the four files; incomplete episodes (no `end`) skipped; header order equals the documented column lists.
- [ ] Implement; column dictionary in the module docstring and `docs/evaluation-csv.md`; green; commit.

### Task 6 (SHOULD, only if time remains; `fp4-5e8.6`)
Separate commits: re-lookups (`after_write`, `prev_hidden`), re-asks, auth compliance, extra-write rate.
