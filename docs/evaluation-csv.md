# Evaluation CSV contract (layer 2 → layer 3)

`python -m harness.evaluation.run_eval --run results/<run>` reads every complete episode under
`results/<run>/episodes/` (a `*.trace.jsonl.gz` whose last record is `end`, plus its
`*.sim.json.gz`; `episodes/infra/` is not read) and writes four files to `results/<run>/eval/`.
It needs the τ² clone (tasks, initial DB) but no network and no LLM; every measure is computed
from the logged trace and trajectory, never by re-simulation. Code: `harness/evaluation/`
(`matching.py`, `provenance.py`, `measures.py`, `run_eval.py`; the module docstring of
`run_eval.py` repeats this dictionary and a test keeps both in sync with the code).

**Exclusions** (PREREG §11 rules 1, 3, 4, 8; U14, U17; amendment A2).
`analysis/study/exclusions.json` (schema in `analysis/study/exclusions.py`) lists excluded tasks
(`scope: task`: preflight failures, gold defects confirmed by the two-person review), (task,
seed) blocks (`scope: block`: U14, and A2 zero-call blocks) and single gold-write tools
(`scope: gold_write`, U17). As of 2026-11-27 it holds 12 entries, all A2 blocks (4 in seed 1,
8 in seed 2; commit `0014cfe`). Every entry applies to every condition. `run_eval` skips the
excluded episodes, except A2 blocks: those are evaluated, so the analysis can report both the
primary result (A2 applied) and the sensitivity result (A2 blocks kept). `run_eval` also removes
excluded gold writes from the effective gold, prints both counts and writes
`eval/exclusions.json` (the entries, their source and sha256, `n_excluded_episodes`,
`excluded_episodes`, `n_excluded_gold_writes`). `--exclusions PATH` uses another file.
`python -m analysis.study` re-applies the episode-level entries to the CSVs (it drops A2 blocks
unless `--keep-a2` is given), stops if the gold-write entries differ from
`eval/exclusions.json`, and reports the counts (printed and as `\ExcludedEpisodes` etc. in
`numbers.tex`).

Conventions:
- Rows are sorted by `episode_id`. Empty cell = None. Booleans are `True`/`False`; columns
  marked 0/1 are integers. Columns marked JSON hold JSON text.
- **Identity columns** start every file: `episode_id`, `domain`, `task` (string), `seed` (int),
  `policy` (`L0`–`L4`), `r` (float; **empty for L0**, read as NaN by pandas).
- **L0 join.** Every row of every policy carries the fields of the L0 run of the same
  (domain, task, seed): the columns ending in `_l0`. `provenance_l0` is the **primary H2
  stratifier**; `provenance` (each run's own label) is the sensitivity column. `has_l0` is False
  when that L0 run is absent, and the `_l0` cells are then empty.
- **High-information** leaf = `not low_info` (booleans, enums, integers |x| ≤ 10 that are not
  amounts are low-information; `provenance.is_low_info`).
- **Decision call** of a gold write: the model call that issued its matched write; for a missing
  write, the episode's last model call (PREREG §3).

## episodes.csv — one row per episode

| Column | Meaning |
|---|---|
| identity | see above |
| `termination` | τ² termination reason or the harness label (`user_stop`, `max_steps`, `agent_empty`, …) |
| `has_l0` | the L0 run of the same (domain, task, seed) was found |
| `db_reward` | τ²'s logged reward (EvaluationType.ENV: DB match; 0 for a premature end) |
| `communicate_reward` | τ²'s COMMUNICATE string check on the trajectory (1.0 if the task has none) |
| `success` | 0/1: `db_reward × communicate_reward` (airline), `db_reward` (retail) |
| `n_model_calls` | agent model calls (`model_call` records) |
| `rounds` | compaction rounds that compacted something (`compaction` records whose event has `compacted` true; a record without the field, from an older trace, counts) |
| `noop_rounds` | rounds that fired with nothing compactable (`compacted` false); the view was unchanged |
| `cut_rounds` | rounds cut by an exception, from the `end` record (0 if the trace has no such field). Before D39 a summarizer endpoint error cut the round and ended the episode as retryable; since D39 it no longer does, so a complete trace has 0 |
| `first_round_call` | model call before which the first compacting round fired (empty if none) |
| `stub_calls` | calls whose view needed the user-query stub |
| `agent_length_cuts` | agent replies that stopped at the 2,048-token completion cap (`finish_reason` "length", D48); the analysis tabulates them per condition in `T12_length_cuts` |
| `summary_length_cuts` | L3/L4 summarizer replies that stopped at the summary cap C (`finish_reason` "length"; D49), also in `T12_length_cuts` |
| `agent_prompt_tokens`, `agent_completion_tokens` | Σ vLLM usage over agent calls, discarded empty replies (retries) included: the `end` record's `agent_usage`, else Σ `model_call` usage + `retry_usage` |
| `summarizer_calls`, `summarizer_failures` | summarizer requests and failed ones (L3/L4) |
| `summarizer_infra_failures` | failed summarizer requests the endpoint caused (connection, timeout, 5xx after LiteLLM's retries: `summarizer_call.infra` true; 0 for traces without the field). D39: the round keeps the old summary and drops what it would have folded; the episode is not re-run |
| `summarizer_prompt_tokens`, `summarizer_completion_tokens` | Σ summarizer usage |
| `agent_tokens` | agent (retries included) + summarizer, prompt + completion (PREREG U16; tokens per success = Σ agent_tokens ÷ Σ success) |
| `n_gold_writes` | effective gold writes |
| `n_correct`, `n_wrong_argument`, `n_missing` | gold-write labels |
| `n_extra_writes`, `n_error_writes` | unmatched successful agent writes; error or unanswered writes |
| `n_leaves`, `n_wrong_leaves_primary` | gold leaves; wrong ones with a missing write's leaves wrong |
| `n_matched_leaves`, `n_wrong_leaves_matched` | the same over matched writes only |
| `accuracy` | `n_correct / n_gold_writes` |
| `n_pressure` | gold writes decided under pressure |
| `n_in_context` | gold writes with every high-information value in context at the decision call |
| `n_leaf_confusions`, `n_record_confusions` | same-customer confusions |
| `confused` | 0/1: at least one leaf or record confusion (PREREG §3) |
| `n_rec`, `wrong_rec` | high-information leaves in the record-only stratum of `provenance_l0`, and the wrong ones (primary scoring) |
| `n_dia`, `wrong_dia` | the same for the dialogue stratum |
| `n_rec_own`, `wrong_rec_own`, `n_dia_own`, `wrong_dia_own` | the same by the run's own `provenance` (sensitivity) |
| `n_dependence`, `wrong_dependence` | high-information leaves in the dependence subset (`dependence_l0`), and the wrong ones |
| `n_relookups` | SHOULD: live read calls repeating an earlier successful read with the same tool and arguments (preload included) |
| `n_relookups_after_write` | … with a successful write between the two reads |
| `n_relookups_prev_hidden` | … whose earlier result had been dropped, masked or summarized before the call |
| `n_reasks` | SHOULD: user turns restating a high-information gold value an earlier user turn gave |
| `auth_compliant` | SHOULD: before the first write call, airline: a user turn holds the customer's user id; retail: a successful `find_user_id_by_*` call returned it (empty if the agent never wrote) |
| `extra_write` | 0/1: at least one extra write (the extra-write rate is its mean) |

## gold_writes.csv — one row per effective gold write

| Column | Meaning |
|---|---|
| identity, `gold_index` | position in the effective gold writes |
| `tool`, `primary_key`, `primary_value` | the write and its record (order_id / reservation_id / user_id) |
| `label` | `correct` / `wrong-argument` / `missing` |
| `agent_call_index` | matched call (agent_writes.csv `call_index`), empty if missing |
| `cost` | disagreeing leaves + extra agent leaves (empty if missing) |
| `n_leaves`, `n_wrong_leaves`, `n_extra_leaves` | gold leaves; wrong ones (all if missing); agent leaves with no gold counterpart |
| `noop_gold` | the gold write succeeds without changing the DB (`episode.NOOP_GOLD`) |
| `decision_call` | see conventions |
| `n_high_info_leaves`, `n_in_context` | high-information leaves; those in context at the decision call |
| `value_in_context` | every high-information value in context (empty if none is high-information) |
| `under_pressure` | before the decision call, compaction dropped, masked or summarized a message holding at least one high-information value (PREREG §3) |
| `record_confusion`, `record_confusion_call_index` | a missing write paired with an extra write of the same tool to another of the customer's records (and that call) |
| `dependence_l0` | any high-information leaf in the dependence subset |

## leaves.csv — one row per gold-write leaf (joins gold_writes on episode_id + gold_index)

| Column | Meaning |
|---|---|
| identity, `gold_index`, `tool`, `write_label` | the write and its label |
| `leaf_index`, `leaf`, `arg` | position, path (`flights[1].date`) and provenance key (`flights[].date`) |
| `gold_value`, `agent_value` | JSON; `agent_value` empty if the agent passed nothing |
| `matched` | the write is matched |
| `right_primary` | right under primary scoring (False for a missing write) |
| `right_matched` | right among matched writes (empty if missing) |
| `low_info` | low-information flag |
| `instruction_label`, `instruction_user_fuzzy`, `tool_source` | instruction-level label (`user`/`tool`/`both`/`derived`), paraphrase-only flag, `preload`/`fetched` |
| `provenance` | the run's own per-episode label: `dialogue` (a customer turn before the write, paraphrases included) / `record-only` (only read-tool outputs, preloaded or fetched) / `derived` |
| `provenance_user_fuzzy` | the dialogue match was a paraphrase only |
| `provenance_l0` | the L0 run's per-episode label (**H2 primary stratum**) |
| `value_in_context` | the value occurs in the view at the decision call (summary block and masking placeholders count) |
| `lost_before_decision` | a message holding the value was dropped, masked or summarized before the decision call |
| `tokens_since_visible_l0` | L0 run: history tokens after the value's newest occurrence before the L0 decision call (empty if never visible) |
| `dependence_l0` | `tokens_since_visible_l0 > 4000` (the dependence subset) |
| `leaf_confusion` | the wrong agent value belongs to another of the customer's records (high-information leaves of matched writes) |
| `confusion_records` | JSON list of those records, `"kind:id"` (`order`, `reservation`, `payment_method`, `item`) |

## agent_writes.csv — one row per agent write call

| Column | Meaning |
|---|---|
| identity, `call_index` | order among the agent's write calls |
| `message_index`, `tool_call_id` | position in the trajectory; τ² call id |
| `tool`, `primary_key`, `primary_value` | the write and its record (canonical) |
| `arguments`, `canonical_arguments` | JSON (new IDs canonicalized in the second) |
| `created_id` | ID created by a successful `book_reservation` / `send_certificate` |
| `error` | the tool returned an error (empty: no result) |
| `label` | `matched` / `extra` / `error` / `unanswered` |
| `gold_index` | matched gold write |

## Readings chosen (not fixed by FP2 or the PREREG)

- Agent tokens include empty-reply retries (PREREG U16): the trace logs each discarded reply's
  usage (`model_call.retry_usage`) and the totals (`end.agent_usage`). Traces written before
  those fields have no retry usage, so their retries are missing.
- A failed summary is an outcome, not an exclusion (D39): whatever the cause (empty reply,
  model error, endpoint failure), the round keeps the previous summary, drops the units it would
  have folded (`compaction.event.rule` `summarize_failed`, `summary_ok` false, `summary_infra`
  true for an endpoint failure) and the episode goes on. Endpoint failures are counted
  (`summarizer_infra_failures`), not re-run.
- A value "occurs" in a message when it is a key or leaf of a JSON tool output (numbers as
  numbers), or appears in text with word boundaries (paraphrases such as "May 26" included), or
  is a tool-call argument. Under-pressure counts a compacted message that held the value even
  if the value is still visible elsewhere (PREREG §3 wording).
- Leaf confusion lists every customer record that holds the agent's value but not the gold
  value; this can include the write's own order when its payment history names the method.
- Exclusions are applied as described at the top of this file: `run_eval` drops the task and
  block entries (A2 blocks excepted) and removes excluded gold writes; layer 3 drops the A2
  blocks (primary analysis) or keeps them (`--keep-a2`).
