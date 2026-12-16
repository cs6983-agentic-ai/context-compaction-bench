# Deviations

Every departure from the FP2 method (`paper/fp2/method.md`) or the FP4 spec
(`docs/superpowers/specs/2026-11-19-fp4-design.md`), dated, with its reason and its effect
on results. Planned FP2 deviations (spec §16) are added here when they take effect.

Spec §n = `docs/superpowers/specs/2026-11-19-fp4-design.md` and FP2 §n = `paper/fp2` (`method.md`);
both removed in the 2026-12-01 cleanup — read them at [`b3243116`](https://github.com/cs6983-agentic-ai/context-compaction-bench/tree/b3243116); FP2 is also
`docs/submissions/FP2_Group3_Related_Work_Method.pdf`. The same applies to
`results/2026-11-22-serve-check`, `-11-23-smoke`, `-11-24-pilot` and `analysis/feasibility`.

## D1 (2026-11-20): τ² installed from a pinned clone, not a git URL

- **Spec §8 planned:** depend on `tau2 @ git+https://github.com/sierra-research/tau2-bench@<sha>`.
- **Done instead:** `scripts/setup_tau2.sh` clones τ²-bench at
  `96a3ef92329baf908ffe9dfe188cea34e8701d2a` into `tau2bench/`. `pyproject.toml` installs it
  editable from that path (`[tool.uv.sources]`), and `uv sync` is the single install.
- **Why:** τ² finds its domain data relative to its source tree (`tau2/utils/utils.py`:
  `DATA_DIR = SOURCE_DIR / "data"`), so a wheel built from the git URL would have no tasks.
  The evaluator also reads the initial databases from the clone. The spec names this
  fallback.
- **Effect on results:** none.

## D2 (2026-11-20): Retail 110's address write is a no-op; preflight accepts it

- **Spec §6.5:** every effective gold write, replayed after the preload, returns error=False and changes the DB hash.
- **Done instead:** retail 110's `modify_user_address` sets the address the user already has, so it succeeds without changing the DB. It is listed in `NOOP_GOLD`, and preflight asserts exactly that behaviour (success, no change). The write stays an effective gold write, so the counts stay 49 + 174.
- **Effect:** an agent that notices the address is already current and skips the call still scores task success, but that gold write is labelled *missing*. That is one write out of 174.

## D3 (2026-11-20): Retail preload deduplicates products within each order

- **FP2 §2.2 / spec §6.5:** each order is followed by the product details of that order's products.
- **Done:** as specified. A product that appears in two orders is fetched after each of them. The FP3 harness and FP2's feasibility numbers deduplicated across orders, so FP2's preload table understates retail P.
- **Effect:** retail P (cl100k) median 8.6k → 9.4k and max 15.4k → 16.9k. Retail B rises with it, and so does the realism of the "other orders" distractors. The worst case P + pinned + 2·D_ref is 27.6k cl100k (≈33.6k Qwen estimate), under the 40,960 window. Preflight enforces this.

## D4 (2026-11-20): Defect 4 is fixed beside τ², not inside it; the clean-tree check ignores untracked files

- **Spec §4/§6.5:** gold replay must fail loudly; the τ² clone must be at the pinned SHA with a clean tree.
- **Done:** τ²'s evaluator still scores the episodes. It still swallows gold-action errors, and the pinned clone is not edited. `tau2_adapter.replay_gold` and preflight prove, once per DB and before any sweep, that every effective gold write succeeds and changes the DB, and that the excluded writes fail. The DB and gold are fixed, so this covers every episode. The clean-tree check uses `git status --untracked-files=no`, like `scripts/setup_tau2.sh`. The clone has an untracked `out/` directory.
- **Effect:** none on results.

## D5 (2026-11-20): Step cap is p99 + 1, not p99

- **Spec §6.6 planned:** `max_steps` = p99 of reference step counts, rounded up (43).
- **Done instead:** `max_steps` = ceil(p99) + 1 = 44 (p99 = 42.7 over the 516 reference
  trials of the 129 study tasks; max 51).
- **Why:** τ² sets the termination reason to `max_steps` as soon as `step_count >= max_steps`,
  even when that step was the user's stop message (`orchestrator.py:744`), and scores every
  non-stop termination 0. With a cap of 43, a 43-step conversation that ended normally
  would be scored as a failure.
- **Effect on results:** one more step is allowed; 3 of the 516 reference trials
  (0.6%) would hit the cap, against 6 (1.2%) at 43. Hitting the cap is a recorded outcome (spec §6.6).

## D6 (2026-11-20): Budgets recomputed with the agent tokenizer in chat format

- **FP2 §2.2/§2.4 planned:** budgets recomputed with the agent's own tokenizer before the sweep
  (the FP2 table used cl100k × 1.12–1.25 estimates).
- **Done:** every history count renders each message as the model's chat template does
  (ChatML; Qwen3 JSON / Qwen3.5 XML tool calls; tool `name` not counted) and tokenizes it
  with the pinned `tokenizer.json`. Calibrated against the real templates: exact on whole
  reference histories, at most 0.06% low on mid-tool-loop views (Qwen3.5's empty `<think>`
  block after the last user turn is not counted).
- **Effect on results:** with the per-order retail preload, median B is 12,523 (retail;
  min 1,648, max 22,920) and 2,566 (airline; min 1,433, max 4,719) Qwen3.5-9B tokens, against
  FP2's 11.4k and 2.4k estimates (Qwen3-8B: 12,423 and 2,487). The worst case P + 2·D_ref is
  29,329 Qwen3.5 tokens, so with the ~4.8k pinned prompt it stays under the 40,960 window.
  Frozen in `budgets/qwen3.5-9b.json` and `budgets/qwen3-8b.json` before the pilot.

## D7 (2026-11-20): Re-fetch removal matches the exact preloaded call

- **FP2 §2.4 / feasibility analysis:** a reference tool call counted as a re-fetch when its
  first argument, without `#`, named any preloaded record.
- **Done instead:** a re-fetch is a call whose tool name and full arguments equal a preloaded
  call. A call with a malformed id (e.g. no `#`) returned an error, not the record, so it is
  now kept as dialogue.
- **Effect on results:** D_ref changes by a few tokens on a handful of tasks.

## D8 (2026-11-20): Request-before-first-fire defined by a request lexicon

- **Spec §9/§11 (new gate, §16 item 5):** share of episodes whose customer request is stated
  before the first firing.
- **Done:** a first firing is "after the request" when a customer turn before it matches the
  write-request lexicon of the domain (`harness/replay.py: REQUEST_TERMS`, primary) or of the
  task's gold writes (stricter, reported). Offline replay (both tokenizers, firing 100%):
  request-any 98.6% / gold 91.1% with re-fetches removed, 92.6% / 81.0% raw. The hand-check
  of 30 sampled first firings (`results/replay/qwen3.5-9b.handcheck.md`) is pending (user).
- **Effect on results:** none on outcomes; it defines a gate.

## D9 (2026-11-20): Compaction is a sawtooth on the visible history (spec §16.1 takes effect)

- **FP3 did:** compared the full history to B on every call, so after the first firing
  compaction fired every call (a sliding window at r·B).
- **Now:** one stateful manager per episode fires only when the visible history exceeds B
  and compacts it to <= r·B, as FP2 §2.3 states. Rounds are counted per episode.
- **Effect on results:** FP3 dry-run numbers are not comparable; rounds now mean firings.

## D10 (2026-11-20): Neutral stub user message when no user turn is visible

- **FP2 says:** nothing; the Qwen3.5 chat template raises on a view with no user query.
- **Done:** if a compacted view holds no user turn, `[Earlier messages in this
  conversation are not shown.]` is inserted as the first view message. It is identical under every
  policy, never stored in the trajectory, and counted toward the view's tokens. Calls
  that needed it are counted (`stub_inserts`, trace `stub`). L0 never needs it.
- **Effect on results:** a few tokens; possible small cue that history was cut. Reported
  as a per-policy count.

## D11 (2026-11-20): Protected set = newest unit plus newest tool unit

- **FP2 §2.3:** "the newest tool call and its result are never compacted"; spec §6.3:
  "the newest unit is never compacted". They differ when the agent is called after a
  customer turn (the newest unit is then the customer's message).
- **Done:** both are protected; units between them may be compacted. If the protected
  units alone exceed r·B, the target is overshot and `overshoot` is logged.
- **Effect on results:** the record the agent just looked up survives the customer's reply.

## D12 (2026-11-20): L2 placeholder shows the arguments as JSON

- **FP2 example:** `[output hidden: get_order_details(order_id="#W2378156")]`.
- **Done:** `[output hidden: get_order_details({"order_id": "#W2378156"})]` (the FP3
  format: the arguments string τ² sends to the model). The IDs stay visible either way.
- **Effect on results:** none intended.

## D13 (2026-11-20): The view hash covers the history view and the summary block, not the raw request

- **Spec §6.7:** `model_call` logs "the view's sha256"; reconstruction is checked against it.
- **Done:** the hash covers the canonical view: the bridge dicts after the pinned prompt
  (`_`-prefixed keys dropped), with the L3/L4 summary block as a leading system entry. The
  pinned system prompt and the tool schemas are hashed once per episode in `meta.prompt_sha256`.
  τ²'s conversion of these messages to the LiteLLM request is deterministic code at the
  pinned SHA and is not part of the hash.
- **Effect on results:** none. Reconstruction is exact on everything the harness controls
  (tests/test_trace_reconstruction.py).

## D14 (2026-11-20): reconstruct_view takes the SimulationRun

- **Spec §6.7:** `measures.reconstruct_view(trace, call)`.
- **Done:** `reconstruct_view(trace_records, sim, call)`. The trace stores no message text,
  only indices, placeholders and summaries; the text comes from the canonical `<id>.sim.json.gz`.
  Snapshots are complete (all visible indices and masks), not deltas, so the view at a call needs
  only the last snapshot before it.
- **Effect on results:** none.

## D15 (2026-11-20): Episode files: sizes and the extra result file

- **Spec §6.7/§6.8:** about 20–40 MB gzipped per full run; `.sim.json.gz` and `.trace.jsonl.gz` per episode.
- **Done:** measured on scripted episodes, about 15–25 KB per real episode, so about 50–80 MB
  per run (τ²'s per-message `raw_data` dominates the sim dump). `<id>.result.json` (the
  run_one summary) is kept next to the two files. Completion is still defined only by the
  trace's `end` record, which is written last.
- **Effect on results:** none; no LFS needed.

## D16 (2026-11-20): The L3/L4 summary sits in the system message (spec §16.2 takes effect)

- **FP2 §2.3:** the oldest messages are folded "into a running summary"; FP2 does not say where it goes, and the FP3 design put it in the history.
- **Done:** the summary is appended to the single leading system message, after the pinned prompt (byte-identical), as `[System-generated context summary — not said by the customer]` … `[end summary]`. It is never a user message, never in the stored trajectory, and the user simulator never sees it.
- **Why:** a summary in a user message would put record values in the customer's voice, where it could stand in for confirmation or authentication; the Qwen3.5 template also rejects a non-leading system message (defect 7).
- **Effect on results:** the summary counts toward B and r·B like history. Changing the system message after the pinned prompt breaks vLLM prefix-cache reuse after that point, which only affects speed.

## D17 (2026-11-20): The summary cap is reserved before the call; summaries are hard-cut with our tokenizer

- **Spec §6.4:** C = min(512, ⌊0.25·r·B⌋); the fold set is chosen against C before the call, so C + rest ≤ r·B.
- **Done:** as specified, with the reserve = C + the block's wrapper (header, footer, separators; ~16 Qwen3.5 tokens) + 2 tokens for merges at the seams. Every accepted summary is cut to C tokens by the configured tokenizer, since vLLM's completion count and ours can differ.
- **Effect on results:** compaction lands slightly below r·B (by the wrapper and whatever the summary leaves unused). Summary length is logged per round (`summary_tokens`) and reported as a covariate (FP2 §2.7).

## D18 (2026-11-20): Summary length rule: max_tokens stays C; the re-ask halves the prompt's limit

- **Spec §6.4:** `finish_reason == length` → re-ask once at half length, then hard-cut to C.
- **Done:** both requests have `max_tokens = C`; the second prompt asks for at most C // 2 tokens. If it is cut off again, its text is used, cut to C. Both requests are logged (`attempt` 1 and 2).
- **Effect on results:** a long-winded summary costs one extra summarizer call; counted in the agent's tokens (spec §6.10).

## D19 (2026-11-20): Infrastructure errors in the summarizer end the episode as retryable

- **Spec §6.4:** empty reply or exception → keep the old summary, truncate this round (`summarize_failed+truncate`).
- **Done:** empty replies and model/request exceptions do exactly that. Connection errors, timeouts and 5xx after LiteLLM's retries raise `InfraError` instead, and the episode ends as `infrastructure_error`, retryable (spec §6.6), like a failed agent call.
- **Why:** an endpoint outage is not a property of the policy; treating it as a failed summary would silently turn L3/L4 rounds into truncation.
- **Effect on results:** `summarize_failed+truncate` counts only model-side failures. Re-runs are visible in `attempts.csv`.
- **Superseded by D39 (2026-11-20):** summarizer infrastructure errors no longer end the episode.

## D20 (2026-11-20): L4 folds whole tool units; summaries never cover truncated units

- **FP2 §2.3:** L4 keeps user and assistant turns verbatim and folds the oldest tool results into a running summary; if that cannot reach r·B, the oldest turns are truncated.
- **Done:** a tool unit (the assistant call plus all its results) is folded as one, so text the agent wrote in the same message as a tool call is folded too. Assistant and customer messages without tool calls stay verbatim. Units removed by a truncation fallback (L4, a failed call, or protected-unit overshoot) are gone and are not summarized later.
- **Effect on results:** small; Qwen agents rarely write text beside a tool call. `dropped` and `summarized` indices are logged per round, so the share of truncated content under L3/L4 is measurable.
- **Correction (2026-11-27, fp4-35k.23):** the effect above is wrong. Qwen3.5-9B writes text beside most tool calls, and L4 folds a lot of it.
  Measured on 2026-11-27 over all committed L4 episodes of both core seeds (387 per seed), with `uv run python -m analysis.checks.count_fold --run results/2026-11-25-core-qwen3.5-9b-seed1-dtai --run results/2026-11-25-core-qwen3.5-9b-seed2`.
  Method: rebuild each history from `<id>.sim.json.gz`; count assistant messages with tool calls, excluding the preload (`pre_<n>` ids); a message "carries text" if its content is non-empty; it is "folded" if its index is in some compaction event's `summarized` list; tokens are `harness.tokens.count_text` on the content.

  | | seed 1 | seed 2 | pooled |
  |---|---|---|---|
  | live agent tool-call messages | 1,587 | 1,578 | 3,165 |
  | of these, carry text | 1,383 (87%) | 1,376 (87%) | 2,759 (87%) |
  | texts folded into the summary | 558 | 582 | 1,140 (41% of texts) |
  | folded text, median / max tokens | 62 / 1,802 | 61 / 1,304 | 61.5 / 1,802 |
  | L4 rounds that folded at least one | 269 of 700 | 314 of 737 | 583 of 1,437 |

  Most folded texts are airline (974 of 1,140); 973 contain a digit.
  The text is not filler. It holds the agent's reading of the records and its arithmetic: fares per cabin, gift-card balances, refund and price-difference workings (for example airline_11).
  No such text was truncated; every one that left the view went into the summary.
  So L4 is not "tool output into the summary, agent prose verbatim". Its summary also absorbs agent prose and computed values from tool-call messages, and only agent messages without tool calls stay verbatim.
  When comparing L4 with L2 (whose placeholder keeps that text visible) or with L3, treat this as part of what L4 does.
  Review R1-2 reported the seed-2 counts (1,376 of 1,578; 582 folded; 314 of 737 rounds); these match.
  Its token figures (median 71, max 1,621) do not. With the pinned Qwen tokenizer the seed-2 values are 61 and 1,304; R1-2 did not record its token method, so the difference is a counting method, not a data difference.
  *Correction (2026-11-28):* the token figures above were counted with cl100k because count_fold did not configure the pinned tokenizer; with hf:Qwen/Qwen3.5-9B@c2022362 they are seed 1 median 68 / max 1,975, seed 2 median 71 / max 1,621 (seeds 1-2: median 70, max 1,975; seeds 1-3, as in the paper: median 72, max 1,981). Message counts are unchanged.
  The seed-2 values now equal R1-2's (median 71, max 1,621), so that mismatch was this bug, not a difference in R1-2's method.

## D21 (2026-11-20): L0 is run and named with r = 1.0

- **Spec §6.8:** episode id `{domain}_{task}_{policy}_r{r}_s{seed}`; L0 has no r.
- **Done:** L0 episodes run with `r = 1.0` ("keep everything"): ids read
  `retail_5_L0_r1.0_s1`, `RunConfig.r` is 1.0 and the trace meta's target equals B. L0 never
  fires, so r is never used.
- **Why:** one id format for every condition, and `budgets.episode_budget` needs a number.
  1.0 cannot be mistaken for a compaction target, because L1–L4 require 0 < r < 1.
- **Effect on results:** none. Analysis treats L0 as its own condition, never as "r = 1.0".

## D22 (2026-11-20): run.json and attempts.csv are per sweep invocation, merged by `collect`

- **Spec §6.8:** `run.json` written at start and updated at end; `attempts.csv` logs every attempt.
- **Done:** every invocation (one array task, or one local run) writes
  `runs/<run key>/run.json` and `runs/<run key>/attempts.csv`. `make collect RUN=...`
  (`python -m harness.sweep collect`) merges them into the run's top-level `run.json`
  (all records, SU per label) and `attempts.csv`.
- **Why:** ten array tasks write at the same time to a shared filesystem, and a requeued
  (preempted) job must not overwrite the record of its first start.
- **Effect on results:** none.

## D23 (2026-11-20): Retry policy; failed attempts move to `episodes/infra/`

- **Spec §6.6, §6.8:** infrastructure errors mark an episode retryable; an episode counts as
  done when its trace has an `end` record.
- **Done:**
  - a retryable ending is re-run up to 2 more times in the same invocation (wait 30 s × n);
  - before each re-run, that attempt's files (sim, trace, result) move to `episodes/infra/<id>.a<n>.*`, so a
    complete trace in `episodes/` never belongs to an infrastructure failure, and a later
    resume re-runs the episode;
  - a harness exception is logged and not retried in the same invocation (a resume re-runs it);
  - 5 failures in a row stop the shard: the server is probably down.
- **Why:** `run_one` closes an infra-failed episode's trace normally, with an `end` record,
  so the end record alone would mark it done.
- **Effect on results:** none; every failed attempt is visible in `attempts.csv`.

## D24 (2026-11-20): One seed per submission; shards are contiguous blocks of one seed

- **Spec §6.8:** specs ordered in task blocks, seed 1 completed before seed 2.
- **Done:** the manifest's order is kept, but `slurm/sweep.sbatch` takes one seed
  (`SEEDS=1`, later `SEEDS=2`), and shard i of 10 is the i-th contiguous tenth of that
  seed's 129 task blocks.
- **Why:** array tasks run in parallel. Sharding the two-seed list would put seed 2 in the
  last shards, running alongside seed 1. Gate G3 (spec §11) sits between the seeds anyway.
- **Effect on results:** none.

## D25 (2026-11-20): SU used is estimated from wall time

- **Spec §11:** SU used is logged per tier in `run.json`.
- **Done:** `su_used` = GPUs × hours since the job started (vLLM startup included) ×
  the partition factor in `docs/setup/delta-jobs.md` (A100 1.0, A40 0.5, any `-preempt` 0.5,
  `-interactive` 2.0). The tier is `--label` (`seed1`, `seed2`); `collect` sums per label.
- **Why:** the account is shared, so its balance cannot attribute cost to our runs.
- **Effect on results:** none. Gates still check `accounts` before every submission.

## D26 (2026-11-20): `make reproduce` covers budgets and the firing replay until P5/P6

- **Spec §8:** `make reproduce RUN=` re-runs eval and analysis from committed traces;
  `make budgets` builds the budgets.
- **Done (P2):** `make reproduce` rebuilds both budgets files from τ²'s reference
  trajectories into `out/reproduce/`, reruns the offline firing replay on them, and checks
  that both equal the committed `budgets/` and `results/replay/` files (they do: firing
  100.0%, request before first fire 98.6%). `make eval` and `make analysis` stop with
  "not built yet". `make budgets` compares instead of overwriting the frozen file; a new
  frozen file (gate G2) is still written deliberately with
  `python -m harness.budgets --tokenizer <model> --out budgets/<new>.json`, plus a new pin
  in the manifest.
- **Effect on results:** none. P7 adds `RUN=` (eval + analysis from committed traces).
- **Update (2026-11-20, fp4-7u7.9):** `make eval RUN=` and `make analysis RUN=` now run
  `run_eval` and `analysis.study`; `make reproduce RUN=results/<run>` adds both after the
  budgets and replay checks.

## D27 (2026-11-20): Matching uses an exact DP assignment solver, not the Hungarian algorithm

- **Spec §6.10:** Hungarian matching per write tool; cost = disagreeing normalized leaves, ∞
  when the primary record differs.
- **Done:** `matching.assign` solves the same assignment exactly with a dynamic program over
  (agent call, set of matched gold writes). Objective, in order: most matched pairs, then
  least total cost (this is Hungarian with ∞ replaced by a constant larger than any total
  cost), then the lexicographically smallest assignment, so earlier gold writes take earlier
  calls. It refuses more than 16 gold writes of one tool (the study has at most 5).
- **Why:** scipy (`linear_sum_assignment`) is not a dependency, the problems are tiny, and the
  explicit tie-break makes labels deterministic where Hungarian implementations break ties
  arbitrarily.
- **Effect on results:** none on the optimum: the same pairs count and total cost as
  Hungarian. Among equal-cost assignments the tie-break fixes which call is matched.

## D28 (2026-11-20): Extra list items and keys make a write wrong-argument but are not scored as leaves

- **Spec §6.10:** cost = number of disagreeing normalized argument leaves; leaf scoring over the
  gold leaves.
- **Done:** an agent list item or dict key with no gold counterpart (e.g. a third item id when
  gold returns two) adds its number of leaves to the match cost, so the write is
  wrong-argument, and is counted in `gold_writes.n_extra_leaves`. It is not a row of `leaves.csv`: leaves are exactly the gold
  leaves (1,173, the provenance labeler's count), each right or wrong.
- **Why:** a leaf needs a gold value and a provenance label; an extra item has neither. Without
  the cost term an agent that adds items to a correct call would be labelled correct.
- **Effect on results:** write labels can only get stricter. Leaf error rates (H2) do not count
  extra items.

## D29 (2026-11-20): Unanswered write calls are treated like error calls

- **Spec §6.10:** write calls that returned errors are excluded from matching but logged.
- **Done:** a write call with no tool result in the trajectory (the episode ended first) gets
  label `unanswered` in `agent_writes.csv`, is never matched, and counts with error calls in
  `n_error_writes`.
- **Why:** a call with no result in the trajectory was not executed, so, like an error call,
  it changed nothing in the DB and cannot be the write that satisfied a gold write.
- **Effect on results:** none expected; it only covers an episode that ended between a call
  and its result.

## D30 (2026-11-20): Provenance port: the method's names, the reference normalization, no Q4 token block

- **Spec §6.10:** instruction-level labels come from the ported labeler
  (`analysis/feasibility/scripts/provenance.py`); a regression test reproduces
  `analysis/feasibility/out/provenance.json`.
- **Done:** `harness/evaluation/provenance.py` reproduces every domain block of that file.
  Three differences: (1) the tool-sourced split the reference lacks is named as in the method
  (FP2 §2.5 `tool_src`): column `tool_source` = `preload` | `fetched`; (2) text matching keeps
  the reference's normalization (lower-case, collapsed whitespace, `#` stripped, numbers to
  ≤ 2 dp, word boundaries), which is containment in free text and differs from
  `matching.norm_scalar` (leaf equality); (3) the reference's Q4 block
  (`tool_output_tokens_cl100k`, token sizes of tool outputs) is not ported: it is not
  provenance.
- **Why:** labels must equal the reference the method's numbers came from.
- **Effect on results:** none; the regression test pins the labels.

## D31 (2026-11-20): Under pressure counts a compacted copy even when the value is visible elsewhere

- **PREREG §3:** a gold-write decision is under pressure if, before its decision call,
  compaction had dropped, masked or summarized a message holding at least one of the write's
  high-information gold values.
- **Done:** taken literally (`measures.lost_before`): any compacted message holding the value
  makes the decision under pressure, even if another copy (a later message, a re-fetch, the
  summary) is still in the view. Whether the value is in the view is the separate
  `value_in_context` column.
- **Why:** the definition says "a message holding", and the two columns together separate
  "compaction touched the value" from "the value was gone".
- **Effect on results:** the under-pressure share (precondition Π2) is higher than a "value
  gone from the view" reading would give.

## D32 (2026-11-20): Re-asks count only high-information gold values

- **FP2 §2.5:** re-asks are user turns that restate a value the user already gave.
- **Done:** `measures.reasks` counts user turns that restate a high-information value of the
  episode's effective gold writes that an earlier user turn already gave.
- **Why:** "a value the user gave" has no finite list without it; gold values are the ones the
  writes need, and low-information values (cabin, small integers) recur by chance.
- **Effect on results:** a lower bound on re-asks; a SHOULD measure with no verdict.

## D33 (2026-11-20): Re-lookups are exact repeats: same tool and same arguments

- **FP2 §2.5:** re-lookups are read calls that fetch a record already seen in the episode,
  preload included.
- **Done:** `measures.relookups` counts live read calls whose tool and arguments equal an
  earlier successful read (preload calls included as earlier reads). A different tool returning
  the same record (e.g. a reservation seen in a user profile, then fetched) is not counted.
  `after_write` and `prev_hidden` flags as in spec §6.10.
- **Why:** an exact repeat is unambiguous from the trace; "the same record" through another
  tool needs a record identity per tool output that the trace does not carry.
- **Effect on results:** a lower bound on re-lookups; a SHOULD measure with no verdict.

## D34 (2026-11-20): Robustness models are GEE on per-episode outcomes; they never change a verdict

- **FP2 §2.6:** mixed-effects regressions with random task intercepts: gold write correct
  ~ policy × r + write tool; argument-level error ~ policy × provenance × r + write tool +
  tokens since visible; action-level models for missing and wrong-argument given matched;
  count models for re-lookups and re-asks. **PREREG §8.6:** "GEE / mixed models … They never
  change a verdict."
- **Done (`analysis/study/gee.py`, plan P6e):** binomial-logit GEE with the robust sandwich
  covariance, clusters = task (domain, task), exchangeable working correlation; fixed effects
  = condition (L0 reference, policy × r saturated) + domain. Outcomes: accuracy (correct of
  effective gold writes, expanded to Bernoulli rows), missing (same), task success, any
  confusion. Tables T10_gee, T10_gee_models and T11_gee_contrasts (A1–A6, A8, B1–B5 analogues,
  unadjusted p; A8's best single policy chosen in-sample). No write-tool term, no leaf-level
  provenance model, no count models. Degenerate cells are reported as "not fitted". GEE output
  is never read by `hypotheses.py`: verdicts come from the bootstrap only.
- **Why:** GEE gives population-average effects with cluster-robust SEs on the same episode
  table as the primary analysis; per-write and per-leaf models need `gold_writes.csv` and
  `leaves.csv` designs (`covariates=` takes a write-tool column later).
- **Effect on results:** none on verdicts. The robustness check covers fewer outcomes than
  FP2 §2.6 lists.
- **Update (2026-11-28, D64):** the write-tool model and the leaf-level provenance model are
  now fitted (T10c_gee, T10c_gee_models, T11c_gee_contrasts); T10/T11 are unchanged.

## D35 (2026-11-20): A 1200 s wall-clock timeout is a final outcome, not retried

- **Spec §6.6:** orchestrator timeout 1200 s; infrastructure errors mark an episode
  retryable, model errors are final. The spec does not say which a timeout is.
- **Done:** a timeout is a final outcome: τ² ends the episode with termination `timeout` and
  reward 0, and the sweep never re-runs it (`harness/sweep.py`). `attempts.csv` records it
  with status `timeout`, counted apart in the shard summary and `run.json`, and it does not
  count towards the consecutive-failure stop. Its rate is measured in the pilot. τ² checks
  the clock only between steps (`Orchestrator._check_timeout`), so an episode can overrun
  1200 s by up to one step.
- **Why:** a slow episode (long views, many turns) is a property of the condition, not an
  infrastructure failure; re-running it would spend scarce GPU hours on the same outcome.
  A server that hangs fails the per-request timeout first, and that is retried as infra.
- **Effect on results:** a timed-out episode scores 0 in its condition. If the pilot shows a
  non-trivial rate, it is reported per condition.

## D36 (2026-11-20): User simulator: max_tokens 1024, per-request timeout min(timeout, 120 s)

- **Spec §6.1, §6.6:** the user simulator gets `temperature=0.7`, `user_api_base`, …; the
  spec gives it no `max_tokens` and no timeout of its own, so it inherited the run's 300 s
  per-request timeout and no completion cap.
- **Done:** `harness/config.py` sends the simulator `max_tokens = 1024` and a per-request
  timeout of `min(timeout, 120 s)` (`USER_MAX_TOKENS`, `USER_TIMEOUT_S`).
- **Why:** a customer turn is a few sentences, so 1024 tokens never cuts a real turn but
  stops a runaway generation from holding the server; 120 s bounds a stuck turn at
  120 s × (num_retries + 1) instead of 300 s × (num_retries + 1).
- **Effect on results:** none expected: no real customer turn comes near 1024 tokens.
- **Correction (2026-11-28, review R1-10, fp4-35k.45):** "never cuts a real turn" is wrong.
  In the committed simulations (`episodes/*.sim.json.gz`), 4 of 9,147 simulator turns in seed 1
  (`results/2026-11-25-core-qwen3.5-9b-seed1-dtai/`, 4 episodes) and 11 of 8,625 in seed 2
  (`results/2026-11-25-core-qwen3.5-9b-seed2/`, 9 episodes) stopped at the cap
  (`finish_reason` "length", 1,024 completion tokens); every other turn stopped on its own.
  The cut turns are long out-of-character deliberations by the simulator (3.5–4.8k characters,
  ending mid-sentence), and the cut text went to the agent as the customer's turn. The cap is
  the same in every condition and the episodes stay in the analysis; nothing is re-run.
  Counts verified by a scratch script over seeds 1 and 2 only.

## D37 (2026-11-20): Trace schema v1 extended additively (retry usage, no-op rounds)

- **Spec §6.7 and the P2 plan:** trace schema v1 is frozen before the sweep; `end.rounds`
  counted every round that fired.
- **Done:** fields added, none removed or renamed: `model_call.retry_usage` (prompt and
  completion tokens of each discarded empty reply), `compaction.event.compacted` (false when
  the round fired but nothing was compactable), and in `end`: `noop_rounds`, `cut_rounds`
  (rounds an exception from the summarizer's endpoint cut; always 0 in complete traces since
  D39) and `agent_usage` (agent tokens
  summed over model calls, retries included). `end.rounds` now counts only rounds that
  compacted something. The evaluator reads a missing `compacted` as true and a missing
  `agent_usage` as the sum over model calls, so older traces still evaluate.
- **Why:** PREREG U16 counts retries in agent tokens, and they were not in the trace; a
  round that changes nothing is not a compaction and should not count as one.
- **Effect on results:** `agent_tokens` (tokens per success) now includes empty-reply
  retries; `rounds` and `first_round_call` in `episodes.csv` exclude no-op rounds, which are
  in the new `noop_rounds` and `cut_rounds` columns.

## D38 (2026-11-20): Smoke test runs the current harness, not the FP3 harness

- **Spec says (§10):** smoke-test the FP3 harness with only defects 3 and 9 fixed (Delta checkout `787c987`).
- **Done:** the user decided (2026-11-20) to smoke-test the harness the pilot and sweep will use. `harness/smoke.py` now gives the study models their own tokenizer and the frozen `budgets/<slug>.json` (B, targets and step cap 44), the same settings as the sweep. Other models keep the old defaults: cl100k, budgets computed per task, 50 steps.
- **Why:** a smoke failure should point at code we will actually run. The FP3 harness still had the compaction defects P1b fixed, so a "before" baseline from it would cost SU without telling us anything for gate G1.
- **Effect on results:** none on the study. G1's throughput and cost projection now come from the real harness, so they are more relevant than the spec intended.

## D39 (2026-11-20): A failed summarizer call is logged and counted, never re-run

- **Spec §6.4 / §6.6 and the P2 plan (D19):** an empty reply or a model error keeps the old
  summary and truncates the round (`summarize_failed+truncate`); an infrastructure error
  (connection, timeout, 5xx after LiteLLM's retries) raises `InfraError`, so the episode ends
  as `infrastructure_error`, retryable, and the sweep re-runs it (up to 3 attempts, PREREG U14).
  D37's `end.cut_rounds` counted the round that error cut.
- **Done:** every failure of the summarizer request, infrastructure included, is handled the
  same way inside the round: the previous summary stays (none if the first round failed), and
  the units the round chose to fold are dropped instead, so the view is cut at the same point
  as after a successful round (rule `summarize_failed`; `+truncate` only if the view still
  misses r·B, as after a success). The episode goes on and is never retryable on this account.
  The trace logs it additively (schema v1, nothing renamed or removed):
  `summarizer_call.ok` false with `error`, `error_class` (exception class name) and `infra`;
  `compaction.event.summary_infra`; `end.summarizer_usage.infra_failures` (beside `failures`).
  `episodes.csv` gains `summarizer_infra_failures`. `cut_rounds` is kept and is 0 in every
  complete trace (only a harness bug can still escape a round, and that crashes the
  episode). Harness bugs outside the request (e.g. a broken prompt template) still crash;
  agent-side infrastructure errors are still retryable (D19's agent half is unchanged).
- **Why:** user decision 2026-11-20: no GPU time spent rerunning episodes; failures are
  logged and counted. Using the success path's cut point keeps the failed round's effect to
  the summary content alone, so a failure does not also change what stays visible.
- **Effect on results:** L3/L4 episodes hit by a summarizer outage are kept and scored as
  they ran, with a stale (or missing) summary for the folded units; they are not re-run, not
  in `episodes/infra/`, and do not count toward U14's 3-attempt exclusion. Their number is in
  `summarizer_infra_failures` (per episode) and is reported. Empty-reply and model-error
  rounds now drop the fold instead of truncating the oldest units to r·B: this can drop a
  little more than before (room for the summary cap stays reserved), and under L4 it drops
  tool units rather than the oldest units of any role. Traces written before D39 still
  evaluate (`infra` missing = false).

## D40 (2026-11-21): vLLM ignores the models' bundled sampling defaults

- **Spec says:** nothing about each model's `generation_config.json`. vLLM's default (`--generation-config auto`) applies those values to every request that doesn't set them.
- **Done:** the server runs with `--generation-config vllm` (slurm/serve_vllm.sh). Only the harness's own settings apply (agent T = 0, user simulator T = 0.7), on top of vLLM's neutral defaults (top_p 1, top_k off).
- **Why:** Qwen3-8B ships top_k 20 / top_p 0.95 / T 0.6 and Qwen3.5-9B ships none. So without this flag the user simulator would sample differently depending on which model serves it. The user chose identical settings for both models (2026-11-21).
- **Effect on results:** the agent is unaffected (greedy at T = 0). With Qwen3-8B, the simulator's replies are slightly more varied than Qwen's recommended setting would give. The setting is the same for every condition, so comparisons stay paired.

## D41 (2026-11-23): One 40/48 GB GPU per job, not an 80 GB H100

- **FP2 §2.3, App. A:** both models on one 80 GB H100, served by vLLM 0.29.0 behind LiteLLM 1.81.11.
- **Done:** each job runs one vLLM 0.34.0 server on a single Delta A100 40 GB or A40 48 GB, behind LiteLLM 1.82.6. Exact packages: `slurm/vllm-lock.txt`, `uv.lock`.
- **Why:** Delta has no H100. With one model per job (D42), one server per GPU suffices.
- **Effect on results:** throughput only; checkpoints, revisions and vLLM flags are identical across conditions. Greedy decoding is not bit-exact across GPU architectures, so a trace may not replay token for token on other hardware.
- **Superseded for the sweep by D53 and D54 (noted 2026-11-26):** every analysed sweep episode ran on one DeltaAI GH200 (H100 96 GB) per job. This entry still covers the smoke, pilot and canary, and the 113 A40 seed-1 episodes that are kept apart (D54).

## D42 (2026-11-23): The agent checkpoint is also the user simulator

- **FP2 §2.3, App. A:** Qwen3-32B-FP8 simulator at T 0.7, top-p 0.8, top-k 20.
- **Done:** the agent checkpoint serves both roles from the same server (spec §10, simulator rule); the simulator samples at T 0.7 on vLLM's neutral defaults (D40).
- **Why:** 32B-FP8 does not fit beside the agent on a 40/48 GB card, and a second GPU per job roughly doubles sweep SU (spec §3: 104 vs 55, central).
- **Effect on results:** a weaker simulator, shared by every condition, so contrasts stay paired. Absolute completion rates are not comparable with hosted-simulator results.

## D43 (2026-11-23): Qwen3-8B is the first fallback, not Qwen3-14B

- **FP2 §2.3:** if the smoke test fails or pilot L0 gold-write accuracy is below 40%, the agent switches to Qwen3-14B.
- **Done:** the fallback order is Qwen3-8B, then Qwen3-14B (spec §10). Budgets, preflight and manifests exist for Qwen3-8B only.
- **Why:** 8B fits one 40 GB card with room for concurrent episodes (serve check: 133,632 KV tokens) at the lowest projected cost (spec §3: 26 SU central).
- **Effect on results:** none unless the fallback triggers; a switch applies to every condition. Qwen3 models use the `hermes` tool-call parser, as FP2 App. A planned for 14B.

## D44 (2026-11-23): Summarizer prompt rewritten for the service domain

- **FP2 §2.3, App. A:** the OpenHands condenser prompt (Lindenbauer et al., 2025, Fig. 11) with minimal domain edits.
- **Done:** `harness/prompts/summarize_L3.txt` and `summarize_L4.txt` keep the condenser's design (each round rewrites the prior summary plus the folded events into fixed sections) but not its wording. Sections are CUSTOMER_REQUEST, IDENTITY, RECORDS, DONE and PENDING; input is role-typed with a read-only context block; IDs and values are copied verbatim, each fact is attributed, and no confirmation is recorded without an event that shows it.
- **Why:** the upstream sections are coding-specific (code state, tests, version control), and the summary sits in the system message (D16), so it must not read as customer consent.
- **Effect on results:** likely a stronger summarizer than the published prompt, which keeps H1a and H2 conservative; L3 is not a replication of Lindenbauer et al.'s condition.

## D45 (2026-11-23): Gate G1 picks Qwen3.5-9B; Qwen3-8B not smoke-tested; no 32B simulator

- **Spec says (§10, PREREG §9.1):** smoke-test the agent models in the §10 order and take the first that passes G1; use Qwen3-32B-FP8 as the user simulator if its cost passes G1, otherwise the agent model also serves as the simulator.
- **Done:** only Qwen3.5-9B was smoke-tested ([`results/2026-11-23-smoke-qwen3.5-9b/`](../results/2026-11-23-smoke-qwen3.5-9b/), job 24429907: 20/20 episodes, 0 parse failures, 0 empty replies, projected sweep 8.8 SU). G1 passes it (`gates/g1.md`). G1's 32B-simulator line also passes (26.4 SU), but it rests on the 3× cost multiplier that `harness/gates.py` proposes as DRAFT and PREREG never fixed. The user decided (2026-11-23) to keep Qwen3.5-9B as both agent and simulator (D42). The Qwen3-8B smoke (job 24430992) was cancelled before it ran.
- **Why:** a 32B simulator needs a second GPU per job, a new serve profile and new manifests, and the Delta batch queue did not start even a 1-GPU job in about 40 h. The §10 order takes the first passing model, so a Qwen3-8B result could not change the choice.
- **Effect on results:** none beyond D42. The choice stays provisional until G2's L0 accuracy floor; if the pilot fails it, Qwen3-8B (D43) needs its own smoke test first.

## D46 (2026-11-23): Smoke and pilot run on Delta's interactive A100 partition

- **Spec says (§10, §11):** the smoke and pilot are normal Delta batch jobs (1 GPU; smoke 1 h 45 min, pilot 2 h).
- **Done:** the batch smoke (job 24350412) waited about 40 h without a start time, so the user decided to run the smoke for one model, then the pilot + canary, each as a single job on `gpuA100x4-interactive` (1 h limit, 2 SU per GPU-hour, twice the batch rate). Scripts, model, revision, vLLM flags and harness code are unchanged (smoke at `e14c828`). The pilot sets `STOP_AFTER=1800` (no episode starts after 30 min) instead of the default time limit − 2400 s, which a 1 h job would make 1200 s.
- **Why:** the deadline (7 Dec), and the smoke ran 20 episodes in 6.5 min on an A100, so a 1 h job is enough.
- **Effect on results:** none on outcomes: the same A100 40 GB as the batch partition. Cost: `run.json` bills the interactive rate (factor 2.0), so G2's projected sweep cost uses the pilot's SU **halved** (`--pilot-su`), the batch A100 rate; the G2 record states the override.

## D47 (2026-11-24): Pilot ran on interactive A40; the sweep runs on interactive A40 only

- **Spec says (§10, §11):** the pilot and the core sweep are batch jobs; the sweep is split into 10 shards per seed (`slurm/sweep.sbatch`, `--array=0-9`, 6 h each). D46 moved the pilot to interactive A100.
- **Done:** the A100 interactive pilot (job 24433234) had not started after about 8 h, so the user decided to also submit the same pilot + canary on `gpuA40x4-interactive` (job 24442904, same commit `b82e1a8`, same output folder, `STOP_AFTER=3600`). The per-episode locks and skip-finished rule kept the two jobs from writing the same episode. The A40 job finished all 33 episodes (20 pilot + 13 canary) in 24 min, and the A100 job was cancelled before it started. On 2026-11-24 the user decided that the core sweep also runs only as 1 h jobs on `gpuA40x4-interactive`: one job at a time (the interactive QOS allows one running job), one shard per seed (`N_SHARDS=1`), resubmitted until the seed is done, with no new episode started in the last 10 min of each job (`STOP_AFTER=3000`). There is no SU floor: the sweep may use the whole balance.
- **Why:** the batch queue never started a job in about 40 h, and the deadline is 7 Dec.
- **Effect on results:** none on outcomes: the A40 48 GB is one of the two GPUs the spec allows, and checkpoint, revision, vLLM flags and code are unchanged. Episodes cut off when a job reaches its 1 h limit are incomplete and re-run from scratch by the next job. Cost: interactive A40 bills 1 SU per GPU-hour, but `run.json` bills every interactive partition at 2.0, so G2 uses the pilot's SU **halved** (`--pilot-su 0.187`, from 0.3741), which is the rate the sweep will actually pay.
- **Superseded by D52, then D53 and D54 (noted 2026-11-26):** the "A40 only" sweep rule became A40 + A100 (D52), then the sweep moved to DeltaAI GH200 in 2 h jobs (D53 seed 2, D54 seed 1). Only job 24488165 (113 seed-1 episodes, kept apart) ran under this rule. The pilot part of this entry stands.

## D48 (2026-11-24): Some agent replies stop at the 2,048-token cap

- **Spec says (§6.6):** the agent's completion is capped at 2,048 tokens.
- **Done:** the cap is unchanged. Thinking mode is off by design (`slurm/serve_vllm.sh`, `enable_thinking: false`), but Qwen3.5-9B sometimes deliberates in its visible reply ("Actually, ...") until it hits the cap (`finish_reason: length`). Pilot: 5 replies in 4 of the 10 airline episodes, 0 in retail; all 4 scored gold-write accuracy 1.0 and 3 succeeded (the fourth gave a wrong total, unrelated to the cut). Canary (airline task 7, one episode per condition): 13 replies in 10 of 13 episodes (L0 1, L1 5, L2 3, L3 3, L4 1). Smoke (retail): 4 replies, in retail_0 and retail_20 under L0 and L2. 17 of the 18 pilot and canary cuts lost only unfinished prose; one (pilot airline_14) sent a `book_reservation` call missing three arguments, which failed (`n_error_writes` 1) and was re-issued correctly on the next turn. After 2 of the 18 the simulator ended the episode (`###OUT-OF-SCOPE###`), both times with every gold write already done.
- **Why kept:** every condition has the same cap and PREREG's contrasts are paired within task (§4.1), so a cost shared by all policies cancels. Raising the cap would make these replies longer: on airline task 7 one cut reply is already 2,048 of B = 3,178 tokens.
- **Effect on results:** a cut reply fills most of an airline budget, so compaction fires on the next turn (canary: after 9 of 11 cuts, against 55 of 212 other replies), and policies remove it differently (L1 drops it, L3/L4 summarize it, L2 cannot mask it because it masks only tool results). If cuts are much more frequent under some policies, the policy contrasts are confounded. The canary (n = 1 per condition) cannot show this, so the evaluation now counts cuts per episode (`agent_length_cuts` in `episodes.csv`) and the analysis writes them per condition (`T12_length_cuts`); the paper reports that table.

## D49 (2026-11-24): One summarizer request per round; summary sections reordered so DONE/PENDING/CHANGES come first

- **Spec says (§6.4, D18, D44):** on `finish_reason == length`, re-ask once with the prompt's limit halved (C // 2), using the second text even if it is cut too. Summary sections in the order CUSTOMER_REQUEST, IDENTITY, RECORDS, DONE, PENDING (L3) and LOOKUPS, RECORDS, CHANGES (L4).
- **Seen first (canary, airline task 7, 2026-11-24):** 58 of 61 summarizer replies stopped at the cap C; 28 of 30 half-limit re-asks were cut again, and the re-asks were 49% of summarizer tokens. Replies were cut inside RECORDS: no L4 summary (0 of 36) reached CHANGES, and L3's PENDING survived in 1 of 8 rounds at r 0.3 and 1 of 10 at r 0.7. So completed and pending actions dropped out of L3/L4 memory, which handicaps summarization against L1/L2. FP2 sets the cap so that it does not "handicap summarization".
- **Done (user decision 2026-11-24, after seeing the canary):**
  - One request per round. A reply cut at C is used as written (still hard-cut to C by our tokenizer). This replaces D18.
  - New section order. L3: DONE, PENDING, CUSTOMER_REQUEST, IDENTITY, RECORDS. L4: CHANGES, LOOKUPS, RECORDS. RECORDS asks for one line per record, starting with its id, with no sentences. The prompt says the sections are in order of importance.
  - The cap C = min(512, ⌊0.25·r·B⌋) is unchanged, so the PREREG value stands.
  - The canary is re-run with these prompts before the sweep.
  - The evaluation counts summaries cut at C per episode (`summary_length_cuts`), and `T12_length_cuts` reports them per condition. Rounds record `summary_length`.
- **Why:** it keeps the frozen cap and budget. A cut now loses the least important lines (record details already used) instead of the actions taken and still to take, and no tokens go to re-asks that are cut anyway.
- **Effect on results:** L3/L4 are not the D44 prompts the earlier traces used: the prompt sha256 in the trace meta tells them apart, and the old canary is superseded. This change was made after seeing canary outcomes, and the paper must say so. Summaries may still be cut; T12 reports how often, per condition.
- **Outcome (canary re-run, Slurm job 24463105, 2026-11-24):** one 16 min job on interactive A40; 13/13 episodes done, 0 failures. Results in `results/2026-11-24-pilot-qwen3.5-9b/canary-d49/`. Old canary values in parentheses.
  - One summarizer request per round, no re-asks. Summarizer tokens 129,738 (276,113).
  - Summaries still stop at C in 25 of 29 requests (58 of 61).
  - L4: CHANGES present in 17 of 17 used summaries (0 of 18). In two L4 episodes (r 0.3, r 0.7) the model listed read calls under CHANGES.
  - L3: DONE in 12 of 12 (8 of 13), PENDING in 12 of 12 (5 of 13), all five sections in 10 of 12 (5 of 13).
  - Agent replies cut at 2,048: 6 (13).
  - Success is 0 in all 13 episodes (as before): no agent told the customer the required "1628" (communicate check). `db_reward` is 1 in L0, L2 r 0.7 and L3 r 0.3/0.5/0.7.

## D50 (2026-11-24): No retail canary before the sweep

- **Spec says (§10):** the pilot is L0 only, on 10 retail + 10 airline tasks. The spec names no canary.
- **Before the sweep:** retail ran live only under L0 (pilot, smoke) and L2 r 0.5 (smoke). L1, L3 and L4 never ran live on retail. The airline canary covers all 13 conditions, on airline task 7 only.
- **Done (user decision 2026-11-24):** a retail canary (about 10 tasks × L0, L1 r 0.3 and L3 r 0.3, about 0.2 SU) was considered and not run.
- **Checked offline:** the 20 pilot L0 trajectories were replayed through the L1–L4 code with a stub summarizer: one fire per episode, 0 views over B, 0 stubs.
- **Effect on results:** live retail summaries and agent behaviour under L1–L4 are untested before the sweep.

## D51 (2026-11-24): Airline task 7's communicate check expects the cost of all four unflown reservations

- **τ² gold:** task 7's `communicate_info` is ["1628"]. The task's instruction asks for the user's "other upcoming flights" and their total cost.
- **Found:** 1628 = 402 + 296 + 624 + 306, the amounts paid for all four unflown reservations of `daiki_muller_1116` (7WPL39, XEHM4B, 59XX6W, 3EMQJ6; `tau2bench/data/tau2/domains/airline/db.json`, current time 2024-05-15). This includes XEHM4B and 59XX6W, which the user cancels in the task. The other upcoming flights cost 708 (7WPL39 402 + 3EMQJ6 306).
- **Seen:** every L0 run of task 7 failed the check (pilot seed 0, canary seed 1, canary-d49 seed 1). So did all 16 τ² reference trials of task 7 (`tau2bench/data/tau2/results/final/*airline*`).
- **Done:** no exclusion. PREREG §11 rule 3 covers gold writes, not communicate checks. The task stays in; this is a known gold issue.
- **Effect on results:** task 7's success (db × communicate) is 0 in every condition. Gold-write accuracy and `db_reward` are unaffected. Tokens per success include task 7's tokens with no successes.

## D52 (2026-11-25): The sweep also runs on interactive A100, alongside the A40 job

- **D47 says:** the core sweep runs only as 1 h jobs on `gpuA40x4-interactive`, one at a time.
- **Done (user decision 2026-11-25):** job 2 (24507247) waited over 8 h in the A40 interactive queue, so the user decided to also run one 1 h job at a time on `gpuA100x4-interactive`. Each interactive partition has its own one-job-per-user limit, so one A40 job and one A100 job can run at the same time. The A100 job uses the same commit (`EXPECT_SHA=5792e68`), manifest, seed, output folder, `N_SHARDS=1`, `N_WORKERS=10` and `STOP_AFTER=3000`; only the partition differs.
- **How the two jobs share the work** (`harness/sweep.py` at `5792e68`): both walk the same episode list in the same order. Each episode is claimed with an exclusive-create lock (`$OUT/locks/<eid>.lock`, atomic on Delta's NFS `/u`). A finished episode is skipped, and finished is checked again after the lock is taken. Another job's lock is taken over only when it is older than 3 h or `squeue` no longer knows that job; a live episode holds its lock for at most about 62 min. Each job writes its own `runs/` and `logs/` folders, named by job ID.
- **Known small risks:** (1) taking over a dead job's lock is not atomic: if both jobs take over the same lock within about a second, both run that episode and its trace can be corrupted (seen only at job start, on locks left by a killed job); (2) NFS can briefly hide a trace the other job just finished, so a finished episode may run again (the files are replaced whole). The U14 attempt count is read once at job start, so two jobs together can exceed 3 retryable attempts. Before analysis, every trace is checked for a single `end` record and duplicate `done` rows are reported.
- **Effect on results:** the A100 40 GB is one of the two GPUs the spec allows (D41); checkpoint, revision, vLLM flags and code are unchanged. Greedy decoding is not bit-exact across GPU types, so A40 and A100 episodes may differ token for token. The trace does not record the GPU: it is recovered from the `attempts.csv` row (`host` gpua* = A100, gpub* = A40; `run_key` → `runs/<key>/run.json`). Cost: interactive A100 bills 2 SU per GPU-hour, twice the A40 rate.

## D53 (2026-11-25): Seed 2 runs on DeltaAI (GH200: H100 96 GB, ARM CPU); seed 1 stays on Delta

- **Spec says (D41):** each job runs one vLLM server on a single Delta A100 40 GB or A40 48 GB. FP2 §2.3 named one 80 GB H100. D47/D52: the sweep runs on Delta's interactive A40 and A100 partitions.
- **Done (user decision 2026-11-25):** the user's ACCESS allocation CIS261787 added 100 GPU-hours on NCSA DeltaAI (account `bjff-dtai-gh`). Seed 1 keeps running on Delta (A40 + A100, D52). **All of seed 2** runs on DeltaAI's `ghx4` nodes: one GH200 per job, i.e. an H100 with 96 GB HBM3 next to a 72-core Grace CPU (aarch64). The same commit (`5792e68`), manifest, conditions, checkpoint, revision, vLLM flags and pinned package versions (`slurm/vllm-lock.txt`, `uv.lock`) are used; because the CPU is ARM, both Python environments are rebuilt from those locks on DeltaAI. The weights are read from the same files on the shared `/work/hdd`. DeltaAI keeps its own copies of everything else under `/work/{hdd,nvme}/bjff/ssura1/dtai/`, apart from Delta's x86 environments.
- **No shared work between the two machines:** Delta jobs run only seed 1 and DeltaAI jobs only seed 2, and each writes its own output folder (separate home directories). The lock takeover in `harness/sweep.py` asks the local `squeue` whether the lock's job is alive, which would be wrong across clusters; splitting by seed means no episode is ever claimed on both machines.
- **Effect on results:** within a seed, every condition and its L0 reference run on the same hardware class (seed 2: H100 only; seed 1: A40 and A100, D52), so the paired per-(task, seed) comparisons are unaffected. Differences between seeds now include the GPU and CPU type as well as sampling. Greedy decoding is not bit-exact across GPU architectures (D41). The GPU of every seed-2 episode is the GH200 (hosts `gh*`). Cost: interactive GH200 bills 2 SU per GPU-hour, batch 1 SU, against the separate DeltaAI balance.
- **Addendum (2026-11-26, blind review m5):** seed 2 ran as one Slurm job, 3678714, on `ghx4-interactive` (2 h limit), with `STOP_AFTER=6600` (no new episode after 6,600 s), on GPU `NVIDIA GH200 120GB` (host gh095), for 3.51 SU (`results/2026-11-25-core-qwen3.5-9b-seed2/runs/*/run.json`). The seed-1 part of this entry was replaced by D54.

## D54 (2026-11-25): All of seed 1 re-runs on DeltaAI; the 113 A40 seed-1 episodes are kept apart

- **D47/D52/D53 said:** seed 1 runs on Delta's interactive A40 (and A100, D52) partitions; seed 2 runs on DeltaAI (D53).
- **Done (user decision 2026-11-25):** the Delta seed-1 jobs had waited about 16 h without starting, while seed 2 finished on DeltaAI in one 2 h job. After a blind integrity review of seed 2 (`docs/notes/2026-11-25-blind-review.md`; no outcomes by condition were looked at), the user decided to run **all 1,677 seed-1 episodes on DeltaAI** with the seed-2 settings: one GH200 per job, `ghx4-interactive`, 2 h jobs, `N_WORKERS=10`, commit `5792e68`, written to a separate output folder (`RUN_NAME=core-qwen3.5-9b-seed1-dtai`). One difference, by user decision: new episodes may start until **6,900 s** after job start (5 min before the 2 h limit; seed 2 used 6,600 s). This only changes which job an episode runs in; an episode cut by the limit is re-run from scratch by the next job. The waiting Delta jobs 24507247 (A40) and 24525587 (A100) were cancelled before they started (0 SU).
- **The 113 seed-1 episodes already run on Delta** (job 24488165, A40; `results/2026-11-24-core-qwen3.5-9b/`) are kept but **not pooled**: the analysis uses the DeltaAI run of seed 1. They remain an A40 cross-check of the same 113 episode ids.
- **Zero-call check (review B1):** 101 seed-2 episodes ended at the greeting because the user simulator's first turn was `###OUT-OF-SCOPE###`. Before its sweep starts, the first seed-1 job replays the simulator's first turn of those 101 conversations on the GH200 (same task, condition and seed) to test same-GPU reproducibility. Only first replies are recorded.
- **Effect on results:** both seeds now run on one GPU type, so hardware no longer differs between or within seeds for the analysed data (this replaces the seed-1 hardware wording of D53). Seed 2 still ran before seed 1 and gate G3 was not run (review M1; amendment pending).

## D55 (2026-11-26): The user simulator samples with vLLM's neutral top-p/top-k, not FP2's

- **FP2 §2.3, App. A (as recorded in D42):** the simulator samples at T 0.7, top-p 0.8, top-k 20. The Qwen3.5-9B model card recommends, for non-thinking mode, T 0.7, top_p 0.8, top_k 20, min_p 0, presence_penalty 1.5.
- **Done:** the simulator samples at T 0.7 (`harness/config.py`:8) on vLLM's neutral defaults: top_p 1, top_k off, presence_penalty 0 (`--generation-config vllm`, `slurm/serve_vllm.sh`:25–26; D40, user decision 2026-11-21). Neither the harness nor τ² sends top_p, top_k or presence_penalty; τ²'s own defaults are T 0 for both roles (`tau2bench/src/tau2/config.py`:19–20). The agent and the summarizer run at T 0 (greedy; `harness/config.py`:7, 61), so top_p and top_k have no effect there.
- **Done (user decision 2026-11-26):** the settings stay unchanged for seeds 1–3, and this is reported as a limitation.
- **Why:** seeds 1 and 2 already ran with these settings; changing them for seed 3 would make the seeds incomparable.
- **Effect on results:** the settings are the same in every condition and seed, so comparisons stay paired. With top-p 1 and top-k off the simulator samples from its full distribution, so its replies are likely more varied than FP2 planned. This can shift absolute levels and add noise within a block (the first user turn already differs between conditions in 82 of 129 seed-2 blocks, review i2). It may also change how often the simulator stops at the greeting (D56); this is untested. D40 and D42 already describe the neutral defaults; this entry records the departure from FP2's top-p/top-k explicitly.

## D56 (2026-11-26): A third seed; zero-call blocks excluded; seed order and gate G3 (PREREG A2)

- **Spec and PREREG say:** two sweep seeds, no third (spec §1–2; PREREG §1, §13 item 1). No outcome-based exclusions; simulator-error episodes are kept (PREREG §11 rule 5). Seed 1 runs before seed 2 (spec §6.8, D24), and gate G3 runs before seed 2 (PREREG §9.4).
- **Done (user decision 2026-11-26), recorded as PREREG amendment A2:**
  - **Zero-call blocks (review B1; PREREG §11 rule 8).** A (domain, task, seed) block is excluded from every condition if, in any of its 13 conditions, the simulator's first message (its reply to the fixed greeting) contains `###STOP###`, `###TRANSFER###` or `###OUT-OF-SCOPE###` (τ² `UserSimulator.is_stop`). Later turns are not checked. Every verdict statistic is also reported with these blocks kept (PREREG §8 item 8). Excluded so far: 12 blocks, 156 episodes (141 stopped at the greeting, 15 clean episodes in partly hit blocks):

    | Seed | Retail task | Token | Conditions hit |
    |---|---|---|---|
    | 2 | 5, 18, 21, 22, 53, 63, 111 | `###OUT-OF-SCOPE###` | 13/13 each |
    | 2 | 55 | `###OUT-OF-SCOPE###` | 10/13 (the three L4 episodes escaped) |
    | 1 | 5, 102 | `###OUT-OF-SCOPE###` | 13/13 each |
    | 1 | 47 | `###STOP###` | 13/13 |
    | 1 | 91 | `###OUT-OF-SCOPE###` | 1/13 (L1 r 0.5 only) |

    Seed-3 blocks are added here after seed 3 runs.
  - **First-turn probe (D54; job 3679358, GH200 `gh152`; output in `results/2026-11-25-core-qwen3.5-9b-seed1-dtai/probe/`, copied from DeltaAI `~/probe/out/3679358/` on 2026-11-27, fp4-35k.3).** The 101 seed-2 first turns gave `###OUT-OF-SCOPE###` again 101/101, both sent one at a time and batched. The same 8 tasks at other seeds: seed 1, retail 5 `###OUT-OF-SCOPE###` (2/2 repeats); seed 0, retail 53 and 111 `###OUT-OF-SCOPE###` and retail 55 `###STOP###` (2/2 repeats each). 0 errors. So on one GPU type the stop is a repeatable draw of a given task and seed; re-running the same seed would repeat it.
  - **Seed 3.** All 1,677 episodes of `core-qwen3.5-9b` (129 tasks × 13 conditions). Code identical to `5792e68` except a manifest-only change that adds seed 3, on branch `sweep-seed3` (its SHA is recorded in the seed-3 `run.json`); same checkpoint, revision, vLLM flags, budgets, step cap and DeltaAI environments. One GH200 per job on `ghx4-interactive`, 2 h jobs, `N_WORKERS=10`, new episodes start until 6,900 s (as for seed 1, D54), own output folder; about 3.5–4 SU. Seeds are pooled per PREREG §4.6 on complete blocks only. If seed 3 is not complete when the final analysis runs, it is left out of the primary analysis; completeness is judged against the global task set (review B2).
  - **Seed order and G3 (review M1).** Seed 2 ran first (D53, D54), so G3 was never run. G3 no longer applies: it protected the shared Delta balance so that seed 2 could fall back to the core cells, while both seeds ran on the separate DeltaAI allocation with all 13 conditions. Cost: seed 2 3.51 SU (job 3678714), seed 1 3.38 SU (job 3679358). Instead, `accounts` is checked before each seed-3 submission and the balance is recorded (scratch record, before submission).
- **Why:** rule 8: the first simulator message comes before any agent action and its input is the same in every condition, so it says nothing about the context policy; τ²'s guidelines make a stop at the greeting a simulator error (`simulation_guidelines.md`:14, 16), and τ² records such runs as a normal `USER_STOP` (issue #517, open PR #548). Seed 3: precision (about 12% narrower CIs for H1a/H1b) and recovering tasks lost to rule 8 (retail 5 is hit in both seeds). G3: it no longer guards anything.
- **Effect on results:** rule 8 removes 12 retail blocks so far (8 in seed 2, 4 in seed 1); both versions are reported. Seed 3 adds a third independent draw of the simulator's sampling and narrows CIs; seeds stay paired within task. Running seed 2 first changes no outcome. The user and/or the team saw seed-2 accuracy by condition (interim report, 2026-11-25) before approving these changes; PREREG A2 states what was seen and when.

## D57 (2026-11-27): How PREREG §8 items 4 and 5 are read where PREREG is not explicit

- **PREREG §8 says:** item 4 (re-fetch framing [U12]): if fewer than 5% of high-information gold-write leaves in sweep L0 episodes are in the dependence subset, the study is framed as one about recovering compacted state. Item 5: all accuracy contrasts restricted to the dependence subset. §8 has "no verdicts". It does not say which leaves count in item 4's share, whether a CI enters the 5% test, at what level item 5's subset is defined, how accuracy is averaged in it, or whether Π1 is included or Holm-adjusted.
- **Done (readings):**
  - **8.4:** the share excludes *derived* leaves, as §3's leaf definition does. The 5% test uses the point estimate; §8 names no CI condition, so the CI is reported but not used in the test.
  - **8.5:** the subset is defined per write, as FP2 §2.5 defines it ("writes whose value was last visible more than 4k tokens earlier in the L0 run"). Accuracy in the subset is averaged over episodes with at least one such write. Π1 counts as an accuracy contrast and is included. No Holm adjustment, since §8 makes no verdicts.
- **How the readings were fixed:** by reading the PREREG text and the analysis code, without viewing any §8 result. Seed 1 and seed 2 interim outputs existed at the time (see PREREG A2, "Data seen"), but the §8 tables were never produced on real data, except a blind dry run that printed counts only.
- **Effect on results:** none on any verdict (§8 makes none). These readings set how items 4 and 5 are computed and reported.

## D58 (2026-11-27): Seed 3 has a fixed stop; the interim looks are disclosed (PREREG A4)

- **PREREG A2 says:** seed 3 enters the primary analysis only if it is complete "when the final analysis runs". It sets no date, so the team could choose between the seeds-1+2 and seeds-1–3 answers after seeing both.
- **Done (2026-11-27), recorded as PREREG amendment A4:**
  - The final confirmatory analysis runs at 2026-12-01 12:00 CST, or as soon as seed 3 is complete, whichever comes first. Seed 3 enters the primary analysis only if it is complete then (as `stats.complete_seeds` defines it). Otherwise the primary analysis is seeds 1 and 2, and seed 3 is reported only as a count of episodes run. No later run with more seed-3 data replaces the primary result.
  - The seeds-1+2 verdicts are reported in the paper as an interim look, beside the final result.
  - Three outcome looks are disclosed: the seed-2 interim report with directions (2026-11-25), a seeds-1+2 verdict run (`results/interim-2026-11-27-seeds12/`, not yet committed; 2026-11-26 22:46 PST), and the full project review (2026-11-27). A4 was written knowing the seeds-1+2 outcomes by condition.
  - Added descriptive and sensitivity reports, fixed before seed 3 has data: Monte Carlo error of every Holm-deciding p (fp4-35k.9); the "gold value not in view" share beside Π2 (fp4-35k.8); T1 and Π2 per domain and per r (fp4-35k.6); success without retail 20, 21, 36, 37 and 100 (τ² `modify_pending_order_items` bug, fp4-35k.10).
- **Why:** to remove optional stopping on seed 3 (review 2026-11-27, fp4-35k.2), and to put on record what was seen before seed 3.
- **Effect on results:** no verdict rule, threshold, margin, bootstrap seed (20261207) or replicate count (2,000) changes. If seed 3 is not complete by the stop, the primary result is the seeds-1+2 result and its CIs are wider than with three seeds.

## D59 (2026-11-27): κ < 0.8 no longer triggers full hand-labelling; caveat and sensitivity instead

- **PREREG says (§1, line 66; FP2 §2.5):** "κ ≥ 0.8 per category, else full hand-labelling of that category". `analysis/annotate` flags such a category "fully hand-label".
- **Done (2026-11-27, fp4-35k.16), before any κ exists:** a category whose κ with the labeler is below 0.8 (or undefined) for either annotator is **not** hand-labelled in full. Instead:
  1. **κ with a CI.** κ is reported per category (one-vs-rest for `user`, `tool`, `both`, `derived`; overall; `paraphrase`) for the annotator pair and for each annotator against the labeler, each with a 95% percentile bootstrap CI over the 150 items (2,000 replicates, seed 20261207; replicates with undefined κ are counted and reported). The flag uses the point estimate, as the `kappa` command does now. The CI has to be added to `analysis/annotate` before κ is run.
  2. **Caveat.** Every result that uses a flagged category carries a caveat in the paper naming the category, its κ and CI, and the labeler's error rate for it, estimated from the adjudicated labels on the sample and re-weighted to the 1,058 high-information leaves by the sampling fractions (available ÷ drawn per stratum, `analysis/annotate/labels/leaves/manifest.json`).
  3. **Sensitivity with the human labels.** The affected statistics are recomputed after dropping every sampled leaf whose adjudicated human label disagrees with the labeler's on the flagged category, in every episode, condition and seed (join on domain, task, effective gold-write index and leaf index, as in `key.csv`). A leaf the humans call `derived` is dropped from the H2 strata and the §8 item 4 share. Reported beside the primary result, no verdict.
- **Which results use the labels.** The per-episode provenance label (`provenance.episode_labels`) uses the same text and record matching that the leaf annotation checks on the instructions (`provenance.instruction_labels`). So: `user`, `both` and `paraphrase` → the H2 dialogue stratum; `tool` → the H2 record-only stratum; `derived` → which leaves enter H2 and the §8 item 4 dependence share (D57). Affected: H2 (A9, §7.3), §8 items 1 and 2 (H2 matched-only and own-trace), §8 item 4, the provenance terms of the §8 item 6 models, and any descriptive provenance table. Accuracy, success, tokens, H1a/H1b, H3a/H3b and H4 do not use the labels.
- **Why:** full hand-labelling is not feasible by the 2026-12-07 deadline. The sample already holds every leaf the labeler calls `paraphrase` (16), `derived` (14) or `user` (14); `both` has 134 high-information leaves and `tool` 880. Labelling the 908 of them not in the sample would take about 30–45 hours per annotator at 2–3 min a leaf.
- **What was seen when this was decided:** seed-1 and seed-2 outcomes by condition and the seeds-1+2 verdicts, including H2 "disconfirmed" (PREREG A4 lists these looks). No annotation label and no κ existed: nobody had labelled a leaf, and the sample was generated the same day (`analysis/annotate/labels/leaves/`; `key.csv` SHA-256 `dc7a2eac063eeffe007f95167b922fafba0c55e9bad1a57766bea3c9cd13cc1b`, kept outside the repo and withheld from the annotators).
- **Effect on results:** no verdict rule changes. The primary H2 estimate and verdict always use the automatic labels, whatever κ is. Under the old rule a low κ would have replaced the automatic labels of the whole category before H2 was computed; now a weak labeler shows up as a caveat and a sensitivity, not as relabelled H2 strata. `GUIDELINES.md` now points to this entry. Update 2026-11-28 (fp4-35k.47): the `kappa` command now prints the D59 rule (κ with a 95% bootstrap CI, caveat, sensitivity) instead of "fully hand-label", and `make analysis HUMAN_LABELS=...` runs the sensitivity (T28). A leaf the humans call `derived` is dropped where the labeler did not also call it derived.

## D60 (2026-11-27): τ² bug in `modify_pending_order_items`; success sensitivity without five retail tasks (PREREG A4)

- **Found (review 2026-11-27, fp4-35k.10):** τ²'s `modify_pending_order_items` (`tau2bench/src/tau2/domains/retail/tools.py`:496–539) checks each (old, new) item pair in one loop. The write loop then gives every modified item the price and options of the last variant checked. So the final database depends on the order of the items in the call. Success is τ²'s `db_reward` (PREREG §3), so success depends on item order too. Accuracy scores each write's arguments without regard to order and is unaffected.
- **Tasks hit:** the five retail tasks whose gold has a multi-item modify: 20, 21, 36, 37 and 100. Replaying each task's gold writes with the items reversed gives a different database hash for all five (scratch script, 2026-11-27).
- **Episodes hit (seeds 1 and 2, primary analysis):** 6, all in seed 1: retail 100 L0, L1 r=0.3, L2 r=0.7, L4 r=0.5; retail 21 L0, L4 r=0.7. Each makes every gold write right, makes no extra write, ends normally, and has success 0. In each, the agent lists the right item pairs in another order. Replaying its writes with the items in gold order gives the gold database. One more seed-2 episode (retail 37 L2 r=0.5) meets the first three conditions but stopped at the step cap, so τ² gives it 0 anyway; it is not counted.
- **Done:** τ² is **not** patched; patching it would break comparability with other τ² results. The defect is logged as a U17 candidate (§11 rule 3) of the environment, not of the gold. No write and no task is excluded: an agent that lists the items in gold order succeeds, so the gold is reachable. PREREG A4 Change 3 adds a success sensitivity without these five tasks (`analysis/study/sensitivity.py`, table T21, macros `\TauBugEpisodes` and `\SuccessSensitivityVerdict`). It is descriptive only: no verdict, no Holm family.
- **Effect on results:** none on any verdict. On seeds 1 and 2, success rises by 0.8 to 2.2 pp per condition without the five tasks. The success-based cost ratios barely move (ρ 1.08 → 1.08, ρ₄ 1.10 → 1.10, κ 1.06 → 1.07), and no success-based threshold is crossed (H1a and H4 cost arms, H4 cost disconfirmation). Accuracy-based results are unaffected.

## D61 (2026-11-27): U17 gold-defect review of τ²'s "Error in golden actions" warnings; no new exclusion

- **Record (PREREG §11 rule 3, U17; review 2026-11-27, fp4-35k.21):** τ²'s evaluator replays each task's gold actions on a fresh environment and logs, then swallows, any that raise ("Error in golden actions"; `evaluator_env.py`:104–115). The core-sweep logs hold 173 such warnings for seed 1 (`results/2026-11-25-core-qwen3.5-9b-seed1-dtai/slurm-fp4-core-s1-3679358_0.out`) and 172 for seed 2 (`results/2026-11-25-core-qwen3.5-9b-seed2/slurm-fp4-core-s2-3678714_0.out`). Every warning was traced to one gold action: replaying all gold actions, reads included, of the 129 study tasks shows 14 that raise, all in 13 retail tasks and none in airline. Each fails once per episode that reaches τ²'s environment check (termination `agent_stop` or `user_stop`; a step-cap episode scores 0 without a replay). That prediction matches the log count for every action in both seeds. **Write:** 13 per seed, all retail 64's `exchange_delivered_order_items` (the order is pending), which `EXCLUDED_GOLD` already removes from the effective gold (§11 rule 2; `harness/episode.py`). **Reads:** 160 in seed 1 and 159 in seed 2. These are lookups that find no record in the initial DB: `get_product_details` on product 6086499569 in retail 2, 3 and 4 (39 and 39); `find_user_id_by_email` in retail 35 (13 and 13), 37 and 38 (8 + 10 and 9 + 7), and 54 and 55 (13 + 12 and 13 + 13); `find_user_id_by_name_zip` in retail 39 (13 and 13); and two `get_order_details` calls in each of retail 46 and 47 (52 and 52). A read cannot change the database, so it cannot change τ²'s `db_reward` or the effective gold, which holds writes only. Preflight's gold replay (`replay_gold`, `preflight/qwen3.5-9b.json` `ok: true`) already checks that every other effective gold write succeeds and changes the DB. **Decision:** no write defect beyond retail 64 (and retail 105, §11 rule 2), so nothing is excluded and `analysis/study/exclusions.json` gets no U17 entry. Nothing was excluded, so no two-person task-packet adjudication was needed. **Other candidates the review found, also not excluded:** (1) τ²'s item-order bug in `modify_pending_order_items` (retail 20, 21, 36, 37, 100) is an environment defect, not a gold defect: the gold can be reached by listing items in gold order. It is handled by D60 and success sensitivity T21. (2) The `payment_id` leaf of airline `update_reservation_baggages` gold writes that charge $0 (airline 12, 17, 21, 22, 33) cannot change the DB, because τ² only validates the payment there. These leaves give false wrong-argument labels. This is open bug fp4-35k.26, not yet decided; any exclusion would need its own §11 rule 3 decision and DEVIATIONS entry. **Code:** a `gold_write` entry may now carry an optional `gold_index`, so a single gold write of a tool can be excluded rather than every write of it (`analysis/study/exclusions.py` docstring, `docs/evaluation-csv.md`). Without it, behaviour is unchanged. **Effect on results:** none. The exclusions file is unchanged, and re-running `make eval` on seed 2 reproduces the committed `eval/` CSVs byte for byte.

## D62 (2026-11-27): Post-hoc label sensitivity: zero-charge `payment_id` leaves and flight keys τ² drops (not pre-specified)

- **Found (review V7, fp4-35k.26; confirmed by fp4-35k.21 and .38):** two kinds of wrong-argument label that no database difference backs. (1) τ²'s `update_reservation_baggages` charges 50 × the increase in non-free bags (`tau2bench/src/tau2/domains/airline/tools.py`:548–589, `_payment_for_update` :145–184). The gold writes of airline 12 (gold index 0), 17 (2), 21 (1), 22 (2) and 33 (1) charge $0. Replaying every airline study task's gold shows these are the only effective gold writes that carry a `payment_id` and record no payment (`tests/test_label_sensitivity_tau2.py`). τ² only checks that the `payment_id` is a non-certificate method of the user, so a matched agent call that names another of the user's methods leaves the same database. In seeds 1–2, 13 writes are wrong-argument on that leaf alone. Seed 1 has 4: airline 21 L0, L1 r=0.7 and L4 r=0.7, and 22 L1 r=0.5. Seed 2 has 9: airline 21 L0, L4 r=0.5 and L4 r=0.7; 22 L1–L4 r=0.5; and 33 L1 and L4 r=0.7. One more write (airline 17 L1 r=0.3, seed 1) is also wrong on `nonfree_baggages`, so it stays wrong. The leaf occurs in 130 episodes (65 per seed). (2) `book_reservation` and `update_reservation_flights` turn each `flights` dict into `FlightInfo` (fields `flight_number` and `date`; tools.py:217–218 and :619–620), and pydantic silently drops any other key. The matcher still counted the agent's `origin`, `destination` and `price` keys as extra leaves. Four writes are wrong-argument for that reason only: airline 30 L0 and 35 L0 (seed 1) and 8 L3 r=0.5 (seed 2), all with `db_reward` 1, and airline 17 L3 r=0.7 (seed 1), whose episode fails on another write. Together these explain all 4 episodes with accuracy < 1 and `db_reward` 1: airline 22 L2 r=0.5 (seed 2), 30 L0 and 35 L0 (seed 1), and 8 L3 r=0.5 (seed 2).
- **Why a sensitivity only:** PREREG A4 lists two outcome looks at seeds 1–2. Changing the primary evaluator now would be an outcome-informed change. So the primary evaluator, the eval CSVs, `analysis/study/exclusions.json`, `hypotheses.json` and every existing table stay as they are. The sensitivity was not pre-specified in A4. It is post hoc and descriptive only: no verdict reads it.
- **Done:** `analysis/study/label_sensitivity.py` (table T23, macros `\LabelSens*`, `scope.json` `label_sensitivity`). It works from the committed CSVs and does not re-run τ². It rebuilds the gold arguments from `leaves.csv` and takes the agent's from `agent_writes.canonical_arguments`. It then re-matches every gold write of the three tools with the evaluator's own solver, after two changes: `payment_id` is removed from both sides of the five zero-charge writes, and the agent's `flights` dicts keep only `FlightInfo`'s keys. Two checks run first, and the analysis stops if either fails. Without the two changes, the re-match must reproduce every CSV label, matched call and cost. The episode columns recounted from the CSVs must equal `episodes.csv`. No write moves to another call or list pairing (0 re-matched), so the decision calls, context flags and confusions stay valid from the CSVs. Zero-charge `payment_id` leaves become non-leaves: they leave the leaf counts, the H2 strata, Π2's pressure flag, value-in-context and leaf confusion. It uses the same bootstrap W (2,000 replicates, seed 20261207) and the same Holm families as the primary analysis.
- **Effect (seeds 1 and 2, primary variant; the A2-kept variant relabels the same 17 writes):** 17 gold writes change from wrong-argument to correct (13 zero-charge, 4 flight keys; 7 in seed 1, 10 in seed 2). 133 episodes change some label-dependent column, 17 of them in accuracy. Accuracy rises by at most 1.2 pp in any condition (L0 68.4 → 69.6 %). The share wrong-argument falls by at most 0.9 pp. The share missing is unchanged. H3a/H3b: B1 −1.9 → −1.9, B2 −4.9 [−8.5, −1.0] (Holm p 0.045) unchanged, B3 +0.9 → +0.9, B4 +1.6 → +1.8 and B5 −0.4 → −0.4 pp. One rule arm crosses its threshold: H2's `disconfirm_same_sign`. Its e_rec 95% CI lower bound goes from +0.08 pp to 0.00 pp, so "CI above 0" no longer holds. H2 stays disconfirmed through `disconfirm_small_interaction` (I's CI upper bound 1.5 → 1.4 pp, below 5). Other numbers: Π1 11.9 → 13.2 pp (still met); E1's margin p 0.015 → 0.017 (still below 0.025); A2 +2.3 → +2.7 pp. No verdict or precondition changes. `hypotheses.json` for seeds 1+2 is byte-identical to `results/interim-2026-11-27-seeds12/analysis-primary/hypotheses.json`.

## D63 (2026-11-28): Airline compaction regime: rounds miss r·B, masking falls back to truncation, the request is often evicted (descriptive)

- **Found (review R1-1 and V5, fp4-35k.7):** PREREG §5.4 lists "overshoot counts" among the descriptives, but no code computed them. In airline, the units no policy may compact (D11: the newest unit and the newest tool unit) often exceed r·B on their own: a `search_onestop_flight` result or a 2,048-token agent reply is larger than the airline target, whose median B is small. A round then truncates everything else and still ends above r·B, and often above B, so the next call fires again.
- **Done:** `analysis/study/regime.py` (table T26, `<out>/regime.json`, macros such as `\AirlineOvershootRZeroPointThree`, `\AirlineMaskTruncShare`, `\AirlineMaskStubShare`, `\FirstFireCall`). It reads every `compaction` record of the committed traces of the analysed episodes (primary variant: A2 blocks and every other exclusion applied, as for `hypotheses.json`). For each round it records overshoot (tokens after > r·B), a view still above B, a round on the previous model call (back-to-back), the rule, the stub (no customer turn left in view), and the tokens of the protected units alone, recomputed from the τ² sim with the trigger's own token count. Shares are ratios of sums over rounds, with the registered task-clustered bootstrap (seed 20261207, 2,000 replicates). The per-episode round counts and first compacting call match `episodes.csv` in all 3,198 episodes. It is descriptive only: no verdict reads it, and the eval CSVs and the harness are unchanged.
- **Rates (seeds 1 and 2; policies L1–L4 pooled unless named; seed 1 / seed 2 in brackets):**
  - Rounds ending above r·B: airline 60.5% at r = 0.3, 37.3% at 0.5, 21.5% at 0.7 (57.2 / 63.4, 33.8 / 40.4, 20.3 / 22.7). Retail 4.2%, 1.4%, 0.4% (at most 3.5% in seed 1 and 4.8% in seed 2).
  - Rounds ending above B: 384 of 3,080 airline rounds (12.5%); per r, 55, 55, 57 in seed 1 and 81, 68, 68 in seed 2. Retail: none. 26.4% of airline rounds fired on the call right after another round (retail 0.1%). 1,053 of the 1,220 airline overshoots were followed by another round (L2, seed 2: 135 of 155).
  - Why: in every overshoot round (airline 1,220 of 1,220, retail 51 of 51) the view after the round held only the protected units, so there was nothing left to compact. The protected units alone exceeded r·B in 1,044 of the 1,220 airline overshoots (85.6%), and 1,208 (99.0%) once the summary block is counted, which counts toward the budget under L3/L4 (seed 2: 586 and 667 of 676). In the remaining few, the user-query stub tipped the view over r·B.
  - Masking (L2): 86.9% of airline rounds truncated (mask+truncate or truncate; 88.3 / 85.5), and 13.1% only masked. In retail, 79.4% only masked (82.3 / 76.6).
  - Request eviction: 38.3% of airline L2 rounds left no customer turn in view, so the stub stood in for the customer's request: 51.3%, 38.1% and 24.7% at r = 0.3, 0.5, 0.7 (seed 1 39.1%, seed 2 37.4%). Retail: 4.4%. Over all four policies, the rates were 40.3% in airline and 3.5% in retail.
  - Compaction first fired at the agent's 2nd model call (median over the compacting episodes).
- **What this changes in the FP2 framing:** FP2 (`paper/fp2/method.md`, RQ2) says masking "keeps every dialogue turn verbatim but hides records". In retail that mostly holds. In airline it does not: masking alone almost never reaches the target, so L2 truncates whole units, customer turns included, and in about two in five rounds the customer's request leaves the view. Airline is a request-eviction regime for every policy, not a records-only loss for masking. The H2 crossover premise (masking loses records, summarization loses dialogue) therefore applies to retail but not to airline. FP2 is the submitted record and is not edited. The FP4 paper describes airline this way and quotes the rates through the macros above.
- **Effect on results:** none on any verdict or estimate. Nothing is excluded or re-run, and the harness, budgets, eval CSVs and `hypotheses.json` are unchanged: `hypotheses.json` for seeds 1+2 is byte-identical to `results/interim-2026-11-27-seeds12/analysis-primary/hypotheses.json`. The entry records the regime the data were generated in, and the reason the airline and retail results differ.

## D64 (2026-11-28): GEE robustness models follow PREREG §8.6: write-tool and provenance models added; estimand stated

- **PREREG §8.6 (§8 item 6, "no verdicts"):** "Robustness models (SHOULD): the GEE / mixed models of FP2 §2.6 (write tool as a fixed effect; tokens-since-visible in the provenance model). They never change a verdict." FP2 §2.6 lists mixed models with random task intercepts: (1) gold write correct ~ policy × r + write tool; (2) argument-level error ~ policy × provenance × r + write tool + tokens since visible; (3) action-level models for missing and for wrong-argument given matched; (4) count models for re-lookups and re-asks.
- **Found (review R3-6, fp4-35k.29):** `gee.run(df, tabs)` passed no covariates. T10/T11 (D34) fit condition (+ domain) only: no write-tool term and no provenance model, so no GEE analogue of A9. Their accuracy outcome is expanded to one Bernoulli row per effective gold write.
- **Done (`analysis/study/gee.py`; `__main__.py` now passes `leaves=`):** two models beside T10/T11, in new tables T10c_gee (coefficients), T10c_gee_models (formula, rows, clusters, working correlation, convergence) and T11c_gee_contrasts. Both are binomial-logit GEE (statsmodels), clustered by task (domain, task), with robust sandwich SEs, 95% Wald CIs and unadjusted p. Seeds 1+2, primary variant:
  - `accuracy_tool`, FP2 model (1): gold write correct ~ condition (policy × r saturated, L0 reference) + write tool. One row per effective gold write: 5,512 rows, 3,198 episodes, 128 clusters. The exchangeable working correlation converged (ρ = 0.18). The tool is keyed `<domain>:<tool>` (12 levels, reference `airline:book_reservation`). Tools nest domain, so the model has no domain term. Contrasts A1–A6 and A8 are the same as in T11. `retail:modify_pending_order_payment` occurs in one task only, so its coefficient (OR 31) is that task's level and its robust SE rests on one cluster. It is a nuisance term; do not read it.
  - `leaf_error`, FP2 model (2): high-information leaf wrong (primary scoring: a missing write's leaves are wrong) ~ condition × provenance + write tool + tokens since visible. Rows are the H2 leaves: high-information leaves whose L0-run label (`provenance_l0`, PREREG §3) is dialogue or record-only, so derived and low-information leaves are dropped. That gives 25,987 rows, 3,198 episodes and 128 clusters. Condition × provenance is saturated (references L0 and record-only). Tokens since visible is `tokens_since_visible_l0` per 1k tokens, entered linearly. A never-visible indicator is added only if some leaf has no L0 value; seeds 1+2 have none. Contrasts on the log-odds scale, r-pooled as the equal-weight mean over r (§4.4): e_rec = L2 − L3 in record-only; e_dia = L3 − L2 in dialogue; A9 = I = (e_rec + e_dia)/2 = −½ · mean over r of the (L2 − L3) difference in the condition × dialogue terms.
- **What could not be fitted as specified:** the provenance model does not converge under the exchangeable working correlation. statsmodels' Fisher scoring diverges: the estimates overflow to NaN within about 8 iterations ("overflow encountered in exp", "invalid value encountered in divide"). It fails the same way with GLM starting values, with the correlation fixed at 0.3 or 0.45 (at 0.2 the iteration limit is reached), and with step-halving on the score norm (the steps stall). The fit converges without between-task terms (condition × provenance + tokens) and fails as soon as any one enters (domain or write tool): leaf clusters are large (26 to 1,313 leaves) and the within-task correlation is about 0.2–0.5. So `leaf_error` uses the independence working correlation, and T10c_gee_models gives the reason. GEE point estimates and robust SEs are consistent under any working correlation; only efficiency is lost. The code tries exchangeable first and falls back to independence only when that fit fails (`_estimate86`). Under independence, the point estimates equal a logistic GLM's and the SEs are cluster-robust.
- **Still not done:** FP2 model (3), wrong-argument given matched, and model (4), count models for re-lookups and re-asks. T10's `missing` outcome (one row per gold write, condition + domain) is the action-level missing model without the write-tool term.
- **Estimand difference (applies to T10 `accuracy`, T11 A1–A8 and T10c `accuracy_tool`):** the primary accuracy (PREREG §3) is the mean over episodes of each episode's share of gold writes that are correct, on the probability scale (pp). Each episode has weight 1. The GEE expands each episode into one row per gold write, so it estimates a **write-weighted, population-averaged log-odds**: an episode with four gold writes counts four times. The GEE odds ratios are therefore on another scale and another weighting than the T1 contrasts. Only signs and rough agreement can be compared. The same holds for A9: the bootstrap A9 is half the difference-in-differences of stratum error rates (ratios of sums over leaves, pp). The GEE A9 is half the difference-in-differences of leaf-error log-odds, conditional on write tool and tokens since visible. GEE is also a marginal model, whereas FP2 named conditional random-intercept models (D34).
- **Robustness only, no verdicts:** PREREG §8 is headed "Secondary and sensitivity analyses (no verdicts)", and item 6 says the models "never change a verdict". `hypotheses.py` does not read any GEE output.
- **Estimates (seeds 1+2, primary variant):** `accuracy_tool`: A2 (L3 vs L2, r = 0.5) OR 1.18 [0.89, 1.57], p 0.25 (T11 without tool: 1.17 [0.89, 1.54]); A8 (L4 vs best single, L3) OR 0.90 [0.77, 1.07], p 0.23; A4–A6 Wald p 0.48, 0.55, 0.77. `leaf_error`: e_rec OR 1.22 [0.99, 1.51], p 0.063; e_dia OR 0.72 [0.55, 0.95], p 0.021; A9 = I OR 0.94 [0.82, 1.08], p 0.37. Tokens since visible: OR 1.16 per 1k tokens [1.07, 1.26], p < 0.001. Dialogue vs record-only at L0: OR 0.36 [0.17, 0.79]. These agree in sign with the bootstrap: e_rec +4.0 pp [+0.1, +8.2], e_dia −6.2 pp [−11.3, −0.8], I −1.1 pp [−3.7, +1.5].
- **Effect on results:** none on any verdict. T10_gee, T10_gee_models and T11_gee_contrasts are byte-identical to before (the new models are in separate tables), and so is every other table. `hypotheses.json` for seeds 1+2 is byte-identical to `results/interim-2026-11-27-seeds12/analysis-primary/hypotheses.json`. The GEE step adds about 1.5 s.

## D65 (2026-11-28): A seed fixes the simulator only up to vLLM numerics; resolved engine settings recorded (descriptive)

- **Plan:** FP2 and PREREG pair conditions within a (task, seed) block and treat the simulator seed as fixing the simulator's behaviour. run.json / server.json recorded the serve command, not the settings vLLM resolves at start-up.
- **Found (review R5-4, R6-7; fp4-35k.33):** the first user-simulator message (its reply to the fixed greeting) has the same input and seed in all 13 conditions of a block, yet it differs between conditions in 89 of 129 blocks in seed 1 and 82 of 129 in seed 2. The first 113 seed-1 episodes, also run on a Delta A40 (`results/2026-11-24-core-qwen3.5-9b/`, D54), sent the same first message as on the GH200 in only 49 of 113. vLLM batches the episodes in flight, and the batch changes the floating-point reduction order, so sampled (and near-tie greedy) tokens depend on what else ran. How vLLM batches depends on settings it resolves from the GPU, read from the committed `vllm.log` files: A40 (48 GB) max_num_batched_tokens 2,048 (inferred from the compile range; the A40 log has no scheduler line), decode CUDA graphs up to 256 requests, KV cache 625,952 tokens; GH200 (seeds 1 and 2, and the D56 probe) 8,192, 512 requests, 1,815,387 tokens. vLLM 0.34.0, seed 0, prefix caching, chunked prefill, FLASH_ATTN, full-and-piecewise CUDA graphs are the same on both. L0 per-task accuracy correlates 0.39 between seeds (`\LZeroSeedCorr`), and the seed/simulator residual is 31.4% of the variance (`\SeedResidualShare`).
- **Done:** `harness/vllm_log.py` parses the resolved settings from vLLM's start-up log; `slurm/serve_vllm.sh` `server_info` now writes them to server.json (`engine`, plus the `VLLM_*` environment as `vllm_env`) for future runs. Seed 3 was queued on DeltaAI with `EXPECT_SHA=7a71618`, so its server.json does not have them; its `vllm.log` does, and T27 parses logs whenever server.json lacks `engine`. New descriptive module `analysis/study/simulator_noise.py` (T27_simulator_noise, T27_engine_settings, `simulator_noise.json`, macros `FirstUserMsgDiffers*`, `FirstUserMsgBlocks*`, `FirstUserMsgDiffersShare*` for SeedOne/Two/Three, `FirstUserMsgCrossGPU*`, `Engine*`, `CrossGPU*`). Every block counts, A2 blocks included, so both variants give the same counts. The FP4 paper states that a seed fixes the simulator only up to vLLM numerics. The FP2 record (`paper/fp2/related_work.md`, "we hold the simulator fixed") is left as submitted.
- **Effect on results:** none on any verdict. No outcome is read. Pairing by seed still holds the simulator's prompt and sampling settings fixed, but not its replies, so the seed/simulator noise is part of the within-block variance the bootstrap already sees. Seeds 1 and 2 ran on GH200s with the same resolved settings, and seed 3 is queued on DeltaAI GH200s, so the cross-GPU difference does not enter the analysis. Protocol-freeze rule 1 (`docs/PROTOCOL-FREEZE.md`): `make analysis` on the seed-1 and seed-2 folders (primary) gives a `hypotheses.json` byte-identical (`cmp`; sha256 014de323…444e) to `results/interim-2026-11-27-seeds12/analysis-primary/hypotheses.json`, and numbers.tex differs only by the new T27 macros.

## D66 (2026-11-28): Provenance notes: host and GPU in run.json, revision checked after start, r·B flooring, T=0 retry (descriptive)

- **Found (review R1-9, R1-10; fp4-35k.45):** four recorded facts about seeds 1 and 2, none of which changes a result.
  - **Host and GPU are not in the trace.** The trace `meta` (`harness/episode.py`, `episode_meta`) records code, config, budgets, models and hashes but not the host or GPU. Each seed ran as one job on one node, so they come from the run: `runs/<key>/run.json` has `host`, `slurm.SLURM_JOB_NODELIST` and `server.gpu` (seed 1: job 3679358 on gh152, seed 2: job 3678714 on gh095, both "NVIDIA GH200 120GB"), and the `host` column of `attempts.csv` has the same single host for all 1,677 episodes of each seed. `harness/episode.py` is left unchanged: `scripts/dump_prompts.py` requires the harness prompt sources, `episode.py` among them, to be byte-identical to the commit the traces were written at (`5792e68`), so a field added there would break that provenance check. Host and GPU stay a run-level record.
  - **vLLM was started without `--revision`.** `slurm/serve_vllm.sh` served `$HF_REPO` at whatever the offline cache's `refs/main` named; `server_info` then wrote that snapshot's SHA to server.json, and `harness.sweep.check_revision` refused to start episodes unless it equalled the manifest's pin. Both seeds recorded `c202236235762e1c871ad0ccb60c8ee5ba337b9a`, the pinned revision. For future runs `start_vllm` now passes `--revision` and `--tokenizer-revision` set to that snapshot SHA, so the served revision is explicit in `serve_cmd` (test in `tests/test_slurm_scripts.py`). Seed 3 runs at `EXPECT_SHA=7a71618`, so it uses the old script and is unaffected.
  - **Targets are floored.** `target(r) = int(r · B)` (`harness/budgets.py`) is computed in floating point, so for retail tasks 55 (B 22,920) and 72 (B 11,000) at r = 0.7 it is 1 token under the exact product (16,043 and 7,699 instead of 16,044 and 7,700). The budgets file `budgets/qwen3.5-9b.json` stores these values and every trace meta of those episodes (L1–L4, seeds 1 and 2) records the same target, so harness and budgets agree; no other task or r is affected.
  - **The empty-reply retry cannot change output.** The agent re-asks an empty reply up to twice with seed + k (`harness/agent.py`, `EMPTY_RETRIES`), but at T = 0 decoding is greedy and ignores the seed, so a retry would give the same reply up to vLLM numerics (D65). No retry happened: 0 retries over 14,863 agent model calls in seed 1 and 14,235 in seed 2 (`model_call.retries`, `retry_usage`, and `end.agent_usage` retry tokens all zero).
- **Effect on results:** none. No outcome is read, no trace or analysis input changes, and the protocol (`hypotheses.json`) is untouched; the `--revision` flag only affects future runs.

## D67 (2026-11-29): The 20-episode simulator spot-check is not run; simulator errors are not hand-coded on a sample (PREREG §11 rule 5)

- **PREREG §11 rule 5 ("No outcome-based exclusions"):** "Step-cap, overflow, `agent_empty`, summarizer-failure and simulator-error episodes are kept. Simulator errors are reported from the 20-episode spot-check (FP2 §2.7)." FP2 §2.7: "We also spot-check 20 episodes for simulator errors." The spec lists the spot-check sheet as a SHOULD (§6.12).
- **Done:** the spot-check is not run, and no simulator-error rate is estimated. Its tooling is removed from `analysis/annotate` (this commit): the `spotcheck` sheet kind, the `S1`–`S7` codes, the sampler, packet and builder, the `spotcheck` CLI command, and Job 3 of `GUIDELINES.md`. The leaf and failure tooling is unchanged, and the failure taxonomy keeps its `F10` simulator-error code. The copy of the guidelines sent to annotators (`analysis/annotate/packages/`) is left as sent.
- **Why:** the team decided not to spend the annotation time before the deadline.
- **Effect on results:** none on any hypothesis, verdict or reported number. No episode is excluded for a simulator error (rule 5 keeps them), so simulator-error episodes stay in every analysis, as before. The paper reports no simulator-error rate of its own; it cites τ²-bench's 40–47% (Barres et al., 2025). Simulator variability is still reported, but it is not an error rate: T27_simulator_noise (`analysis/study/simulator_noise.py`, D65) counts the blocks whose first simulator message differs between conditions, per seed, and the A40 cross-check; `\LZeroSeedCorr` and `\SeedResidualShare` (`analysis/study/numbers.py`) give the seed-to-seed variation.

## D68 (2026-12-01): Repository cleanup: old runs, drafts and unused analysis outputs removed

- **Removed paths** (readable at `b3243116`): `results/2026-11-22-serve-check/`, `results/2026-11-23-smoke-qwen3.5-9b/`, `results/2026-11-24-pilot-qwen3.5-9b/`; `paper/fp2/`; `docs/superpowers/`, `docs/team/`, `docs/literature/`; `analysis/feasibility/` (its `out/provenance.json` moved to `tests/fixtures/provenance_fp2.json`); `scripts/deltaai/*.snapshot-2026-11-27`; `paper/fp4/missing-macros.tex`, `paper/fp4/todo.py` and the PNG copies of the F7, F8 and P4 figures in `paper/fp4/figures/` (the PDFs the paper uses stay).
- **A40-era tooling removed:** `harness/smoke.py`, `harness/gates.py`, `slurm/smoke.sbatch`, `slurm/serve_check.sbatch` and `make smoke`. The sweep ran on DeltaAI (`scripts/deltaai/`). The G1 and G2 gate records stay in git history.
- **Analysis code removed that only produced unused outputs:** the strict H2 labeller (`--h2-strict-labels`), the T16b no-L0-miss contrast rows with their `DepNoLZeroMiss*` macros, and the `AgentCutShare*` macros. All were post hoc or descriptive and none is in PREREG. The share row `\DependenceShareNoLZeroMiss*` stays.
- **Tests:** duplicate tests removed; each claim in `docs/ARCHITECTURE.md` §9 still has a test.
- **Effect on results:** none. `hypotheses.json` (primary and keep-A2) is byte-identical to `results/final-2026-11-28/`. That folder is left as generated, so it still contains the removed rows and macros.

## D69 (2026-12-02): Airline rerun at step cap 88 (seeds 4–6), re-scored at 44; own A2 exclusions (PREREG A5)

- **PREREG and the freeze said:** every episode runs at the budgets file's step cap (44); PREREG ends at amendment A4, and `docs/PROTOCOL-FREEZE.md` allows no new amendment unless the authors decide otherwise in a dated DEVIATIONS entry. This entry is that record.
- **Done (user decision 2026-12-02), recorded as PREREG amendment A5** ([`analysis/study/PREREG-A5-DRAFT.md`](../analysis/study/PREREG-A5-DRAFT.md), registered at `3b5a3ca8` before any seed-4–6 job; the "DRAFT" filename is kept):
  - **Run.** `manifests/airline-cap88-qwen3.5-9b.json`: the core manifest with `max_steps` 88, airline only (26 tasks), seeds 4, 5, 6; 1,014 episodes. Two `ghx4-interactive` jobs on DeltaAI GH200 (3715794 and 3742080, code `73bb326f`), both with `SEEDS="4 5 6"` (`slurm/sweep.sbatch` now takes several seeds per submission). Output: `results/2026-12-04-airline-cap88-qwen3.5-9b/`.
  - **Cap-44 view.** `max_steps` is read only by τ²'s stop check, so each transcript up to step 44 is what a cap-44 run would have produced. `run_eval --max-steps 44` (`harness/evaluation/truncate.py`) re-scores every episode as τ² would have ended it at 44, into `eval-cap44/`; checked against τ²'s orchestrator in `tests/test_truncate.py` and on saved runs by `scripts/check_truncate.py`.
  - **Analysis.** `analysis/study/cap_compare.py` computes the A5 decision rule (recovery fraction G with a late-write guard; four outcomes) and the consistency check against seeds 1–3; `analysis/study/a5_sim.py` gives the rule's simulated operating characteristics. Output: the run folder's `cap-compare/`.
  - **Exclusions.** PREREG §11 rules unchanged. Rule A2, run by the same generator (`analysis.study.first_turn`), excludes 2 blocks: seed 5, airline tasks 18 and 21 (26 episodes). They are written to `analysis/study/exclusions-cap88.json`, so the registered `exclusions.json` does not change. No U14 block.
- **Sources outside this repository (note added 2026-12-15).** The registered A5 text cites `docs/CRITIQUE.md` and `results/cap-curve-2026-11-29`. Both are on the team's development branch, not in this submission; A5 restates the figures it uses from them. The A5 text itself is unchanged since registration.
- **Why:** in seeds 1–3 much of the airline compaction loss sits in episodes that end at the 44-step cap; A5 asks whether twice the steps win that loss back. A5's purpose section gives the full reasoning.
- **Effect on results:** none on any registered hypothesis, verdict, threshold, exclusion, bootstrap seed or replicate count. `hypotheses.json` and the seed-1–3 `eval/` folders are unchanged: `run_eval` without `--max-steps` behaves as before. The A5 result is a separate, within-run result for seeds 4–6 and is not pooled with seeds 1–3.
