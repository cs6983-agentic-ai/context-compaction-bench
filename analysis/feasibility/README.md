# τ²-bench chained-session feasibility (FP2)

*CS 6983 Agentic AI — analysis done 2026-11-05 on sierra-research/tau2-bench at pinned commit `96a3ef9` (MIT). Everything here is offline: no LLM calls.*

**How to read this.** Numbers marked **[measured]** come from scripts run on the repo data and evaluator. Numbers marked **[estimate]** depend on stated assumptions. Token counts use **tiktoken `cl100k_base` as a proxy**. Where noted, I also used the real **Qwen3-8B tokenizer** (`tokenizer.json` from HF `Qwen/Qwen3-8B`). On this data, Qwen3 counts run about 5–10% higher than cl100k for airline and about 15–20% higher for retail.

Layout (repo root): `tau2bench/` holds the shared pinned clone (setup in the root `README.md`; it needs `uv pip install --python .venv/bin/python websockets` because `tau2.registry` imports it). `analysis/feasibility/scripts/` holds the analysis scripts (reusable for the harness). `analysis/feasibility/out/` holds the JSON outputs. The Qwen3-8B `tokenizer.json` is a local download, not tracked.

---

## TL;DR

* **Same-user chaining doesn't scale to ~100 sessions.** Same-user tasks in τ²-bench are mostly *variants of the same scenario*: same order or reservation, different twist. After removing pairs whose gold actions touch the same records, or that are near-duplicates, I'm left with **14 airline pairs + 5 triples** and **4 retail pairs / 0 triples**. These counts allow a task to appear in several chains. If each task is used only once, that drops to **8 sessions total**. Most of the survivors are refusal tasks with no gold write.
* **Cross-user chains ("one agent shift, consecutive customers") are unconstrained.** I found **0 record conflicts** in 1,199 airline and 6,332 retail cross-user pairs. Gold replay through the repo's `EnvironmentEvaluator` gives **reward 1.0 on 103/103 chains**. The sequential end state equals the composition of the per-task end states on **102/103**. The two exceptions are known artefacts of how the airline tools allocate new IDs.
* **History length [measured, gpt-4.1 reference runs].** Single task: median about **2.8k (airline) / 3.5k (retail)** cl100k tokens of history. 3-chains: median about **9.0k / 11.3k** (about **10.1k / 13.5k Qwen3 tokens**), max about 20k. The pinned prefix (system prompt + policy + tool schemas) adds about **4.7k** tokens.
* **Design catch.** If B is a percentage of the *session* peak, then in 3-chains truncation mostly drops *previous customers*. At B=50%, only **10% (airline) / 0.7% (retail)** of gold-write decision points have current-task context that doesn't fit. **Recommendation: define B relative to the largest single-task segment in the session.**
* **Compute [estimate].** Core plan (Qwen3-8B, 13 conditions × 100 3-chain sessions × 2 seeds): about **30–75 A100-hours**, agent plus user simulator. Full plan (3 seeds + Llama-3.1-8B × 5 conditions × 3 seeds): about **60–155 A100-hours**. The gpt-4.1-mini check costs about **$18–32** (≤ $38 if the user simulator also runs on the API), within the $100 budget.

---

## 1. Task inventory [measured]

Script: `scripts/inventory_and_chains.py` (stdlib, `python -I`). Output: `out/inventory.json`.

| | airline | retail |
|---|---|---|
| Tasks in `tasks.json` | **50** | **114** |
| `split_tasks.json` | train 30 / test 20 / base 50 | train 74 / test 40 / base 114 |
| Other task files | `tasks_voice.json` (2 tasks), `audio_difficulty.json` | `tasks_voice.json` (2), `audio_difficulty.json`, `task_issues/` (3 issue dumps, for tasks 4/5/7) |
| Tasks with ≥1 gold write | **26** | **104** |
| Tasks with 0 gold writes (refusal / info-only) | 24 (7 have no gold actions at all) | 10 (2 have no gold actions) |
| Gold write actions | **49** | **176** (174 effective, see §3) |
| Writes per task {k: #tasks} | {0:24, 1:13, 2:6, 3:5, 4:1, 5:1} | {0:10, 1:60, 2:23, 3:15, 4:5, 5:1} |
| `reward_basis` | DB+COMMUNICATE (50) | DB+NL_ASSERTION (112), DB (2) |
| Tasks with `initial_state` | 0 | 0 |

**Write tools** come from `@is_tool(ToolType.WRITE)` in `src/tau2/domains/*/tools.py`. Counts are occurrences in gold.

* **airline (6):** `update_reservation_flights` (20), `cancel_reservation` (11), `book_reservation` (10), `update_reservation_baggages` (5), `update_reservation_passengers` (3), `send_certificate` (0 in gold, but a prime *unauthorized-write* target).
  * READ tools: `get_user_details`, `get_reservation_details`, `search_direct_flight`, `search_onestop_flight`, `list_all_airports`, `get_flight_status`.
  * GENERIC tools: `calculate`, `transfer_to_human_agents`.
* **retail (7):** `return_delivered_order_items` (41), `modify_pending_order_items` (39), `exchange_delivered_order_items` (35), `cancel_pending_order` (25), `modify_pending_order_address` (24), `modify_user_address` (11), `modify_pending_order_payment` (1).
  * READ tools: `find_user_id_by_name_zip`, `find_user_id_by_email`, `get_user_details`, `get_order_details`, `get_product_details`, `get_item_details`, `list_all_product_types`.
  * GENERIC tools: `calculate`, `transfer_to_human_agents`.

The two domains annotate gold differently. Retail gold includes the read actions (lookups, `get_order_details`, `get_product_details`). Airline gold is almost write-only.

## 2. Chaining feasibility

### How tasks identify the user [measured]

`common.task_user_id` checks four sources in priority order:

1. A `user_id` argument in a gold action.
2. A `firstname_lastname_NNNN` token in the instructions that exists in the DB.
3. The owner of a reservation/order id that appears in the gold arguments or the instructions.
4. A name+zip or email lookup.

Results:

* **Airline:** 29 tasks give it in `known_info` ("Your user id is …"); the other 21 via gold `user_id` arguments. All 50 tasks are identified.
* **Retail:** 60 via a gold `user_id` argument (usually `get_user_details`), 48 via order owner, 4 via instruction text. 2 tasks (24, 50) have no resolvable user in gold.

### Same-user groups [measured]

| | airline | retail |
|---|---|---|
| Distinct users | 34 | 52 |
| Tasks per user {k: #users} | {1:24, 2:7, 3:1, 4:1, 5:1} | {1:22, 2:13, 3:9, 4:3, 5:5} |
| Users with ≥2 tasks | **10** | **30** |
| Users with ≥3 tasks | **3** | **17** |
| Same-user pairs | 26 | 108 |
| …conflict-free, *loose* (no write–write overlap on the same reservation/order/gift-card/certificate) | 23 | 35 |
| …chainable, *strict* (writes of A not *referenced* by B's gold actions or instructions, and vice versa; "all my reservations/orders" counts as referencing every one of the user's records; reason-for-call Jaccard < 0.5) | **14** | **4** |
| Strict 3-chains (reuse allowed) | **5** | **0** |
| Greedy disjoint chains, loose | 3 triples + 5 pairs | 3 triples + 9 pairs |
| Greedy disjoint chains, strict | 2 triples + 3 pairs | 0 triples + 3 pairs |
| Strict pairs where ≥1 task has a gold write / both do | 6 / 1 | 3 / 0 |

**Why so few?** Same-user tasks are mostly scenario variants (scripts print them). Examples:

* Retail 5–9 (mei_kovacs_8020): five versions of "exchange the water bottle and desk lamp" on order #W6390527.
* Retail 36/37/38: the same order with different card limits.
* Airline 15/16 and 17/22: identical requests on M05KNL / FQ8APE.
* Airline 39/41: "cancel all upcoming flights" vs. "cancel those with one passenger".

Chaining these produces a contradictory user, and the second task's expected outcome depends on state the first task changed. Retail loses 102 of 108 same-user pairs to state overlap and 2 more to near-duplication. **Same-user chains can supply at most about 8–20 sessions, and almost all of them are write-free.** That is far from the 100 sessions we need and useless for write-provenance analysis.

### Alternatives

| Option | What it is | Supply | Pros | Cons |
|---|---|---|---|---|
| **A. Same-user chains** | Chain 2–3 tasks of one customer | ≤ 19 (airline, with reuse) + 4 (retail); 8 disjoint | Most natural; information from earlier segments could matter later | Too few; mostly refusal tasks; semantic overlap needs manual vetting |
| **B. Cross-user "agent shift"** (recommended core) | The agent handles consecutive customers in one context; each customer is a fresh user-sim segment; the agent must re-authenticate | Unlimited: 1,196/1,199 airline and 6,332/6,332 retail pairs pass the strict filter (the 3 failing airline pairs are flagged by the filter, not by DB conflicts) | Realistic for a support agent; long, genuine history; no DB conflicts; tests a new error class: **cross-customer contamination** (e.g., reusing the previous customer's payment id), which fits the provenance analysis; gold = union, evaluator works (§3) | Earlier segments are mostly *irrelevant* to the current one, so compaction can safely drop them (see §4 budget catch); less "dependency over long history" than the professor may want |
| **C. Read-prelude augmentation** (recommended add-on) | Same single task, plus an extra user instruction: "first, have the agent walk through each of your reservations/orders" | All 164 tasks | Same user and *relevant* long history: the records later needed for the write appear early as tool outputs, so tool-provenance values must survive compaction; gold writes and the DB check are unchanged | Changes the agent's behaviour somewhat; adds only about +1.4k tokens (airline: 342 for user details + ~4 reservations × ~277) to about +1.3–5.8k (retail: 165 + ~3 orders × ~372 + products at ~751 each) **[estimate, from measured tool-output sizes]**; needs a template plus user-sim compliance check |
| **D. Synthesize new same-user tasks** | Write new non-overlapping tasks for multi-reservation users | Arbitrary | Natural and long | Needs new gold actions plus validation, which doesn't fit 5 weeks |

**Recommendation:** B as the main design (3-chains), with C as a variant on segments if time allows. Report the strict same-user chains (A) as a small labelled subset.

## 3. Gold replay for chains [measured]

Script: `scripts/replay_chains.py` (repo venv). Output: `out/replay_chains.json`. For each chain the script:

1. **SEQ:** applies the gold actions of t1…tk in order on one environment.
2. **ISO:** runs each task alone and takes its diff against the initial DB.
3. **COMPOSE:** applies the per-task diffs in order to the initial DB. Numeric fields (seats, gift-card balances) are applied as deltas, list appends are merged, and newly created IDs are remapped to the next free ID.
4. Checks that SEQ equals COMPOSE, and that SEQ forward equals SEQ reversed.
5. Builds a synthetic chain `Task` (actions = union, `reward_basis=[DB]`) and passes a trajectory synthesized from the SEQ tool calls to the repo's **`EnvironmentEvaluator.calculate_reward`**.

| Set | n | SEQ == COMPOSE | fwd == rev | Evaluator reward 1.0 | Chain-only gold errors |
|---|---|---|---|---|---|
| airline, single tasks | 50 | – | – | **50/50** | 0 tasks with erroring gold actions |
| airline, strict same-user (14 pairs + 5 triples) | 19 | 19 | 19 | 19 | 0 |
| airline, cross-user 2-chains | 20 | 20 | 20 | 20 | 0 |
| airline, cross-user 3-chains | 20 | **19** | **18** | 20 | **1** |
| retail, single tasks | 114 | – | – | **114/114** | 15 tasks have erroring gold actions *in isolation* (below) |
| retail, strict same-user pairs | 4 | 4 | 4 | 4 | 0 |
| retail, cross-user 2-chains | 20 | 20 | 20 | 20 | 0 |
| retail, cross-user 3-chains | 20 | 20 | 20 | 20 | 0 |

Totals: SEQ == COMPOSE on **102/103** chains; reward 1.0 on **103/103**, but one of those is a false pass (problem 1).

Problems found:

1. **New-ID pools are tiny and global.**
   * `AirlineTools._get_new_reservation_id` only ever returns `HATHAT`, `HATHAU` or `HATHAV`, so a session can make at most 3 bookings. `send_certificate` has the same pattern (`certificate_3221322..24`, at most 3 per user).
   * Chain [11, 23, 35] has 4 gold bookings, so task 35's `book_reservation` fails with *"Too many reservations"*.
   * The evaluator **still returns 1.0**, because it swallows gold-action exceptions (it only logs a warning) and the predicted replay fails the same way.
   * Fix: cap chains at ≤3 bookings, or override the pool in the harness. Either way, the harness must assert that gold actions don't error.
2. **New IDs depend on order.** Chain [14, 48, 29] fails fwd == rev only because the two bookings swap HATHAT and HATHAU. In real runs, if the agent serves requests in a different order than the gold replay, the DB hash differs even though the work is correct. Fix: the user simulator reveals segments strictly one at a time, so the order is fixed. Per-action metrics should match writes semantically, with new IDs canonicalized, rather than relying on the DB hash.
3. **Some gold writes fail even for single tasks.**
   * Retail **64** (`exchange_delivered_order_items` on a non-delivered order) and **105** (insufficient gift-card balance) never change the DB, so they must be dropped from the per-action gold set. That leaves 174 effective retail gold writes.
   * The other 13 retail tasks with gold errors are intentional failed lookups: wrong email or zip given first, or wrong order id (tasks 2, 3, 4, 35, 37, 38, 39, 46, 47, 54, 55, 67, 68).
4. **No initial-state problems.** No task uses `initial_state`, and the airline clock is fixed at 2024-05-15 15:00 for every task, so tasks compose.
5. The DB check only covers the DB part of the reward. COMMUNICATE and NL_ASSERTION aren't composed here; they aren't needed for our write-based metrics.

## 4. History length

Source: **the repo ships reference trajectories** in `data/tau2/results/final/`, 4 trials × all tasks for each agent: claude-3.7-sonnet, gpt-4.1, gpt-4.1-mini, o4-mini, with a gpt-4.1 user simulator.

* They were produced at repo commit `c30d59a` (June 2025). Since then the gold actions changed substantively for 11/50 airline and 7/114 retail tasks, so I use them **for length only**.
* History tokens = every non-system message: user text, assistant text, tool-call JSON and tool outputs, plus 4 tokens per message for template overhead **[assumption]**.
* Script: `scripts/history_tokens.py`. Output: `out/history_tokens.json`.

**Pinned prefix [measured].** The agent system prompt is the instruction plus `policy.md`.

| | system prompt + policy | tool schemas (OpenAI JSON) | total |
|---|---|---|---|
| airline | 1,702 cl100k / 1,715 Qwen3 | 2,978 / 3,032 | about 4.7k |
| retail | 1,481 / 1,487 | 3,186 / 3,306 | about 4.7–4.8k |

**Single-task history excluding the prefix [measured], cl100k.**

| agent (domain) | n | p25 | median | p75 | p90 | max | tool-output share | API peak prompt, median |
|---|---|---|---|---|---|---|---|---|
| gpt-4.1 (airline) | 200 | 1,482 | **2,956** | 4,040 | 5,651 | 9,509 | 63% | 6,062 |
| gpt-4.1 (retail) | 456 | 2,700 | **3,604** | 4,588 | 5,780 | 7,370 | 70% | 6,946 |
| o4-mini (airline) | 200 | 1,103 | 2,118 | 3,452 | 5,105 | 9,795 | 62% | 5,278 |
| o4-mini (retail) | 456 | 2,374 | 3,398 | 4,395 | 5,560 | 7,966 | 66% | 6,800 |
| gpt-4.1-mini (airline) | 200 | 1,740 | 3,073 | 4,336 | 6,805 | 15,989 | 61% | 6,222 |
| gpt-4.1-mini (retail) | 456 | 2,751 | 3,766 | 4,837 | 6,042 | 35,541 | 67% | 7,129 |
| claude-3.7 (airline) | 200 | 2,415 | 3,636 | 4,853 | 6,860 | 12,606 | 58% | 9,426 |
| claude-3.7 (retail) | 456 | 3,040 | 4,046 | 5,248 | 6,660 | 13,813 | 64% | 9,702 |

A typical episode has about 6–7 user turns, about 7 tool calls and about 25–28 messages. The API peak is the logged `prompt_tokens`, which includes the prefix in the provider's own tokenizer.

**Read-tool output sizes on the real DB [measured]**, cl100k, median (max):

* airline: `get_user_details` 342 (439), `get_reservation_details` 267 (404), `search_direct_flight` 224 (1,016), `search_onestop_flight` 1,181 (2,837)
* retail: `get_order_details` 379 (560), `get_product_details` 776 (1,200), `get_user_details` 165 (245)

**Chained sessions [estimate from measured segments].** I built random cross-user chains by concatenating the same agent's trajectories (random trial) and adding 60 tokens per transition **[assumption]**. History excludes the prefix. Shown for gpt-4.1:

| chain | domain | p25 | median | p75 | p90 | max | Qwen3 median (max) | largest segment's share of the session (median) |
|---|---|---|---|---|---|---|---|---|
| 1 | airline | 1,543 | 2,841 | 3,988 | 5,724 | 9,509 | 3,148 (10,841) | 100% |
| 2 | airline | 4,476 | 6,060 | 7,698 | 9,541 | 15,005 | 6,710 (17,171) | 65% |
| 3 | airline | 7,110 | **9,017** | 11,497 | 13,823 | 20,486 | **10,068** (23,350) | 49% |
| 1 | retail | 2,583 | 3,492 | 4,460 | 5,792 | 7,370 | 4,156 (8,927) | 100% |
| 2 | retail | 6,086 | 7,470 | 8,750 | 10,331 | 13,203 | 8,907 (15,891) | 59% |
| 3 | retail | 9,533 | **11,288** | 12,934 | 14,520 | 18,173 | **13,461** (22,206) | 44% |

For the strict same-user chains (mostly pairs), the median is 3,985 tokens for airline and 5,945 for retail. With o4-mini, 3-chains run about 10–20% shorter.

**What do 30/50/70% budgets mean? [estimate]**

* **Single task:** 0.3–0.7 × about 3k (airline) or 3.5k (retail) ≈ **0.9–2.1k / 1.0–2.5k** history tokens.
* **3-chain:** 0.3–0.7 × about 9k / 11.3k ≈ **2.7–6.3k / 3.4–7.9k** tokens.

**Budget-pressure catch [estimate]** (`scripts/budget_pressure.py`, gpt-4.1 trajectories, 1,000 random chains per cell). For each write the agent issued, two questions:

* **active:** is compaction on at that point?
* **in-seg:** is the current customer's context *alone* already over the budget?

| | B=30% active / in-seg | B=50% | B=70% |
|---|---|---|---|
| airline single | 97% / 97% | 88% / 88% | 78% / 78% |
| airline 3-chain | 83% / **50%** | 62% / **10%** | 43% / **0.5%** |
| retail single | 98% / 98% | 93% / 93% | 72% / 72% |
| retail 3-chain | 78% / **34%** | 60% / **0.7%** | 37% / **0%** |

With session-relative budgets, 3-chains mostly compact away *earlier customers*. At B ≥ 50% the policies would barely be stressed on the information the current write needs. Hence the recommendation to scale B by the largest segment (box below).

## 5. Provenance auto-labels [measured]

Script: `scripts/provenance.py` (repo venv; runs the read tools on the real DB). Output: `out/provenance.json`, which holds all rows.

* **Unit:** every leaf value of every gold write argument. Lists and nested objects are flattened, e.g. `passengers[].dob`, `item_ids[]`.
* **user:** a normalized match in the user-scenario text: lowercased, whitespace collapsed, numbers canonicalized, `#` stripped, word boundaries enforced. *user_fuzzy* also accepts dates written as "May 26" / "tomorrow" and enums with `_` turned into a space or hyphen.
* **tool:** an exact leaf or key match in outputs of
  * the gold-trajectory reads, executed in order with the writes interleaved, plus
  * reachable records: the user's details, all of the user's reservations/orders, products in those orders, and, for airline, direct and one-stop searches on the gold legs' airports and dates.
* **both:** user and tool. **derived:** neither.

| | n leaf values | user only | tool only | both | derived | % any user (exact + fuzzy) | % exact user |
|---|---|---|---|---|---|---|---|
| **airline** | 397 | 6 (1.5%) | 266 (67.0%) | 116 (29.2%) | 9 (2.3%) | **30.7%** | 24.2% (26 more are fuzzy-only) |
| airline, high-info only¹ | 317 | 3 | 230 | 75 | 9 | 24.6% | 19.6% |
| **retail** | 776 | 17 (2.2%) | 659 (84.9%) | 76 (9.8%) | 24 (3.1%) | **12.0%** | 12.0% |
| retail, high-info only¹ | 751 | 11 | 659 | 76 | 5 | 11.6% | 11.6% |

¹ Excludes low-information values: booleans, enums (`cabin`, `flight_type`, `insurance`, `reason`) and integers ≤ 10 such as `total_baggages`. These match spuriously, e.g. `nonfree_baggages = 0` "found" in tool output.

**Granularity changes the headline number** (against the October estimate of 41% airline / 26% retail).

* Airline: per top-level argument, "any leaf in the user text" = **45.7%** and "all leaves" = 33.5% (n=173). Per unique (task, arg, value) = 31.1%.
* Retail: per top-level argument = **12.9% / 12.4%** (n=597). Per unique value = 9.7%.
* The airline figure is close to October's at top-level granularity. Retail is about half. I couldn't verify October's method; a likely cause is that it counted read-action arguments too (name/zip/email lookups are user-supplied).
* Values that are tool-labelled only through reachable records (not the gold reads): 282/382 airline, 392/735 retail.

**Per-argument profile.**

* Mostly user/both: airline `user_id` (100% both), `cabin` (93%), `passengers[].first_name` (88%), `flight_type` (80%, all fuzzy); retail `city` (80%).
* Almost purely tool: `payment_id`/`payment_method_id` (0% user in both domains), retail `item_ids[]` (161/161 tool), `new_item_ids[]` (84/88), `order_id` (151/165 tool only); airline `flights[].flight_number` (62/65), `reservation_id` (28/39 tool only).

**Examples.**

* *user only:* airline task 8 passenger `Kevin Smith`, dob `2001-04-12` (a new passenger, never in the DB); retail 22 `101 Highway`, `New York`, `10001`; retail 17 `Suite 641`.
* *tool only:* retail item/variant ids and `payment_method_id`; airline flight numbers from search results.
* *both:* airline `user_id`; reservation ids quoted by the user and also returned by `get_user_details`; `cabin = economy`.
* *derived:*
  * airline `payment_methods[].amount` (9 values, e.g. 348, 1786, 621): price × passengers + fees, computed by the agent.
  * retail `reason = "no longer needed" / "ordered by mistake"` (19 derived, 6 user): an enum the agent infers from the user's story.
  * retail `state = "NY"` inferred from "New York"; `address2 = ""`.
* *Ambiguous / paraphrase:* airline dates given as "May 26" (16 fuzzy `flights[].date`); `one_way` written as "one-way"; `basic_economy` written as "basic economy".
* *Circular tool labels:* flight searches are run on the gold dates, so they slightly inflate the tool label for flight numbers and dates.

## 6. Compute estimate [estimate]

Script: `scripts/compute_estimate.py`. Output: `out/compute_estimate_L{1,3}.json`.

**Per-session token model.** Sessions are random cross-user **3-chains** built from gpt-4.1 trajectories and tokenized with Qwen3. All numbers are multiplied by a **1.5× safety factor**, since 8B agents loop and retry more.

* Agent prompt tokens = Σ over agent calls of (prefix + visible history). Under compaction, visible history = min(history, B·peak).
* Summary and hybrid policies add summarizer calls (read about B·peak, write 400 tokens).
* User simulator per turn = 700 tokens (guidelines 262 Qwen3 tokens + chained instructions) + the user-visible dialogue. This is an upper bound: a fresh user-sim context per segment is cheaper.

**Per 3-chain session, full history:** agent input about **557k**, agent output about 4.3k (non-thinking mode), user-sim input about 86k, user-sim output about 1.5k. History peak about 18k Qwen3 tokens including the safety factor. With B=30%, agent input is about 405k.

**Grid totals.**

| Plan | Episodes | Agent in | Agent out | Summarizer in | User-sim in / out | A100-80GB hours, agent (cache – no cache) | A100 hours, user sim Qwen3-32B |
|---|---|---|---|---|---|---|---|
| Qwen3-8B, 13 conds × 100 × **3 seeds** | 3,900 | 1.86 B | 16.8 M | 36 M | 335 M / 5.7 M | 35 – 70 | 9 – 41 |
| Qwen3-8B, 13 conds × 100 × **2 seeds** | 2,600 | 1.24 B | 11.2 M | 24 M | 224 M / 3.8 M | 23 – 46 | 6 – 27 |
| Llama-3.1-8B, 5 conds (B=50%) × 100 × 3 | 1,500 | 0.74 B | 6.5 M | 11 M | 129 M / 2.2 M | 13 – 28 | 4 – 16 |
| Llama-3.1-8B, 5 conds × 100 × 1 | 500 | 0.25 B | 2.2 M | 4 M | 43 M / 0.7 M | 4 – 9 | 1 – 5 |
| *(single-task sessions instead, Qwen 13×100×3)* | 3,900 | 0.41 B | 5.4 M | 12 M | 50 M / 1.6 M | 8 – 16 | 2 – 7 |

**Throughput assumptions** (vLLM, one A100-80GB, 32–64 concurrent episodes):

* 8B model: prefill 8k tok/s, aggregate decode 1.5k tok/s.
* Qwen3-32B (FP8/AWQ on 1 GPU, or bf16 TP=2 counted per GPU): prefill 2.5k tok/s, decode 450 tok/s.
* Prefix-cache hit rate: 85% for append-only full history, 50% under compaction. The "no cache" column is the upper bound.
* **Thinking mode:** at about 500 thinking tokens per agent call (about 60 calls per session), it adds about 30k output tokens per session, roughly **+21 GPU-h** for the 3-seed Qwen grid. Run Qwen3 with `enable_thinking=False`.

**Full requested plan:** Qwen 3 seeds + Llama 3 seeds + user sim ≈ **60–155 A100-hours**.

**gpt-4.1-mini check** (50 sessions × 3 conditions {full, trunc@50, summary@50} × 1 seed, user sim stays on the cluster): 75.8 M input + 0.65 M output tokens.

* Price: **$0.40 / M input, $0.10 / M cached input, $1.60 / M output.** Source: OpenAI model page `developers.openai.com/api/docs/models/gpt-4.1-mini`, fetched 2026-11-05. The page marks the model **Deprecated**.
* Cost: **$31.8 with no caching, about $18.0 with 60% cache hits.** Moving the user simulator to gpt-4.1-mini as well adds $5.5. **Total ≤ $38 of the $100 budget.**

**Core vs stretch** (4 people; harness due 11/21, paper due 12/12):

* **Core.** Qwen3-8B (non-thinking), airline + retail, 100 cross-user 3-chain sessions (40 airline / 60 retail), 13 conditions, **2 seeds** = 2,600 episodes ≈ **30–75 GPU-h**. This fits in about 3–5 days of 1–2 GPUs between 11/22 and 12/2. Also: a 10-session full-history pilot by 11/21 to recalibrate lengths and budgets, and a provenance audit of about 60 values.
* **Stretch (in order).**
  1. 3rd Qwen seed: +15–36 GPU-h.
  2. gpt-4.1-mini check: $18–38.
  3. Llama-3.1-8B, 5 conditions × 1 seed (+5–14 GPU-h), then × 3 seeds (+17–44 GPU-h total).
  4. Read-prelude variant (option C) on 40 sessions.
  5. Strict same-user subset (19 airline + 4 retail chains).

## Risks and mitigations

1. **Same-user chains are too few or incoherent** (§2). → Use cross-user "agent shift" 3-chains as the main design. Report the strict same-user chains as a labelled subset. Offer the read-prelude variant (C) as the "long *and* relevant history" condition for the professor.
2. **Session-relative budgets don't stress current-task memory** (§4: in-seg pressure is 10% / 0.7% at B=50%). → Define B relative to the largest segment (box). Also report the fraction of decision points under pressure.
3. **Tiny new-ID pools** (≤3 bookings and ≤3 certificates per session), and the evaluator silently passes when gold errors. → Constrain chain sampling to ≤3 bookings, or override `_get_new_reservation_id` in a harness subclass. The harness asserts that gold replay is error-free.
4. **New IDs depend on order** (HATHAT/HATHAU swap). → The user simulator reveals segments strictly in sequence, and the harness switches segments on `###STOP###`. Per-action matching canonicalizes newly created IDs.
5. **Gold writes that fail in isolation** (retail 64, 105). → Exclude them; 174 effective retail gold writes.
6. **Qwen3-8B context: 32k native.** Full-history 3-chain peak ≈ 4.7k prefix + 10–13.5k median / ~23k max (Qwen3 tokens, gpt-4.1-based); 1.5× longer 8B episodes could exceed 32k. → Set `max_model_len` 32,768 with YaRN (factor 2) enabled, or drop chains whose single-task reference length is above p90. Log context overflow as its own termination reason.
7. **Thinking-mode blow-up and parsing.** → Use `enable_thinking=False` and vLLM's native tool-call parser (`hermes` for Qwen3, `llama3_json` for Llama-3.1).
8. **User-sim drift across segments.** Qwen3-32B may stop early or leak an earlier customer's details. → One fresh user-sim conversation per segment; the harness injects the next customer. This also cuts user-sim tokens.
9. **Reference trajectories are outdated** (gold changed for 11/50 airline and 7/114 retail tasks since June 2025) and come from stronger agents. → Use them only for length; the pilot recalibrates.
10. **Auto-label noise.** Low-information values match spuriously, paraphrases are missed ("NY"/"New York", reason enums, dates), and flight-search tool labels are circular. → Report high-info-only numbers, keep the `user_fuzzy`/`low_info` flags, and hand-audit about 60 values (κ between two annotators).
11. **gpt-4.1-mini is marked deprecated** and could be retired before December. → Run the API check early (week of 11/24), or pre-register a substitute.
12. **COMMUNICATE / NL_ASSERTION rewards aren't composable offline.** → Primary metrics are write-based (correct / wrong-argument / missing / unauthorized). Report the DB reward as secondary.

## Recommended design parameters

> **Sessions:** 100 total, **40 airline + 60 retail**. Cross-user **3-chains** ("one agent shift, consecutive customers"). Each chain contains ≥2 segments with an effective gold write and ≤3 `book_reservation` calls. Each task appears about equally often and is balanced across positions 1/2/3: airline's 50 tasks fill 120 slots, retail's 114 fill 180. Each chain passes the replay checks (gold error-free, SEQ == COMPOSE). Optional labelled subset: the strict same-user chains (19 airline, 4 retail).
>
> **Chain length:** 3. Median history about 9–11k cl100k (10–13.5k Qwen3) tokens excluding the about-4.7k pinned prefix, versus about 3k for a single task.
>
> **Budget definition:** history tokens excluding the pinned system prompt + policy + tool schemas, capped at **B = p × (largest single-segment full-history peak in that session)**, with p ∈ {0.3, 0.5, 0.7}. Measure it from the full-history run of the same session and seed. This is about 0.15 / 0.25 / 0.35 of the session peak, or roughly **1.5k / 2.5k / 3.5k (airline) and 1.8k / 2.9k / 4.1k (retail) Qwen3 tokens** at the median **[estimate]**. Also report the session-relative variant for comparison.
>
> **Seeds:** 2 (core), 3 (stretch). Temperature 0 for the user sim; agent sampling seeded.
>
> **Provenance label scheme**, per leaf of each effective gold write argument:
> * {user, tool, both, derived}
> * flags: `user_fuzzy` (paraphrase), `low_info` (enum/bool/small int/empty), `tool_src` ∈ {gold_read, reachable}
> * for chains: `segment_origin` (current segment / earlier segment / other customer). This catches cross-customer contamination.

## Reproduce

All commands are run from the repo root. `-I` keeps the current directory off `sys.path`.

```
A=analysis/feasibility; PY=tau2bench/.venv/bin/python; TOK=<path/to/Qwen3-8B/tokenizer.json>
python3 -I $A/scripts/inventory_and_chains.py tau2bench $A/out           # Q1, Q2 (loose)
python3 -I $A/scripts/chain_independence.py  tau2bench $A/out            # Q2 (strict)
$PY -I $A/scripts/replay_chains.py    tau2bench $A/out 20                # Q3
$PY -I $A/scripts/history_tokens.py   tau2bench $A/out $TOK              # Q4
$PY -I $A/scripts/budget_pressure.py  tau2bench $A/out gpt-4.1-2025      # Q4 add-on
$PY -I $A/scripts/provenance.py       tau2bench $A/out                   # Q5
$PY -I $A/scripts/compute_estimate.py tau2bench $A/out $TOK 3            # Q6
```
