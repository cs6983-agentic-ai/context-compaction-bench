## 2 Method

We run a counterfactual architecture evaluation. The agent, model, tools, user simulator and tasks are fixed, and only the policy that compacts the agent's history varies. Following feedback on FP1, the design now:
- obtains long, task-relevant histories by preloading each customer's account into the agent's context at session start;
- fixes each task's compaction trigger in advance, so that compaction fires once the customer has stated the request, and sweeps how much history each compaction keeps (three levels, reported as fractions and in absolute tokens);
- separates missing writes from wrong-argument writes, and counts missing writes as errors in the primary analysis;
- adds a "both" provenance category with automatic labels validated by hand, and labels provenance per episode from what the simulated customer actually said.

Numbers marked as measured come from our offline analysis of τ²-bench at the pinned commit, which used no LLM calls. Unless marked cl100k, token counts are Qwen3-tokenizer estimates: cl100k counts scaled by measured ratios of about 1.12 (airline) and 1.20 (retail) on reference trajectories and an estimated 1.25 on retail preloads, which are digit-heavy. All budgets are recomputed with the agent's own tokenizer before the sweep.

### 2.1 Research questions and hypotheses

- **RQ1 (policy × kept fraction).** Do truncation, observation masking, LLM summarization and a mask-and-summarize hybrid differ in gold-write accuracy and task success under the same trigger budget, and does their ranking change as each compaction keeps less? **H1a:** at r = 0.5, summarization does not beat masking on gold-write accuracy by more than 10 pp (supported if the upper 95% CI bound of summarization − masking is below 10 pp), while masking uses ≥25% fewer agent tokens per success. It is disconfirmed if summarization's advantage has a 95% CI that excludes 0; any other result is reported as inconclusive. **H1b:** the gap between the best and worst policy is larger at r = 0.3 than at r = 0.7 (supported only if the CI of the difference in gaps excludes 0).
- **RQ2 (provenance).** Does a policy's effect on argument errors depend on whether the value was carried by the dialogue or only by records? Masking keeps every dialogue turn verbatim but hides records; summarization keeps a paraphrase of both. **H2:** a crossover. Masking raises errors on record-only values by ≥10 pp relative to summarization, and summarization raises errors on dialogue values by ≥10 pp relative to masking (disconfirmed if the interaction is <5 pp or both differences share a sign; an interaction between 5 and 10 pp with opposite signs is reported as a partial crossover).
- **RQ3 (failure and recovery).** Do policies fail, and recover, differently? **H3a:** truncation and summarization each produce a larger share of *missing* writes than masking, because they remove or paraphrase the request itself (supported if both differences have 95% CIs above 0). **H3b:** summarization produces the highest rate of same-customer confusion, because a summary of several similar records blurs which value belongs to which (supported if its rate exceeds every other policy's with CIs above 0). We expect masking's losses to appear mainly as re-lookups and as wrong-argument errors on record-only values, and report this descriptively.
- **RQ4 (cost).** Which policy has the lowest tokens per successful episode? **H4:** the hybrid's gold-write accuracy is within 10 pp of the best single policy's (upper CI bound of the shortfall below 10 pp), at ≥10% fewer agent tokens per success than that policy. It is disconfirmed if the hybrid trails by more than 10 pp with a CI excluding 0, or costs more per success than masking.

### 2.2 Environment and preloaded episodes

We use τ²-bench (Barres et al., 2025) at commit `96a3ef9`, airline and retail domains.
- **Airline:** 50 tasks; 26 contain a gold write (49 writes using 5 of the domain's 6 write tools).
- **Retail:** 114 tasks; 104 contain a gold write (176 writes over 7 tools). We drop the gold writes of retail tasks 64 and 105, because they fail even under gold replay. Task 64 keeps another gold write, so 103 tasks keep an effective gold write.

Single episodes are short. Excluding the roughly 4.7k-token (cl100k) pinned prompt, the median history is 2.8k cl100k tokens (airline) and 3.5k (retail), measured on the reference trajectories shipped with the repository. Only 11 tasks reach 6k with gpt-4.1, and the telecom domain is no longer (median 2.6k).

FP1 planned to chain several tasks from the same user, but the data rule this out. Same-user tasks are mostly variants of one scenario on the same reservation or order; after removing pairs whose writes touch the same records, only about 8 disjoint sessions remain, and almost none of them contain two writes. We also considered chaining different customers into one agent context and rejected it. Earlier customers are irrelevant to the current one: with a budget of half the session, only 10% (airline) and 0.7% (retail) of write decisions would lose any current-customer context. Production systems also keep one context per conversation, and we found no compaction study that lengthens histories this way.

**Account preload.** Each episode serves one customer, as in an unmodified τ²-bench task, but starts from the context a support console would show when the call opens. A scripted prefix holds the agent's read-only lookups of that customer's records, one tool call per assistant turn, each followed by its output, in a fixed order:
- airline: the user's profile, then every reservation;
- retail: the user's profile, then each order followed by the product details of the products in that order.

The prefix ends with the standard agent greeting and is injected through τ²-bench's native `task.initial_state.message_history`; when the history ends with an assistant message, τ²-bench hands the next turn to the user and adds no greeting of its own. The agent model sees the whole prefix. The user simulator sees only the greeting, because τ²-bench passes it only user turns, assistant text and its own tool results, so its starting view is unchanged and the customer still identifies themself in the live conversation. The prefix holds no identity lookup (retail's `find_user_id_by_*` calls), so authentication remains a live step. The prefix contains no state-changing call, and τ²-bench skips read-only calls when it rebuilds the database for grading, so the database reward is computed as without the preload. Because τ²-bench never re-checks those read outputs, the harness asserts before any run that every preloaded output equals the domain read tool's output on the initial database, and that gold replay with the preload scores 1.0. Preloaded calls are excluded from our action-level analyses.

| Domain | Preload, median / max | Live dialogue, median | Trigger B, median (IQR) | Kept after compaction, r = 0.3 / 0.5 / 0.7 |
|---|---|---|---|---|
| Airline (26 tasks) | 1.8k / 3.7k | 2.3k | 2.4k (2.1–3.2k) | 0.7k / 1.2k / 1.7k |
| Retail (103 tasks) | 10.9k / 19.4k | 1.9k | 11.4k (8.5–13.3k) | 3.4k / 5.7k / 8.0k |

Preload sizes are measured on the initial database (Qwen3-token estimates). Dialogue lengths come from the reference trajectories with preloaded records never re-fetched; B and the kept sizes (r · B) are defined in §2.4 and shown for the median task.

The preload is relevant to the writes. Of the high-information gold-write values, 86% (airline) and 97% (retail) appear in it, and the preloaded copy sits a median of 2.7k (airline) and 6.6k (retail) cl100k tokens before the write. Many values also recur later in the dialogue, for example when the customer quotes an order number, so the long-range dependence is narrower than these distances suggest. Counting the most recent occurrence anywhere in the context, 32% of retail values (220 of the 687 preloaded values traceable in the reference runs) and 13% of airline values (30 of 235) were last visible more than 4k cl100k tokens before the write in an agent that never re-fetches. If the agent re-fetches as often as gpt-4.1 does, the retail share falls to 0.6%. The re-fetch rate therefore decides how much of the study tests memory and how much tests recovery (§2.5, §2.7). The preload also adds realistic distractors: a retail customer's other orders share the schema of the order being changed, and only about 29% of retail preload tokens sit in records that hold a write value. Without the preload, budgets of this size would barely bite: at about 6k tokens, compaction would fire in only 3–8 of 30 retail tasks.

Airline preloads are short, so airline histories stay near 4–5k tokens and its budgets are small. Airline therefore does not test the long-history claim. It contributes a higher share of dialogue-stated values (25% of high-information leaves, against 12% in retail), and we report its budgets in absolute tokens alongside retail's.

**Sampling.** We use all 26 airline tasks with a gold write and all 103 retail tasks with an effective gold write, for 129 episodes per condition and seed. Using every task maximizes the number of task clusters, which limits the precision of every contrast more than seeds do.

### 2.3 Agent, models and context policies

The agent is τ²-bench's function-calling agent, subclassed so that a context manager runs before every LLM call. The subclass sends the model the pinned system messages plus the *compacted* view of the history, while τ²-bench's stored trajectory stays complete, so the environment and grading are unchanged. The system prompt, domain policy and tool schemas are pinned and never compacted. Only the dialogue and tool history, including the preload, are compacted.

The agent runs on **Qwen3.5-9B** (Qwen Team, 2026) in non-thinking mode at temperature 0, with thinking disabled server-side. The user simulator runs on **Qwen3-32B** (Yang et al., 2025) in Qwen's official FP8 release, at temperature 0.7 so that seeds vary its sampling; τ²-bench's default simulator temperature of 0 would make seeds nearly inert. Both models are served with vLLM on one H100 (80 GB) with a 40,960-token window, which needs no RoPE scaling. A one-hour smoke test checks Qwen3.5-9B's tool calling through vLLM before the pilot. If it fails, or if the pilot (§2.8) shows full-history gold-write accuracy below 40%, we switch the agent to Qwen3-14B. The 40% floor leaves room for the 10-pp effects we test.

**Context policies** (five levels). All share one trigger: if the visible history exceeds the task's trigger budget B (§2.4) before a call, the policy compacts it to at most r · B. Each firing is logged as one compaction round. Three rules apply to every level. Tool calls stay paired with their results. The newest tool call and its result are never compacted; if they alone exceed r · B, the target is overshot and the overshoot is logged, which stops the agent from losing the output it just requested. Preloaded messages are treated like any other history.
- **L0 – Full history.** No compaction; this is the reference condition.
- **L1 – Truncation.** Drop the oldest messages.
- **L2 – Observation masking.** Replace the oldest tool results with a one-line placeholder that keeps the tool name and arguments, e.g. `[output hidden: get_order_details(order_id="#W2378156")]`. IDs passed as arguments therefore stay visible. User and assistant turns stay verbatim. If masking every eligible result cannot reach the target, the oldest turns are truncated.
- **L3 – LLM summarization.** Fold the oldest messages into a running summary of at most min(512, 0.25 · r · B) tokens, written by the same model. The proportional cap stops the summary from filling the small airline budgets. The summarizer receives role-typed input, because flattening roles erases provenance (Dabirsiaghi, 2026), and it sees the recent dialogue as read-only context, so it can keep what the customer's request needs. Its prompt is adapted from the LLM-summarizing condenser of OpenHands (X. Wang et al., 2025) with minimal domain edits and is released verbatim. The summary counts toward the budget.
- **L4 – Mask-and-summarize hybrid.** As in L2, user and assistant turns stay verbatim, but the oldest tool results are folded into a running summary of those records (same summarizer and cap) instead of being replaced by placeholders. FP1's mask-then-summarize ordering would almost never summarize here: tool outputs make up most of the history, so masking alone reaches the target in nearly every retail episode.

### 2.4 Budgets

B counts history tokens with the agent's tokenizer, excluding the pinned prefix but including the preload. Each task receives one **trigger budget fixed before any run**, **B = P + 0.25 · D_ref**, where P is the task's preload size and D_ref is the median live-dialogue length of its reference trajectories, with re-fetches of preloaded records removed. B is identical across conditions and seeds. When compaction fires, it shrinks the history to **r · B, with r ∈ {0.3, 0.5, 0.7}**, the kept fraction. The table in §2.2 gives the median values: B is about 11.4k tokens in retail and 2.4k in airline.

This definition has four properties.
- **Compaction sees the request.** B lies above the whole preload, so the account stays intact until the conversation grows. In the reference runs, compaction first fires after a median of four customer turns (three for an agent that re-fetches as often as gpt-4.1), typically after the request has been stated. Each policy must then decide which of the customer's own records to keep with the request in view.
- **It mirrors production harnesses**, which compact when the history crosses a threshold and shrink it to a target, and which compact well below the model's window to bound cost and latency. Models also use long, mid-context information poorly (N. F. Liu et al., 2023; Laban et al., 2025).
- **It does not depend on any run.** A budget derived from each task's own full-history run would inherit that run's noise; for example, an L0 run that loops would inflate B until compaction never fires. Fixing B in advance also lets all conditions run in parallel.
- **The budgets are not artificially small.** Retail keeps 3.4–8.0k of a median 11.4k tokens. We report results against r and against absolute tokens kept, so that the two domains can be compared on one token axis.

Airline budgets remain small (0.7–1.7k kept), and in 17–28 of 104 airline reference trajectories a single live tool output exceeds r · B; the never-compact-newest rule handles these cases. We also report the share of write decisions taken *under pressure*, meaning that compaction had already removed or rewritten a message holding the needed value, rather than only the share taken while compaction was active.

The earlier, *query-blind* regime remains available as a stretch contrast (§2.6). With B = 0.5 · (P + D_ref), the retail preload alone exceeds B, so compaction fires at the first live call, before the request is known.

### 2.5 Measures

**Gold-write outcome (primary).** Within each episode, gold writes are matched to the agent's write calls of the same tool by Hungarian matching. The cost is the number of disagreeing argument leaves. List arguments (e.g., `item_ids`) are compared as multisets, and newly created IDs are canonicalized first. A pair counts as matched only if it targets the same primary record (order or reservation); write calls that returned an error changed nothing and are logged but not matched. Each gold write is then labelled:
- **correct:** matched, with every normalized argument leaf equal to gold;
- **wrong-argument:** matched, but at least one leaf differs;
- **missing:** not matched.

Agent writes left unmatched count as **extra writes**. A wrong value that belongs to another of the same customer's records (another order, reservation, item variant or payment method) counts as **same-customer confusion**. Alternative write sequences that still reach the gold database state are captured by task success.

**Argument error by provenance (primary).** Every leaf of every gold write is scored as right or wrong. In the primary analysis, all leaves of a *missing* write count as wrong, so that a policy cannot look accurate by not acting; the analysis restricted to matched writes is secondary. Each leaf carries two provenance labels.
- **Per-episode label (used for H2):** *dialogue* if the value, or a paraphrase of it, appears in a customer turn of that episode before the write; *record-only* if it appears only in read-tool outputs, preloaded or fetched; *derived* otherwise. It is computed from each trace, so it reflects what the simulated customer actually said.
- **Instruction-level label (descriptive, validated by hand):** *user* if the value appears in the customer's instructions, *tool* if it appears in a read-tool output reachable in the episode (including the preload), *both*, or *derived* (e.g., a computed payment amount). Tool-labelled values also carry a **tool source**: *preload*, or *fetched* if they appear only in outputs the agent must request itself, such as flight searches.

Flags mark paraphrase matches (e.g., "May 26") and low-information values (booleans, enums, small integers). Low-information values are excluded from the provenance analysis.

Our automatic labeler covers all 1,173 gold-write leaves of both domains. On the sample, the high-information leaves are:
- airline: 317 leaves, of which 0.9% user, 72.6% tool, 23.7% both and 2.8% derived; 78 are user-stated; 25 tool-only and 9 "both" values are fetched rather than preloaded;
- retail: 741 leaves, of which 1.5% user, 87.7% tool, 10.1% both and 0.7% derived; 86 are user-stated; no tool-only value and 6 "both" values are fetched.

FP1's figures (41% and 26% user-sourced) were computed at a coarser granularity. Only 14 values (3 airline, 11 retail) are stated by the customer and absent from every record. That is too few to test the asymmetry that such values can be recovered only by re-asking, so we report them descriptively. H2 instead contrasts dialogue values with record-only values. User-stated values concentrate in particular write tools (e.g., retail address changes), so the write tool enters every model as a fixed effect.

**Label validation.** Two team members independently label a stratified sample of 150 leaves without seeing the automatic labels. The sample oversamples "both", "derived" and paraphrase cases. We report Cohen's κ between the annotators and between each annotator and the labeler, per category. The target is κ ≥ 0.8 (Artstein & Poesio, 2008). Disagreements are adjudicated. If agreement with the labeler falls below 0.8 for a category, we hand-label every leaf in that category.

**Recovery (secondary outcomes).** Under compaction, an agent may pay for lost information with extra turns instead of errors, so we count both kinds of recovery:
- *Re-lookups:* read calls that fetch a record already seen in the episode, preload included. A masked or dropped tool value can be recovered this way (S. Liu, 2026).
- *Re-asks:* user turns that restate a value the user already gave.

**Other secondary measures:**
- task success, defined as the episode-level database match plus airline's string-match checks (retail's LLM-judged assertions are excluded; that judge would also see the preloaded records);
- agent tokens per successful episode, including summarizer calls;
- compaction rounds, treated as an outcome of the policy rather than as a covariate.

**Diagnostics:**
- *Value in context:* was the gold value present in the context the agent saw when it wrote, or should have written? Arguments kept in masking placeholders count as present. This separates information removed by compaction from information present but misused (Zha et al., 2026).
- *Tokens since visible:* for each argument leaf, the number of history tokens between the value's most recent visible occurrence and the write, measured on the L0 run of the same task and seed so that it is fixed before treatment. The preload makes record values old and user statements recent, so this covariate separates provenance from recency.
- *Dependence subset:* writes whose value was last visible more than 4k tokens earlier in the L0 run.
- *Record position:* the position in the preload of the record that holds the needed value.
- *Authentication compliance:* before its first write, the agent obtained identifying information from the customer that matches the preloaded profile (the user id in airline; an email or a name and zip code with a `find_user_id_by_*` call in retail). The preload might tempt the agent to skip this step.

All measures are computed from traces by code, with no LLM judge.

### 2.6 Design, compute and analysis

Each episode runs under 13 conditions: L0, plus L1–L4 at three kept fractions. Because B is fixed in advance, all conditions can run in parallel. Compute figures are estimates from measured token counts, with a 1.5× margin for small agents, and include the co-served user simulator.

| Tier | Runs | Episodes | Estimated cost |
|---|---|---|---|
| Core | Qwen3.5-9B, 13 conditions × 129 episodes × 2 seeds | 3,354 | 10–32 A100-hours |
| Stretch 1 | Query-blind trigger, L1–L4 at r = 0.5, 1 seed | 516 | +1.5–4.5 A100-hours |
| Stretch 2 | No preload: 30 retail tasks × {L0, L1–L4 at r = 0.5}, 1 seed | 150 | ≤1 A100-hour |
| Stretch 3 | gpt-4.1-mini, 50 episodes × {L0, L2, L3 at r = 0.5} | 150 | $5–12 of the $100 budget |
| Stretch 4 | Qwen3-8B, L0–L4 at r = 0.5, 1 seed | 645 | +2–5.5 A100-hours |
| Stretch 5 | Third seed | +1,677 | +5–15 A100-hours |

The core tier answers RQ1–RQ4. Stretch 1 tests whether the ranking changes when compaction must act before the request is known. Stretch 2 reproduces FP1's short-episode design, which tests whether a long, relevant history changes the policy ranking. gpt-4.1-mini is deprecated and scheduled to shut down on 2027-01-14, after our runs; if it becomes unavailable, we use the nearest small hosted model. We drop FP1's latest-turn-only floor condition, because the kept-fraction sweep makes it uninformative.

**Analysis.** The primary inference uses planned contrasts on episode-level rates, with 95% CIs from 2,000 bootstrap resamples clustered by task. The planned contrasts are masking vs. summarization at each r, best vs. worst policy at each r, the hybrid vs. the best single policy, and the provenance crossover; they are Holm-corrected. With about 130 task clusters, a single policy difference has a 95% CI of roughly ±6–8 pp, which is why the equivalence margins in §2.1 are 10 pp. As robustness checks, we fit mixed-effects regressions with random intercepts for task:
- gold write correct (logistic) ~ policy × r + write tool;
- argument-level error (logistic) ~ policy × provenance × r + write tool + tokens since visible;
- action-level logistic models for *missing* and for *wrong-argument given matched*;
- count models for re-lookups and re-asks.

Same-customer confusion, extra writes and authentication compliance are rates per episode, compared across policies at each r with the clustered bootstrap. After the pilot, we run a simulation-based power analysis for the 10-pp interaction in H2. If power is below 0.8, we add the third seed and report H2 as an estimate with its CI. Two annotators place 40 sampled failures into an error taxonomy, which we report descriptively.

### 2.7 Threats to validity

- **User-simulator noise and choice.** τ²-bench's own annotation found simulator errors in 40–47% of airline and retail conversations (Barres et al., 2025), and absolute scores can shift with the simulator model. Every condition shares one pinned simulator, a fresh conversation per episode and the same seeds, so effects are within-simulator contrasts. We also spot-check 20 episodes for simulator errors.
- **Task defects** (Kirgis et al., 2026). We pin the dataset and exclude defective gold writes. Gold replay must be error-free, and tasks flagged during the provenance audit are excluded before the sweep.
- **Re-fetching.** The agent may re-fetch a record just before writing, which removes the long-range dependence. We treat re-lookups as an outcome, report the dependence subset, and measure the re-fetch rate in the pilot. If the agent nearly always re-fetches, we report the study as one about the cost of recovering compacted state rather than about lost memory.
- **Recency and provenance.** The preload makes record values the oldest content and user statements the newest, so a provenance effect could be a recency effect. The tokens-since-visible covariate, measured before treatment, separates the two.
- **Scripted preload.** The agent did not choose these lookups, and their order is fixed. We frame the preload as a CRM screen-pop, keep identity lookups out of it so that authentication stays in the live conversation, log authentication compliance and record position, and run the no-preload control as a stretch tier.
- **Budget artefacts.** B is fixed from reference trajectories of a gpt-4.1 agent, and our agent's dialogues may be shorter or longer, so the realized firing point varies. We log it and report the share of decisions taken under pressure. If the pilot shows compaction firing in fewer than 70% of episodes, we lower the 0.25 factor before the sweep.
- **Summary capacity.** A fixed 512-token summary would fill most of the smallest airline budgets and handicap summarization. The min(512, 0.25 · r · B) cap keeps it proportional, and we report summary length as a covariate.
- **Scope.** The core study uses one open 9B model, which also writes the summaries. The hosted check tests whether conclusions hold for a stronger model. Airline histories stay near 4–5k tokens, so long-range claims rest mainly on retail.
- **Serving.** Qwen3.5-9B is a recent hybrid-attention model. The smoke test checks vLLM tool calling before the pilot, and Qwen3-14B is the fallback. With the preload, the longest retail episodes reach an estimated 35k tokens including the pinned prompt, within the 40,960-token window; overflow is logged as a separate termination reason.

### 2.8 Implementation plan and demo

The harness has four modules, each at most about 300 lines with unit tests and a clear interface, so that they can be built and tested independently.

| Module | Scope |
|---|---|
| Episode builder and labeler | Builds each task's preload from the initial database with the domain's read tools, asserts that preload outputs and gold replay are error-free, fixes each task's B, and extracts gold writes and instruction-level provenance labels with tool source. Prototypes exist from the feasibility analysis. |
| Context manager | A `ContextManager` interface, L0–L4, token counting, the trigger and target, the never-compact-newest rule, the summarizer prompt, and a log entry for each compaction. |
| Agent loop and logging | A subclass of τ²-bench's LLM agent that overrides the one method that builds the model's prompt, preload injection, vLLM configs, and JSONL traces of every call, the compacted view, each tool result and each compaction. |
| Evaluator and analysis | Matching, outcome labels, per-episode provenance, provenance-split errors, same-customer confusion, re-lookups and re-asks, tokens per success, bootstrap contrasts, regressions and figures. |

**Demo.** For FP3, FP5 and FP7, one command (`run --domain retail --task 37 --policy mask --r 0.5 --seed 1`) runs an episode end to end and opens a trace viewer. The viewer shows the agent's context before and after each compaction, and every gold write's outcome with its provenance label. An episode takes minutes on one GPU, so the demo runs live.

**Timeline.**
- **11/8–11/14:** vLLM smoke test (Qwen3.5-9B tool calls, with the FP8 simulator on the same H100); episode builder with preload and replay assertions; context manager; an L0 pilot on 10 tasks per domain to check lengths, the firing point, the success floor, the re-fetch rate and authentication compliance.
- **11/15–11/21:** end-to-end harness, evaluator and viewer, a dry run of 5 tasks × 13 conditions (**FP3**), and provenance annotation.
- **11/22–12/2:** core sweep (about two days of H100 time, leaving a buffer for the Thanksgiving break), then stretch tiers in order.
- **12/3–12/12:** analysis, paper and a reproducible repository (**FP4**).
