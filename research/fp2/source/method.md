## 2 Method

We run a counterfactual architecture evaluation. The agent, model, tools, user simulator and tasks are fixed, and only the policy that compacts the agent's history varies. Following feedback on FP1, the design now:
- obtains long histories by chaining customers into sessions;
- sweeps three budgets;
- separates missing writes from wrong-argument writes;
- adds a "both" provenance category, with automatic labels validated by hand.

Numbers marked as measured come from our offline analysis of τ²-bench at the pinned commit, which used no LLM calls.

### 2.1 Research questions and hypotheses

- **RQ1 (policy × budget).** At matched budgets, do truncation, observation masking, LLM summarization and a mask→summary hybrid differ in gold-write accuracy and task success, and does their ranking change as the budget shrinks? **H1a:** at the middle budget, summarization does not beat masking by more than 3 pp, while masking uses ≥25% fewer tokens per success (disconfirmed if summarization wins by >5 pp with a 95% CI excluding 0). **H1b:** the gap between the best and worst policy is larger at p = 0.3 than at p = 0.7 (policy × budget interaction).
- **RQ2 (provenance).** Does a policy's effect on argument errors depend on whether the value was available only in a tool output or was stated by the user? **H2:** a crossover. Masking raises errors on tool-only arguments by ≥10 pp relative to summarization, and summarization raises errors on user-stated arguments by ≥10 pp relative to masking (disconfirmed if the interaction is <5 pp or both differences share a sign).
- **RQ3 (failure mode).** Do policies fail differently? **H3:** truncation and summarization produce a larger share of *missing* writes than masking, because they remove or paraphrase the request itself. Masking's failures are mostly *wrong-argument* errors on tool-only values. Summarization produces the most cross-customer contamination.
- **RQ4 (cost).** Which policy has the lowest tokens per successful session? **H4:** the hybrid comes within 3 pp of the best policy's success with ≥10% fewer tokens per success.

### 2.2 Environment and chained sessions

We use τ²-bench (Barres et al., 2025) at commit `96a3ef9`, airline and retail domains.
- **Airline:** 50 tasks; 26 contain a gold write (49 writes over 6 write tools).
- **Retail:** 114 tasks; 104 contain a gold write (176 writes over 7 tools). We drop the gold writes of retail tasks 64 and 105, because they fail even under gold replay.

Single episodes are short. Excluding the roughly 4.7k-token pinned prompt, the median history is 2.8k tokens (airline) and 3.5k (retail), measured on the reference trajectories shipped with the repository.

FP1 planned to chain several tasks from the same user, but the data rule this out. Same-user tasks are mostly variants of one scenario on the same reservation or order. After removing pairs whose writes touch the same records, only about 8 disjoint sessions remain, and almost none of them contain two writes.

We therefore build **agent-shift sessions**: one agent context serves three consecutive customers, as a support agent would during a shift. Each customer is a fresh user-simulator conversation for one unmodified τ²-bench task. The harness switches customers when the current one ends the conversation, and the agent must authenticate each new customer.

This design produces genuinely long histories: a median of 9k (airline) and 11k (retail) tokens, with a maximum of about 20k. It also introduces a realistic hazard that single tasks lack, namely acting on a value from a previous customer.

Cross-customer pairs are safe to combine. We found 0 record conflicts in 1,199 airline and 6,332 retail pairs. Replaying the union of gold actions through τ²-bench's evaluator scores 1.0 on 103 of 103 sampled chains; one of these is a false pass, explained by the booking limit in the sampling rules below.

**Sampling rules.** We sample 100 sessions (40 airline, 60 retail).
- Every session has at least two segments with a gold write.
- Tasks are balanced across positions 1, 2 and 3.
- Sessions contain at most three bookings. The airline tools allocate only three new reservation IDs, and the evaluator otherwise silently passes failed gold actions.
- Every session must pass an error-free gold replay, which the harness asserts before any run.
- Customers appear in a fixed order, so newly created IDs are deterministic.

### 2.3 Agent, models and context policies

The agent is τ²-bench's function-calling agent, with a context manager called before every LLM call. The system prompt, domain policy and tool schemas are pinned and never compacted. Only the dialogue and tool history are compacted.

The agent runs on **Qwen3-8B** in non-thinking mode at temperature 0, and the user simulator on **Qwen3-32B**. Both are served with vLLM on the team's cluster GPUs, and seeds vary the simulator's sampling. If the pilot (§2.8) shows full-history gold-write accuracy below 20%, we switch the agent to Qwen3-14B.

**Context policies** (five levels). All share one trigger: if the visible history exceeds the budget B before a call, the policy compacts it to at most 0.7·B. The headroom stops compaction from firing on every turn, and each firing is logged as one compaction round.
- **L0 – Full history.** No compaction; this is the reference condition.
- **L1 – Truncation.** Drop the oldest messages, keeping each tool call with its result.
- **L2 – Observation masking.** Replace the oldest tool results with a one-line placeholder that keeps the tool name and arguments. User and assistant turns stay verbatim. If masking alone cannot reach the target, the oldest turns are truncated.
- **L3 – LLM summarization.** Fold the oldest messages into a running summary of at most 512 tokens, written by the same model. The summarizer receives role-typed input, because flattening roles erases provenance (Dabirsiaghi, 2026). The summary counts toward B.
- **L4 – Hybrid.** Mask first, then summarize if the history still exceeds the target.

### 2.4 Budgets

B counts history tokens with the agent's tokenizer, excluding the pinned prefix. It is set to **B = p × the largest single-customer segment's peak history** in the L0 run of the same session and seed, with p ∈ {0.3, 0.5, 0.7}. At the median session this is about 1.5k, 2.5k and 3.5k tokens (airline) and 1.8k, 2.9k and 4.1k (retail).

We scale B to a segment, not to the whole session, because of a design check. Under session-relative budgets, compaction mostly removes earlier customers. At p = 0.5, only 10% (airline) and 0.7% (retail) of write decisions would lose any current-customer context. With segment-relative budgets, compaction also cuts into the current customer's history, by an amount p controls.

We report the share of write decisions taken while compaction was active. As a stretch goal, we also run one session-relative budget for comparison.

### 2.5 Measures

**Gold-write outcome (primary).** Within each segment, gold writes are matched to the agent's write calls of the same tool by Hungarian matching. The cost is the number of disagreeing argument leaves, and newly created IDs are canonicalized first. Each gold write is then labelled:
- **correct:** matched, with every normalized argument leaf equal to gold;
- **wrong-argument:** matched, but at least one leaf differs;
- **missing:** not matched.

Agent writes left unmatched count as **unauthorized writes**. A wrong value that belongs to an earlier customer in the session counts as **cross-customer contamination**.

**Argument error by provenance (primary).** Each leaf of a matched write is scored as right or wrong and carries one provenance label:
- **user:** the value appears in the customer's instructions;
- **tool:** the value appears in a read-tool output reachable in the episode;
- **both:** the value appears in both;
- **derived:** the value appears in neither (e.g., a computed payment amount).

Flags mark paraphrase matches (e.g., "May 26") and low-information values (booleans, enums, small integers). Low-information values are excluded from the provenance analysis.

Our automatic labeler has already labelled all 1,173 gold-write leaves: 79% tool-only, 16% both, 2% user-only and 3% derived. User-stated values make up 30.7% of airline leaves and 12.0% of retail leaves. FP1's figures (41% and 26%) were computed at a coarser granularity. Because user-only values are rare, H2 contrasts tool-only values with user-stated values (user ∪ both), and we report all four categories descriptively.

**Label validation.** Two team members independently label a stratified sample of 150 leaves without seeing the automatic labels. The sample oversamples "both", "derived" and paraphrase cases. We report Cohen's κ between the annotators and between each annotator and the labeler, per category. The target is κ ≥ 0.8 (Artstein & Poesio, 2008). Disagreements are adjudicated. If agreement with the labeler falls below 0.8 for a category, we hand-label every leaf in that category.

**Secondary measures:**
- session- and segment-level database match (retail's LLM-judged assertions are excluded);
- agent tokens per successful session, including summarizer calls;
- compaction rounds (also used as a covariate).

**Diagnostics:**
- *Value in context:* was the gold value present in the context the agent saw when it wrote, or should have written? This separates information removed by compaction from information present but misused (Zha et al., 2026).
- *Re-lookups:* repeated read calls, which measure the cost of recovering masked state (S. Liu, 2026).

All measures are computed from traces by code, with no LLM judge.

### 2.6 Design, compute and analysis

Each session runs under 13 conditions: L0, plus L1–L4 at three budgets. L0 runs first, because B is derived from it. Compute figures are estimates from measured token counts, with a 1.5× margin for 8B agents.

| Tier | Runs | Episodes | Estimated cost |
|---|---|---|---|
| Core | Qwen3-8B, 13 conditions × 100 sessions × 2 seeds | 2,600 | 30–75 A100-hours |
| Stretch 1 | Third seed | +1,300 | +15–36 A100-hours |
| Stretch 2 | gpt-4.1-mini, 50 sessions × {L0, L1, L3 at p = 0.5} | 150 | $18–38 of the $100 budget |
| Stretch 3 | Llama-3.1-8B, L0–L4 at p = 0.5, 1 seed | 500 | +5–14 A100-hours |
| Stretch 4 | Read-prelude variant: the customer first asks the agent to review all their records | 40 sessions | small |

The core tier alone answers RQ1–RQ4. We drop FP1's latest-turn-only floor condition, because the budget sweep makes it uninformative. gpt-4.1-mini is marked deprecated; if it is retired before the run, we will use the nearest small hosted model.

**Analysis.** We fit mixed-effects logistic regressions with random intercepts for task and session:
- argument-level error ~ policy × provenance × budget + compaction rounds;
- action-level models for *missing* and for *wrong-argument given matched*.

Planned contrasts (masking vs. summarization; best vs. worst policy per budget) are Holm-corrected. CIs on percentage-point differences come from 2,000 bootstrap resamples clustered by session. After the pilot, we run a simulation-based power analysis for the 10-pp interaction in H2, and add the third seed first if power is below 0.8. Two annotators place 40 sampled failures into an error taxonomy, and we report κ.

### 2.7 Threats to validity

- **User-simulator noise.** τ²-bench's own annotation found simulator errors in 40–47% of airline and retail conversations (Barres et al., 2025). Every condition shares one pinned simulator, a fresh conversation per customer and the same seeds, so effects are within-simulator contrasts. We also spot-check 20 segments for simulator errors.
- **Task defects** (Kirgis et al., 2026). We pin the dataset and exclude defective gold writes. Gold replay must be error-free, and tasks flagged during the provenance audit are excluded before the sweep.
- **Budget artefacts.** No τ²-bench episode overflows a 32k window, so every budget is a design choice. We tie B to measured segment lengths, report the share of decisions taken under pressure, and compare against a session-relative budget.
- **Scope.** The core study uses one open 8B model, which also writes the summaries. The hosted check tests whether conclusions hold for a stronger model. In agent-shift sessions, earlier customers are mostly irrelevant, so the core study tests discarding irrelevant history and avoiding contamination, not long-range dependence. Stretch 4 adds relevant early content.
- **Context overflow.** Long sessions can approach Qwen3-8B's 32k native window. We enable YaRN scaling and log overflow as a separate termination reason.

### 2.8 Implementation plan and demo

The harness has four modules, each owned by one team member and each at most about 300 lines with unit tests.

| Module | Scope |
|---|---|
| Session builder and labeler | Samples sessions under the §2.2 rules, checks gold replay, extracts gold writes and provenance labels. Prototypes exist from the feasibility analysis. |
| Context manager | A `ContextManager` interface, L0–L4, token counting, the trigger, and a log entry for each compaction. |
| Agent loop and logging | A τ²-bench agent subclass, customer switching, vLLM configs, and JSONL traces of every call, tool result and compaction. |
| Evaluator and analysis | Matching, outcome labels, provenance-split errors, contamination, tokens per success, regressions and figures. |

**Demo.** For FP3, FP5 and FP7, one command (`run --domain retail --session r017 --policy mask --p 0.5 --seed 1`) runs a session end to end and opens a trace viewer. The viewer shows the agent's context before and after each compaction, and every gold write's outcome with its provenance label. A session takes minutes on one GPU, so the demo runs live.

**Timeline.**
- **11/8–11/14:** builder, context manager and serving; a 10-session L0 pilot to recalibrate lengths, budgets and the success floor; provenance annotation.
- **11/15–11/21:** end-to-end harness, evaluator and viewer, and a dry run of 5 sessions × 13 conditions (**FP3**).
- **11/22–12/2:** core sweep, then stretch tiers.
- **12/3–12/12:** analysis, paper and a reproducible repository (**FP4**).
