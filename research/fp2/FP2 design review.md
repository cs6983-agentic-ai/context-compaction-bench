# FP2 design review: agent-shift sessions vs. a preloaded single customer

*Group 3, CS 6983. Review date: 2026-11-08, the day FP2 is due.*
*Subject: §2.2 (chained sessions) and §2.4 (budgets) of `FP2_Group3_Related_Work_Method`.*

## 1. The question

The professor's FP1 feedback asked that

> "...your tasks involve sufficiently long interaction histories for compaction to be meaningful, rather than relying exclusively on artificially small token budgets."

FP2 answers this with **agent-shift sessions**. One agent context serves three different customers in a row. Each customer is one unmodified τ²-bench task. This makes the history about 9–11k tokens long instead of about 3k.

A team member objected: *if a single τ²-bench conversation is short and there is little to compress, why share one context across three unrelated customers? That looks like a fundamentally wrong design.*

## 2. How it was reviewed

There were four independent agents, followed by one rebuttal round:

| Role | Job |
|---|---|
| Prosecutor | Make the strongest honest case against agent-shift |
| Defender | Make the strongest honest case for agent-shift |
| Data scout | Clone tau2-bench at `96a3ef9` and measure other ways to get long, *relevant* histories (cl100k tokens, reference trajectories, real DB) |
| Literature scout | Check how compaction studies get long histories, and whether real deployments share context across customers |

In the rebuttal round, each debater received the other side's case and both scouts' evidence. Each was asked to rebut, then red-team the leading alternative.

**Outcome:** both sides converged. The defender withdrew its central claim that agent-shift is "the only option that delivers long, write-rich histories on schedule". It also conceded the budget, baseline and realism points below.

## 3. Verdict

**The objection holds. Agent-shift should not be the core design.** Replace it with **one customer per context, with the customer's account preloaded at session start** (§5). Drop agent-shift, or list it as future work.

## 4. Why agent-shift does not hold

### 4.1 The history is long, but the extra length is irrelevant
Earlier customers contain nothing the current customer's writes need. FP2's own budget-pressure analysis (`tau2-feasibility.md` §4) shows this. With a budget of half the session peak, only **10% (airline) / 0.7% (retail)** of write decisions lose *any* current-customer context. Compaction of a genuinely long history would therefore almost never touch decision-relevant information.

### 4.2 The repair brings back the small budgets the professor warned about
To force pressure on the current customer, FP2 sets B = p × (largest *single-customer* segment peak), about 1.5k / 2.5k / 3.5k tokens (airline). A plain single-task sweep gives 0.9–2.1k, the same range. In practice the experiment is "one short task at a small budget, with about 6k tokens of padding in front".

The FP2 text contradicts itself on this point:
- §2.2 claims "genuinely long histories".
- §2.7 concedes "the core study tests discarding irrelevant history and avoiding contamination, not long-range dependence".

### 4.3 The policy comparison is tilted before any run
- **Truncation** drops the oldest content first. Here the oldest content is exactly the irrelevant earlier customers, so truncation is near-optimal by construction.
- **Summarization** spends part of its 512-token summary on earlier customers, about 34% of B at airline p = 0.3. That makes H3 ("summarization produces the most cross-customer contamination") close to a foregone conclusion.
- **Missing baseline.** The harness already knows each customer boundary (it switches on `###STOP###`). A trivial reset-at-boundary policy would remove all contamination and beat L1–L4. It is absent, so the design manufactures the hazard it measures.
- **Confounded budget axis.** At p = 0.7 the two smaller segments (about 2.3k each) fit whole. The axis then switches from "pressure on the current customer" to "removing only irrelevant history", which confounds H1b.
- **Overstated pressure.** "Compaction active" (62%) overstates real pressure; the in-segment figure is 10%.

### 4.4 No deployment analogue and no precedent
- Vendor docs scope context to one conversation or session. Examples: OpenAI Agents SDK sessions keyed per user, thread or ticket; Anthropic compaction applied to "a conversation". Putting customer A's payment IDs in customer B's context is a privacy/PCI failure.
- None of the compaction studies checked chains unrelated customers: U-Fold, Ho et al. 2026, J. Yao et al. 2026, Complexity Trap, MemoryArena, Zha et al. 2026. MemoryArena explicitly criticises independent-task streams for having "no explicit subtask-level dependency".
- The defender's best analogue (queue/ticket-triage agents) is real but not user-facing. Those systems also know their boundaries.

### 4.5 It muddies RQ2
Tool-only values (`payment_id`, `order_id`, `item_ids`; 0% user-stated) are exactly the fields every earlier customer also had, in the same schema. A wrong tool-sourced value could come from cross-customer interference rather than compaction losing the tool output. Full history (L0) is also not a clean ceiling, because it carries 6–7k tokens of distractors that may hurt an 8B model.

## 5. Recommended alternative: preloaded single customer

τ²-bench natively supports starting a task from a scripted history (`task.initial_state.message_history`). The environment replays the tool calls and the evaluator accounts for them, so the user simulator does not need to cooperate. We use this to **preload the customer's account**: user record, all orders/reservations, and (retail) the product details for those orders. This is framed as a CRM "screen pop" at session start.

**Example.** Customer Yusuf has 4 retail orders. Before he speaks, the agent's context holds his profile, all 4 orders and every product's details, about 10k tokens. He then asks: *"Exchange the water bottle in order #W123 for the blue one; refund to my gift card."* The item IDs the agent needs are about 8k tokens back, mixed in with his other orders, which share the same schema. Compaction must now decide which of Yusuf's own data to keep. Truncation is no longer automatically optimal, and the distractors are realistic.

### 5.1 Comparison

| Criterion | Agent-shift (FP2) | Preloaded single customer |
|---|---|---|
| History length, retail | median ~11k (estimate from reference runs) | median **10.6–12.6k**; **86–95 of 112** tasks ≥ 8k (estimate) |
| Is the old history relevant to the write? | No (FP2 §2.7) | **97%** of high-info gold-write values are in the preload, median **8.5k** tokens before the write; 92% are > 4k back |
| Distractors | Other customers (unrealistic) | Same customer's other records (realistic) |
| Precedent | None in compaction work; criticised (MemoryArena) | U-Fold "context-inflated" settings and BFCL long-context lengthen histories with realistic noisy tool data |
| Budgets | Fraction of one short segment | Fraction of a genuinely long history, plus absolute token anchors |
| Engineering | Chain sampling, 3-booking ID-pool cap, fixed customer order, customer switching, chain replay checks | One injected history per task; τ²-bench's own orchestrator unchanged |

### 5.2 Why this was missed in FP2
`tau2-feasibility.md` measured only a light preload (user record + orders), which adds about 1.4–1.9k tokens. That is too short, so the option was ranked as an add-on. Including **product details** for the customer's orders (retail) brings single-customer histories up to agent-shift length while keeping them relevant. This one measurement changed both debaters' positions.

### 5.3 Supporting measurements (data scout, cl100k, tau2-bench @ `96a3ef9`)

| Option | Result | Implication |
|---|---|---|
| Telecom domain | median 2.6k, 0 tasks ≥ 5k; agent-write args almost all tool-sourced | Not longer; poor fit for provenance |
| Natural long tail (gpt-4.1) | only 4 airline + 7 retail tasks ≥ 6k | Too thin to be the core |
| Airline preload (user + reservations) | +1.9k tokens → median ~5.0k (3.5k without re-fetch) | Use for airline with absolute budgets |
| Retail preload (user + orders) | +1.6k → median ~5.3k | Too short alone |
| **Retail preload + products** | +9.2k → median **12.6k** (10.6k without re-fetch) | **Core** |
| Multi-write single customers | 47 tasks write to ≥ 2 distinct records, median ~5k | Natural same-customer distractors |
| Weaker-agent verbosity | gpt-4.1-mini ≈ 1.04× gpt-4.1 median; extra length is loops and failures | 8B agents lengthen the tail with irrelevant repetition |

The preload figures are **estimates**. Record sizes come from `json.dumps` of DB records plus narration. "Without re-fetch" assumes the agent never looks the record up again. Both need the pilot.

## 6. Weaknesses of the alternative, and mitigations

| # | Risk | Mitigation |
|---|---|---|
| 1 | **Re-fetching.** Reference agents re-fetch the needed record before writing in ≥ 50% of runs for 99% of values. Compaction may then cause extra lookups rather than wrong arguments, so H2 could come back null. | Make **re-lookups and re-asks** co-primary outcomes with errors. This matches FP2 §1.2's asymmetry: tool values can be looked up again, user values only re-asked. Log *value in context at write time*. Analyse a **dependence subset**: writes whose value was last seen only in the preload. |
| 2 | **Recency confounded with provenance** (raised by the reviewer; the debaters only partly caught it). The preload makes tool values the oldest content and user statements the newest, so "masking hurts tool values" could just mean "compaction hurts old content". | Record, per argument leaf, **tokens since the value was last visible**, and include it as a covariate. |
| 3 | **Retail is user-light.** Only 12% of retail leaves are user-stated (about 90 leaves), so H2's user side may be underpowered. | Keep **airline** as a second arm (30.7% user-stated) with absolute budgets. Run the H2 power check after the pilot. |
| 4 | **Provenance labels collapse to "tool"** once the preload contains everything. | Add a `tool_src` sub-label: `preload` vs `agent_fetched`. The labeler already tracks reachable records. |
| 5 | **The preload is scripted, not chosen by the agent.** | Frame it as a CRM preload, not as agent behaviour. Check that it respects τ²-bench's authenticate-first policy and does not confuse the user simulator, which also sees `message_history`. |
| 6 | **"Longer" vs "relevant longer".** Length gains might come just from more tokens. | Run a **no-preload control** at matched absolute budgets on a subset. |
| 7 | **The numbers are offline estimates.** | Run a pilot with Qwen3-8B on ~10 tasks per domain before the sweep. It must confirm the lengths, a full-history gold-write accuracy ≥ 20%, the re-fetch rate, and that replay of the injected history is error-free. |

## 7. Suggested edits to FP2 before submission

| FP2 section | Change |
|---|---|
| §2 intro bullets | "obtains long histories by chaining customers into sessions" → "obtains long, task-relevant histories by preloading each customer's account (records and product details) at session start". |
| §2.1 H3 | Replace "summarization produces the most cross-customer contamination" with a **same-customer confusion** hypothesis: a wrong value that belongs to another of the same customer's records (e.g. an item from a different order). |
| §2.2 | Keep the task inventory and the same-user-chaining finding. Replace the agent-shift paragraphs and sampling rules with the preload design: injection via `initial_state.message_history`, preload contents per domain, measured lengths, relevance (97% of write values in the preload), and an error-free replay assertion. |
| §2.4 | Set B = p × the task's own full-history (L0) peak, with p ∈ {0.3, 0.5, 0.7}, reported as **fractions and absolute tokens**. Report the share of writes made while **needed context was evicted**, not just "compaction active". Drop the segment-relative / session-relative discussion. |
| §2.5 | Add outcomes: re-lookups and re-asks. Add covariate: tokens since the value was last visible. Add label: `tool_src` (preload / agent-fetched). Rename "cross-customer contamination" to "same-customer confusion". |
| §2.6 | Units become single-customer episodes, e.g. all 26 airline write tasks + ~74 stratified retail write tasks = 100. Recompute compute: retail is similar per episode, airline cheaper. Add a no-preload control on a subset. Agent-shift goes to future work or is removed. |
| §2.7 | Remove the "earlier customers are mostly irrelevant" threat. Add: re-fetch, recency–provenance confound, scripted preload. |
| §2.8 / Figure 1 | "Session builder: agent-shift 3-chains" → "Episode builder: account preload". Timeline: the pilot by 11/14 checks the preload. |
| §1.2 / §1.5 (optional) | Cite U-Fold's context-inflated settings and BFCL long-context as precedent for lengthening with realistic tool data, and MemoryArena's critique of independent-task streams. |

The professor's other three points carry over unchanged: provenance validated by hand with a "both" category, several budgets, and missing vs. wrong-argument writes.

## 8. Evidence and artefacts

- FP2 sources: `source/method.md`, `tau2-feasibility.md` §2–4, `out/budget_pressure_*.json`.
- Data-scout scripts and outputs are in the review session's scratchpad, **not yet in this repo**: `scout_scripts/{hist,summarize,prelude,telecom_bank}.py` and `scout_out/{hist_rows,summary,prelude}.json`. Copy them into `scripts/` and `out/` before citing these numbers in FP2/FP3.
- Literature checked (arXiv pages fetched 2026-11-08):
  - Su et al. 2601.18285 (U-Fold)
  - Ho et al. 2611.00518
  - J. Yao et al. 2610.27301
  - Lindenbauer et al. 2508.21433
  - He et al. 2602.16313 (MemoryArena)
  - Zha et al. 2611.03223
  - LongMemEval 2410.10813
  - BFCL v3 long-context
  - OpenAI Agents SDK sessions docs
  - Anthropic compaction docs

## 9. Addendum (same day): refinements made while revising FP2

The revised FP2 method (`source/method.md`) carries these refinements. Where they differ from §§5–7 above, the FP2 text is authoritative.

**Corrections to §5, from reading the tau2 code (static reading only).**
- The user simulator does **not** see the preload. It receives only user messages, assistant *text* and its own tool results (`src/tau2/user/user_simulator_base.py:42-48`). The preload therefore ends with a scripted agent greeting, and the customer still authenticates live.
- `Environment.set_state` replays only WRITE tools and skips reads (`src/tau2/environment/environment.py:385-389`). The database reward is unaffected, but tau2 never checks preloaded outputs, so the harness must assert that they match the domain read tools.
- The action matcher and the retail NL judge both see preloaded calls (`evaluator_action.py:113-130`, `evaluator_nl_assertions.py:79-80`). The method excludes preloaded calls from action-level analyses, and already excludes NL assertions.
- New risk: the agent may skip authentication because it already "knows" the customer. The preload therefore holds no identity lookups, and authentication compliance is logged per episode.

**Refined numbers (`scripts/review/preload_stats.py`, `compute_estimate_preload.py`; outputs in `out/review/`).**
- Sample: all 26 airline write tasks, plus 74 retail tasks stratified by first write tool (seed 0) from the 103 with an effective gold write.
- L0 history, from an agent that never re-fetches to one that re-fetches like the reference runs: airline 4.2–5.1k, retail 10.1–11.9k (cl100k). §5.1 quoted 10.6–12.6k from the unsampled pool.
- Write values present in the preload: 86% airline, 96% retail. Median preload-to-write distance without re-fetch: 2.7k airline, 6.8k retail. Share more than 4k back: 42% and 80%.
- Values also recur in the dialogue. The nearest earlier occurrence is a median of about 0.9k tokens back even without re-fetching. The method therefore adds a **dependence subset**: writes whose value was last visible more than 4k tokens earlier.
- Core compute: 8–24 A100-h, against 29–74 for agent-shift. gpt-4.1-mini check: $5–12.
- Retail L0 can reach about 31k Qwen3 tokens with the prefix, so the agent is served with YaRN and a 40k window.

**Design adjustment to §6, row 6.** At the preload condition's absolute budget, a no-preload control compacts in only 3–8 of 30 tasks, so it would be close to L0. The control now runs at the same *relative* budget (p = 0.5 of its own history), which reproduces FP1's short-episode design. The near-zero compaction at absolute budgets is itself cited in FP2 §2.2 as evidence that the preload is needed.

**Hypothesis wording.** RQ3 becomes "failure and recovery". H3 now predicts that masking's losses show up mainly as re-lookups and wrong-argument errors on tool values, and that summarization causes the most same-customer confusion. Re-lookups and re-asks are secondary outcomes.

**Changes after the independent consistency review of the revised FP2.**
- **Dependence share.** Counting each value's most recent occurrence anywhere in context, without re-fetching, 31% of retail values (158/507) and 13% of airline values (30/235) were last visible more than 4k tokens before the write. With gpt-4.1-like re-fetching, retail falls to 0.8%. The pilot's re-fetch rate therefore decides how much of the study tests memory and how much tests recovery.
- **Compaction at session start.** In retail, compaction usually fires at the first live call, before the request is known. This is stated as part of the design.
- **Summary cap.** L3 is capped at min(512, 0.25·B) tokens so that summarization is not handicapped at small airline budgets.
- **Airline's role.** Airline budgets (1.2–3.5k) are close to FP1's single-task range, so airline is explicitly not used for the long-history claim. It supplies user-stated values for H2.
- **Analysis models.** Added a primary gold-write-correct model and a task-success model (policy × budget). Same-customer confusion, unauthorized writes and authentication compliance are compared as rates with the clustered bootstrap.
- **Authentication compliance**, defined operationally: before the first write, the agent obtained identifying information that matches the preloaded profile.
