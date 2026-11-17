# Memory & Context — Ranked Project Ideas + FP1 Draft (Group 3, CS 6983, Fall 2026)

Generated 2026-10-17 by the research-coordinator run defined in `memory-context-research-prompt.md` (v2).

---

## 1. Run health

| Item | Status |
|---|---|
| LibKey | **Not authenticated when this file was written.** It is a claude.ai connector, so login has to go through `/mcp`; that was requested and is still pending. No paper is tagged `verified-libkey`. |
| OpenAlex connector | Not authenticated (same `/mcp` requirement). Venue DOIs were checked against ACL Anthology pages instead. |
| Verification route | arXiv API (`export.arxiv.org/api/query?id_list=`) for title, first author and date of every cited arXiv id, plus ACL Anthology for 2 venue DOIs. |
| Counts | **60 verified** (`verified-arxiv/openalex`) · **0 verified-libkey** · **4 unverified** (flagged list in §8) |
| Scouts | S1: 15 tool calls · S2: 17 · S3: 16. None hit the 20-call cap and none failed. S3's Semantic Scholar call returned HTTP 429; the coordinator later retrieved forward citations for 2508.21433 (56 papers), 2601.19935 (36) and 2605.24941 (3). |
| Repo checks (coordinator) | **tau2-bench** (MIT, commit `96a3ef9`, 2026-10-15): installs with `uv sync`, but `registry` imports `websockets`, which core install leaves out (add it manually). Replaying gold actions through `EnvironmentEvaluator` gives reward 1.0 on **38/38** airline+retail tasks with no LLM. Dropping the last gold action fails as expected on writes. **Mem2ActBench** (MIT): data loads, but **no evaluation/scoring script is shipped** (see §4, #2). |
| Budget used | About 50 coordinator tool calls plus 48 scout calls; roughly 35 minutes of wall-clock time. Well inside the 3-hour / 150-call cap. |

---

## 2. Ranked table

Score = 0.35·F + 0.25·M + 0.20·N + 0.20·H. Novelty was checked for the top 3 only (2–4 calls each, §6 of the prompt).

| Rank | ID | Title | Theme | F | M | N | H | Score | Closest prior work | Top risk |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | C8 | Mask or Summarize? Compaction policy × information source in user-facing tool agents | S3 | 4 | 5 | 4 | 5 | **4.45** | Complexity Trap (2508.21433); U-Fold (2601.18285) | 8B agent's tau2 success floor (~20–35%) reduces power |
| 2 | C1 | Same memory, different shape: representation format and tool-argument grounding | S2 | 5 | 5 | 3 | 3 | **4.20** | Fidelity Before Structure (2601.00821); Mem2ActBench (2601.19935) | Oracle-evidence ceiling leaves little room for a format effect |
| 3 | C2 | When should memory stay silent? Applicability gates vs. over-application in tool arguments | S2 (+safety) | 4 | 5 | 3 | 3 | **3.85** | MemDrift (2605.24941); OP-Bench (2601.13722) | Over-application base rate with explicit overrides may be near zero |
| 4 | C4 | Invalidation structure (explicit / implicit / dependent) × update policy at action level | S1 | 3 | 5 | 4 | 3 | 3.70 | TEPA (2608.07429); STALE (2605.06527) | Authoring dependent-invalidation chains takes time |
| 5 | C7 | Stale procedural memory under tool-schema drift | S2 | 3 | 5 | 4 | 3 | 3.70 | Procedural Memory Under Change (2609.09774) | BFCL drift injection plus skill store is 2 new modules |
| 6 | C3 | **Fallback:** memory policy × controlled drift (count × depth) on Mem2ActBench, measured as stale-argument rate | S1 | 4 | 5 | 2 | 3 | 3.65 | TEPA (2608.07429); MERIT (2609.05441) | Thin delta vs. TEPA |
| 7 | C10 | Compaction trigger policy at matched compaction count (AppWorld) | S3 | 3 | 4 | 4 | 4 | 3.65 | TRACE paired-replay (2610.08722) | AppWorld is hard for 8B models (floor) |
| 8 | C5 | Deletion closure scope: residual action vs. collateral loss | S1 | 3 | 4 | 4 | 3 | 3.45 | Bemula (2610.18052); Execution-State Unlearning (2609.04875) | Needs a consolidating store plus a forget-request generator |
| 9 | C9 | Provenance-tagged vs. masked vs. source-pruned summaries: confabulation-driven actions | S3 | 3 | 4 | 3 | 4 | 3.45 | Source-Judged Compaction (2610.20927) | Scoop risk (paper posted 3 days ago) |
| — | C6 | Consolidation schedule × drift rate | S1 | 2 | 5 | 4 | 2 | Rejected | Useful Memories Become Faulty (2605.12978) | Feasibility gate |

Ties are broken by feasibility.

---

## 3. #1 — Paste-ready FP1 draft

### FP1: Project Proposal Group 3 - Mask or Summarize? How Context-Compaction Policies Change Late-Episode Actions in User-Facing Tool Agents

#### Research Track
Memory and context (in-episode context management).

#### Problem and Motivation
Long-horizon tool agents eventually have to shrink their history to stay within a token budget. Production harnesses do this by truncating old turns, masking old tool outputs, or having an LLM summarize earlier turns. Each policy throws away a different kind of information. Masking deletes tool observations, such as reservation IDs, item IDs and payment-method IDs returned by lookups, but keeps every user turn verbatim. Summarization keeps a paraphrase of everything, but it can drop or distort fine-grained user constraints ("refund to the gift card, not the credit card") and can add content the compressor wrote. Truncation drops the oldest turns entirely. In a customer-service episode, the arguments of the final write actions (cancel, exchange, refund) come from both sources: in tau2-bench we measured that 41% (airline) and 26% (retail) of gold write-argument values appear verbatim in the user's instructions, and the rest come from tool outputs. So the policy choice should decide *which* late actions go wrong, not only *how many*.

The best evidence that simple masking is as good as LLM summarization comes from coding agents on SWE-bench, where observations are long and almost all important information sits in tool output. Its authors note that the result may not transfer to settings with short observations. We will test that transfer with a **counterfactual architecture evaluation**. We run the same agent, model and tasks under five compaction policies at a matched history-token budget. We score every write action against tau2-bench's gold action list and break errors down by where the needed value first appeared (a user turn or a tool observation).

#### Research Gap
- **The Complexity Trap (Lindenbauer et al., 2025; arXiv:2508.21433).** *Found:* on SWE-bench Verified across 5 model configurations, observation masking halves cost relative to the raw agent and matches or slightly beats LLM summarization; a masking+summary hybrid saves another 7–11%. *Did not do:* it covers only software engineering with long, verbose observations, it reports solve rate and cost only, and its smallest model is 32B. *Informs us:* we reuse its four policy levels (raw / masking / summary / hybrid) and its cost-per-instance accounting, and ask whether its null result holds when important values sit in user turns.
- **U-Fold (Su et al., 2026; arXiv:2601.18285).** *Found:* intent-aware folding beats ReAct and summary-based folding (ReSum, IterResearch) on τ-bench, τ²-bench and VitaBench, and it identifies dropped user constraints as a failure mode of summarization. *Did not do:* it never compares observation masking or truncation, and it reports pass rate without attributing errors to the information each policy drops. *Informs us:* this shows that compaction matters in user-centric tool tasks. We add the simple baselines and an action-level error breakdown.
- **The Missing Boundary (Ying et al., 2026; arXiv:2609.11024).** *Found:* in a deterministic multi-turn environment, keeping control constraints during compaction gives 0% loss of control, while omitting them gives 87%. *Did not do:* compaction was a binary keep/omit ablation in a custom environment, not a comparison of realistic policies whose retention is unknown. *Informs us:* this motivates measuring unauthorized write actions as a secondary action-level DV.
- **The Compaction Cliff (Zerhoudi et al., 2026; arXiv:2608.22752).** *Found:* one frontier compactor keeps 53% of safety rules after one compaction round and 10% after five. *Did not do:* it measures rule retention as text and never checks whether the agent then takes a wrong action. *Informs us:* we measure the downstream action instead and log the number of compaction rounds per episode as a covariate.
- **An Empirical Study of Harness Design for Coding Agents (Fan et al., 2026; arXiv:2609.20804).** *Found:* across 176 matched settings on coding and terminal tasks, context management helps mainly by preventing overflow, and rule-based elision before summarization is the most efficient. *Did not do:* it covers coding only and does not attribute late-episode errors to lost instructions or IDs. *Informs us:* this supports matching the budget across policies and treating "preventing overflow" as a confound to control, not an outcome.

#### Research Questions/Hypotheses
- **RQ1:** At a matched history-token budget, do truncation, observation masking, LLM summarization and a masking→summary hybrid differ in write-action argument correctness and task success for user-facing tool agents?
  - **H1 (replication of the efficiency claim, falsifiable):** we expect LLM summarization **not** to beat observation masking on task success by more than 3 pp, while masking uses ≥25% fewer tokens per success. *"No"* = summarization beats masking by >5 pp with a 95% CI that excludes 0.
- **RQ2:** Does the effect of a compaction policy depend on the source of the information a write action needs?
  - **H2 (crossover):** we expect masking to raise the write-argument error rate on *tool-sourced* arguments by ≥10 pp relative to summarization, and summarization to raise it on *user-sourced* arguments by ≥10 pp relative to masking. *"No"* = the policy × source interaction is <5 pp, or both differences have the same sign.
- **RQ3:** Which policy has the lowest tokens per successful episode, and does the hybrid beat the best single policy?
  - **H3:** we expect the hybrid to match the best single policy's success (within 3 pp) at ≥10% fewer tokens per success. *"No"* = it costs more per success than masking.

#### Proposed System
We will build a tau2-bench agent whose message history passes through a pluggable **context manager** before every LLM call. The environment, tools, user simulator, policy documents and scoring all come from tau2-bench (airline and retail domains; MIT licence; pinned commit `96a3ef9`). The agent is a ReAct-style function-calling loop served with vLLM through LiteLLM. The system prompt and domain policy are pinned and never compacted, so the compaction policy acts only on dialogue and tool history.

```
user simulator (local LLM) ⇄ agent loop ──► context manager(policy, budget B) ──► LLM (vLLM / API)
                                    │                                              │
                                    └── tool calls ──► tau2 environment (DB) ◄─────┘
trace logger → per-call tokens, compaction events, tool calls → evaluator (DB match, write-arg errors by source)
```

This is an agent architecture evaluation:
- **Independent variable:** context-compaction policy with 5 levels, all enforcing the same history budget *B*.
  - L0 full history (no compaction; ceiling).
  - L1 truncation (drop the oldest messages; call/result pairs stay together).
  - L2 observation masking (replace tool outputs older than the last *M* with a placeholder).
  - L3 LLM summary (fold the oldest messages into a running summary of ≤512 tokens using the same model).
  - L4 hybrid (mask first, then summarize if still over *B*).
  - A lower-bound floor run (latest turn only) on a 50-task subset.
- **Baselines:** full history (L0, ceiling); simple heuristics (truncation L1, masking L2); no-memory floor (latest turn only); the strongest simple baseline for hypothesis tests is masking.
- **Controlled resources:**
  - Same model, decoding settings and *B* for all conditions.
  - Choose *B* from the L0 pilot so that compaction fires in ≥70% of episodes.
  - Log every prompt and completion token, including summarizer calls, and every compaction event. Tokens per success is an outcome, and compaction rounds is a covariate.
- **Environment:**
  - tau2-bench at a fixed commit and dataset version (pin it because of the July 2026 grading change).
  - Fixed task subset and seed list.
  - Temperature 0 for the agent and user simulator, with 3 seeds that vary the user simulator's sampling seed.
  - A pinned open-weight user simulator so the 3,000-episode sweep costs $0 in API fees, with a fidelity check against a hosted simulator on a subset.
  - All traces saved as JSONL.

**Primary DV: write-argument error rate by source (WAE_s), fully programmatic.**
- For each gold write action *g* in `evaluation_criteria.actions`, match the agent's write call with the same tool name (Hungarian matching on arguments when there are several).
- For each argument *a* of *g*, mark an error if the matched call is missing or its normalized value differs from gold.
- `WAE_s = Σ errors(a: src(a)=s) / Σ |{a: src(a)=s}|`, where `src(a)=user` if the gold value appears in the task's user-scenario instructions, else `tool`.
- Ground truth is tau2's gold action list, which replays to reward 1.0 on 38/38 tasks in our check.

**Secondary DVs:**
- Task success = DB-state match. We use only the programmatic DB component and airline's string-match COMMUNICATE check, and exclude retail's LLM-judged NL assertions from primary scoring.
- Unauthorized-write rate = write calls that match no gold action, per episode.
- Tokens (and $) per successful episode.

#### Study Design Sketch

| Component | Planned Design |
|---|---|
| Models | Agent: Qwen3-8B (Apache-2.0) as the primary model and Llama-3.1-8B-Instruct as a second family, both on a cluster GPU via vLLM. Hosted check: gpt-4.1-mini (pinned snapshot) as the agent on a 50-task subset under L0/L2/L3. User simulator: Qwen3-32B (AWQ, local, pinned), validated against gpt-4.1-mini as the user simulator on a subset. |
| Conditions / Baselines | L0 full history (ceiling) · L1 truncation · L2 observation masking · L3 LLM summary · L4 masking→summary hybrid · floor: latest turn only (50-task subset, 1 seed). |
| Tasks / Episodes | tau2-bench airline (50) + 50 stratified-random retail tasks = 100 tasks. Ground truth comes from tau2 gold actions and the final DB state; the offline replay check gave 38/38 = 1.0. Episodes: 5 conditions × 100 tasks × 3 seeds × 2 open models = 3,000. |
| Manipulated Factors | Compaction policy (5 levels) at a fixed history budget *B*. Measured moderator (not manipulated): source of each write argument, user turn or tool observation. Optional stretch: *B* ∈ {tight, loose} for the best 2 policies. |
| Controls | Pinned models, versions, tau2 commit and prompts; temperature 0; 3 seeds; identical *B*, pinned system/policy prompt and identical tool set in every condition; all tokens, including summarizer tokens, logged; compaction-round count used as a covariate; task as a random effect in the analysis (mixed-effects logistic regression, condition × source). |

**Cost arithmetic (API only; open-weight sweeps cost $0 in API fees).** Prices are an assumption to re-check on 10/20: gpt-4.1-mini at $0.40/M input and $1.60/M output.
- Hosted-agent check: 3 cond × 50 tasks × 1 seed × 1 model × 15 agent calls × 8K input tokens = 18.0M in → $7.20; 150 ep × 3K output = 0.45M → $0.72. Subtotal **$7.92**.
- User-simulator fidelity check: 2 cond × 50 tasks × 1 seed × 12 user calls × 2.5K in = 3.0M → $1.20; 1,200 calls × 100 out = 0.12M → $0.19. Subtotal **$1.39**.
- Total $9.31, ×2 for pilots and reruns = **$18.62 (19% of the $100 ceiling)**.
- GPU estimate: 3,000 ep × ~27 calls ≈ 81K calls, ≈ 0.5B prefill tokens, ≈ 20–30 A100-hours including the 32B user simulator.

#### For the team only

**1-week minimum viable experiment (run 10/27–11/3, before FP2 on 11/7)**
1. Qwen3-8B agent with Qwen3-32B user simulator. Run L0 on 20 tasks and record the distribution of peak history length, then set *B* to its 40th percentile.
2. Run L0, L2 and L3 × 50 tasks (25 airline + 25 retail) × 1 seed = 150 episodes.
3. Report success, WAE by source and tokens per success.
4. **Kill/adjust rule:** if compaction fires in <50% of episodes, lower *B*. If L0 success is <15%, switch the agent to xLAM-2-8b-fc-r (check its CC-BY-NC licence) or Qwen3-14B.

**Week-by-week plan, 10/20 → 12/12**

| Week of | Work | Deliverable |
|---|---|---|
| 10/20 | Pin tau2 commit and dataset version; vLLM serving for Qwen3-8B and Qwen3-32B; LiteLLM config; L0 pilot on 20 tasks; argument-source labeler; trace schema | — |
| 10/27 | Midterm 10/30 (light week). Implement L1–L3; run the MVE (150 episodes) | MVE numbers |
| 11/3 | Implement L4 and the floor condition; write FP2 related work and method using the MVE results | **FP2 11/7** |
| 11/10 | Hosted-agent check and user-simulator fidelity check; second model; matching-rule unit tests | — |
| 11/17 | End-to-end harness: config → run → evaluate → plots; dry run on 10 tasks × all conditions | **FP3 11/21** |
| 11/24 | Thanksgiving 11/27. Launch full sweep (3,000 episodes) on the cluster | — |
| 12/1 | Sweeps done by 12/5; mixed-effects analysis, bootstrap CIs, error taxonomy on 40 sampled failures | — |
| 12/8 | Paper and repo (configs, seeds, model versions, raw traces); slides | **FP4 12/12**, **FP5 12/14** |

**Module split (each owner must be able to walk through their module in FP7)**

| Module | Scope (target ≤300 lines each) | Owner |
|---|---|---|
| Data loader | tau2 task subset sampler with a fixed seed list; extract gold write actions; argument-source labeler (user vs. tool); unit tests on 10 hand-checked tasks | TBD |
| Memory/context policies | `ContextManager` interface; token counter; L1 truncation, L2 masking, L3 summary (prompt plus running-summary state), L4 hybrid; compaction-event logging | TBD |
| Agent loop | tau2 agent subclass that calls the ContextManager before each LLM call; vLLM/LiteLLM model configs; user-simulator config; seed handling; JSONL trace logger | TBD |
| Evaluation & analysis | DB-match reward (programmatic components only); WAE_s with Hungarian matching; unauthorized-write rate; tokens per success; mixed-effects regression and bootstrap; figures | TBD |

---

## 4. #2 and #3 (FP1 headings, condensed)

### #2 — C1: Same Memory, Different Shape: Does Memory Representation Format Change Tool-Argument Grounding?

**Research Track:** Memory and context (long-term memory → action utilization).

**Problem and Motivation:** Mem2ActBench shows that tool selection is nearly solved (TA 88–97% when the gold tool is given), while parameter F1 is only about 36. As frameworks get stronger, more failures become "retrieved but unused." The frameworks compared differ in write, retrieval and presentation all at once, so it is still unknown whether **how retrieved memory is represented** changes whether the agent binds it into the right argument. We hold the evidence content fixed and vary only its format. This is a counterfactual architecture evaluation.

**Research Gap:**
- *Mem2ActBench (Shen et al., ACL 2026; arXiv:2601.19935).* Found: memory frameworks fail mainly at parameter grounding. Did not do: no oracle-evidence or full-context control, and frameworks were compared as bundles. Informs us: we use its tasks and gold calls.
- *Fidelity Before Structure (An et al., 2025; arXiv:2601.00821).* Found: verbatim chunks beat extracted artifacts by 16–22 points on LoCoMo and LongMemEval. Did not do: QA only, scored with an LLM judge. Informs us: this gives a directional prediction to test in the action setting.
- *Diagnosing Retrieval vs. Utilization Bottlenecks (Yuan et al., 2026; arXiv:2603.02473).* Found: retrieval method dominates write strategy on LoCoMo QA. Did not do: no tool calls. Informs us: we fix retrieval to oracle so that only representation varies.
- *EconSkills (Quan et al., 2026; arXiv:2609.19523).* Found: parameterized skill prompts beat raw trajectories for procedural memory. Did not do: no test on episodic or user memory for argument binding. Informs us: we test the same format hypothesis on episodic/user memory.

**Research Questions/Hypotheses:** RQ: holding the evidence fixed, does the representation format change memory-grounded slot accuracy? H: a structured record (entity/attribute/value/session) beats raw utterance excerpts by ≥8 pp on *inferred* arguments, reversing the QA finding. "No" = raw ≥ record, or the difference is <3 pp.

**Proposed System (architecture evaluation):**
- **IV:** evidence format, one of: raw source utterances (`evolution_chain.source_text`); extracted NL facts (`.fact`); structured records (LLM-converted once, with the value string checked to appear in the source); record + verbatim quote (hybrid).
- **Baselines:** no memory · full history (evidence sessions plus random distractor sessions packed to 16K tokens) · BM25 top-k over turns · the oracle formats themselves form the ceiling.
- **Controls:** identical evidence items and token counts logged; gold tool given (as in the paper); 3 seeds that permute evidence order and distractor draw; temperature 0.
- **Environment:** offline single-call generation scored by exact match.
- **DV:** memory-grounded slot accuracy = exact normalized matches over arguments of type explicit or inferred (`grounding_info.type`); TA (exact match of the full call); hallucinated-default rate. All are programmatic against the gold `tool_call`.

| Component | Planned Design |
|---|---|
| Models | Qwen3-8B, Llama-3.1-8B-Instruct (local); gpt-4.1-mini (check) |
| Conditions / Baselines | 4 formats + no memory + full history + BM25 top-k = 7 |
| Tasks / Episodes | Mem2ActBench_small, 381 tasks with resolvable evidence; gold tool calls |
| Manipulated Factors | Evidence representation format |
| Controls | Same evidence content, gold tool supplied, temperature 0, 3 seeds, tokens logged |

**Reuse check (coordinator ran it):**
- Repo `github.com/Cantaloupe-M/Mem2ActBench` is MIT and the data loads.
- `Mem2ACTBench_small`: 400 tasks / 429 sessions (median 3,244 tokens, 12 turns). The full version has 558 tasks / 2,029 sessions.
- **No scorer ships with the repo.** It contains only the construction pipeline (`01_`–`05_*.py`), so we must write the exact-match TA/slot scorer (~50 lines).
- **Flags:**
  - 19 of 400 tasks cite evidence ids that are missing from the session pool. A third-party adapter reports 77; we did not reproduce that number.
  - 7 tasks have an empty `evolution_chain`.
  - Only 59/400 have chains of length ≥2.
  - 317 of 866 gold arguments (37%) are `default`-grounded, i.e. not from memory, so they must be excluded from memory DVs.

**Cost:** 381 tasks × 7 cond × 3 seeds × 1 hosted model × 1 call × ~3K avg input = 24.0M → $9.60; output 8,001 calls × 150 = 1.2M → $1.92; record conversion 600 × 500 = 0.3M → $0.15. Total $11.67 ×2 = **$23.34 (23%)**. The open-weight runs cost $0.

**Closest prior work and delta:** Fidelity Before Structure. Same representation swap, but at the level of exact tool arguments instead of judged QA answers. **Main risk:** with oracle evidence, slot accuracy may hit a ceiling. Mitigation: report formats under BM25 retrieval as well.

### #3 — C2: When Should Memory Stay Silent? Applicability Gates and Memory Over-Application in Tool Arguments

**Research Track:** Memory and context (memory → action utilization; secondary: safety).

**Problem and Motivation:** Memory helps only when it applies. An agent that fills a tool argument from memory when the current request overrides it takes the wrong action. Over-application has so far been measured with judges or in text responses. We build paired applicable/override variants of Mem2ActBench tasks, which give a **gold-argument, programmatic** measure of over- and under-application, and compare inference-time applicability gates.

**Research Gap:**
- *MemDrift (Dabas et al., 2026; arXiv:2605.24941).* Found: inapplicable memories pull tool parameters off target (judge score up to +3.6 on a 1–5 scale), and relevance prompts and filters reduce but do not remove the drift. Did not do: no gold arguments and no systematic comparison of gates.
- *OP-Bench (Hu et al., 2026; arXiv:2601.13722).* Found: over-personalization is widespread in responses, and Self-ReCheck filtering reduces it. Did not do: no actions.
- *MemCalib (Cao et al., 2026; arXiv:2609.24259).* Found: fixing over-use worsens under-use, and the reverse. Did not do: text only, with an RL fix. Informs us: we measure both error directions jointly.
- *Beyond Similarity / MemGate (Zhang et al., 2026; arXiv:2606.06054).* Found: a learned memory-admission gate reduces memory-induced threats. Did not do: no comparison against simple gates with exact argument scoring.

**Research Questions/Hypotheses:** RQ: which applicability gate minimizes over-application without increasing under-application? H: an LLM pre-filter cuts over-application by ≥10 pp vs. no gate but raises under-application by ≥5 pp, and scope tags reduce both. "No" = no gate differs from no-gate by ≥5 pp on over-application.

**Proposed System (benchmark + architecture evaluation):**
- **Construct:** appropriate non-use of memory.
- **Task generation:** templated. For tasks with ≥2 memory-grounded arguments, the query overrides argument *k* with *v′* and leaves argument *j* to memory. Programmatic validity check: *v′* is in the query and the old value is not.
- **Oracle:** gold = *v′* for *k* and the memory value for *j*.
- **IV:** gate, one of: none; relevance instruction; LLM pre-filter (+1 call); scope-tagged memory items.
- **DVs:**
  - Over-application = P(arg_k = memory value).
  - Under-application = P(arg_j ≠ memory value).
  - TA.

| Component | Planned Design |
|---|---|
| Models | Qwen3-8B, Llama-3.1-8B (local); gpt-4.1-mini (check) |
| Conditions / Baselines | 4 gates; plus no memory and oracle-only-applicable-memory as floor and ceiling |
| Tasks / Episodes | About 300 override variants plus their unmodified pairs from Mem2ActBench_small |
| Manipulated Factors | Applicability gate; variant type (override vs. applicable) |
| Controls | Same memory content and tokens logged; temperature 0; 3 seeds |

**Cost:** 300 tasks × 2 variants × 4 gates × 3 seeds × 1.25 calls avg × 2K = 18.0M → $7.20; output 9,000 calls × 150 = 1.35M → $2.16; variant generation 600 × 1K = 0.6M → $0.24. Total $9.60 ×2 = **$19.20 (19%)**.

**Closest prior work and delta:** MemDrift. We replace judge-scored deflection with gold-argument over- and under-application rates and compare four gates. **Main risk:** explicit overrides may be too easy, giving a near-zero over-application rate. Mitigation: if the no-gate pilot rate is <5%, switch to referential overrides ("the city where my sister lives", with both cities stored in memory).

---

## 5. Other survivors (5 lines each)

**C4: Invalidation structure × update policy (rank 4, 3.70)**
- Mechanism → manipulation → behavior: memory update policy {last-write-wins keyed overwrite, keyed revocation, write-time LLM adjudication, read-time adjudication} → invalidation type {explicit, implicit, dependent: a change to A invalidates B} → stale-argument rate and TA.
- Closest prior work: TEPA (2608.07429) revokes only on same-key contradiction and names dependent invalidation as unsolved. STALE (2605.06527) has implicit conflicts but scores judged text. Delta: invalidation type crossed with policy, scored at tool-argument level.
- Scores: F3 M5 N4 H3.
- Main risk: authoring dependent-invalidation chains on top of Mem2ActBench needs templates plus spot checks (~2 weeks).

**C7: Stale procedural memory under tool-schema drift (rank 5, 3.70)**
- Mechanism → manipulation → behavior: skill-memory form {none, raw trajectory, abstract workflow, parameterized skill} → schema drift {none, renamed argument, changed unit/default} → stale-schema call rate and success.
- Closest prior work: 2609.09774 is a 32-cell null result on one 8B model. Delta: adequately powered, programmatic stale-call DV.
- Scores: F3 M5 N4 H3.
- Main risk: needs a drift injector plus a skill store on BFCL multi-turn (2 modules).

**C3: Fallback, memory policy × controlled drift on Mem2ActBench (rank 6, 3.65)**
- Mechanism → manipulation → behavior: write/update policy {append-all, overwrite-by-attribute, recency-weighted retrieval, conflict-aware write-time adjudication}, at a matched 1K-token retrieved budget → injected drift {1 vs. 3 value changes} × {latest update in the last session vs. buried ≥5 sessions back} → stale-argument rate = arguments equal to a superseded value / drifted arguments (programmatic).
- Delta vs. STALE: exact tool-argument scoring instead of judged text, and policy as the IV. Delta vs. Memora/FAMA: one manipulated policy factor instead of system bundles, scored on actions instead of judged QA. Delta vs. TEPA/MERIT: a count × depth factorial on a public tool benchmark at matched budget.
- Scores: F4 M5 N2 H3. Main risk: TEPA already runs most of this; it is publishable only as a careful extension.
- Mem2ActBench status: see the #2 repo check. Only 59/400 native chains have length ≥2, so drift must be injected.

**C10: Compaction trigger at matched compaction count (rank 7, 3.65)**
- Mechanism → manipulation → behavior: compaction trigger {token budget, fixed interval, state-aware (after subtask completion)} → matched number of compactions → next-action error/repeat rate and success on AppWorld.
- Closest prior work: TRACE (2610.08722) is retrospective and could not test triggers. Delta: a prospective matched-count comparison.
- Scores: F3 M4 N4 H4.
- Main risk: AppWorld success for 8B agents is low (floor).

**C5: Deletion closure scope (rank 8, 3.45)**
- Mechanism → manipulation → behavior: deletion scope {raw record only, raw + re-consolidated summaries, dependency-aware purge, full reset} → forget requests → residual-action rate on the forgotten item vs. collateral success loss on unrelated tasks.
- Closest prior work: Bemula (2610.18052) scores with QA. 2609.04875 measures residue against a full reset. Delta: both outcomes measured jointly at action level.
- Scores: F3 M4 N4 H3.
- Main risk: needs a consolidating store and a forget-request generator.

**C9: Provenance-tagged summaries (rank 9, 3.45)**
- Mechanism → manipulation → behavior: compaction {masking, free summary, provenance-tagged summary, source-pruned summary} → AppWorld long tasks → rate of actions whose arguments are absent from any prior observation (string-match attribution) and success.
- Closest prior work: Source-Judged Compaction (2610.20927) tests pruning of one summary only. Delta: adds masking and provenance-tag levels.
- Scores: F3 M4 N3 H4.
- Main risk: that paper is 3 days old, so the chance of being scooped is high.

---

## 6. Rejected
- **C6: Consolidation schedule × drift rate.** Rejected by the **feasibility gate (F=2)**: it needs drift built into sequential ALFWorld/WebShop streams (a custom simulator) and long sequential runs that cannot be parallelized. **H=2** for the same reason. Closest prior work: 2605.12978.
- *(Not admitted to the pool)* The instructor's example as stated (append / overwrite / recency / conflict-aware policies on preference drift alone, with task success and stale errors) is **novelty = 1, a replication**, of TEPA (2608.07429), MERIT (2609.05441), STALE (2605.06527) and Memora/FAMA (2604.20006). C3 is the extended version of it.

---

## 7. Deferred to FP2/FP3
- **Judge validation:** #1 avoids judges in its primary DV. If retail NL assertions or an error taxonomy are reported, collect ≥50 human labels and report Cohen's κ against the judge.
- **Formal power analysis:** use MVE variance (task-level ICC) to confirm that 100 tasks × 3 seeds detects a 10 pp interaction; otherwise add retail tasks (114 available).
- **Deeper scoop search:** repeat the forward-citation check on 2508.21433 and 2601.18285 the week of FP2. Use OpenAlex or LibKey once authenticated, and check NeurIPS 2026 workshop papers.
- **Threats to validity:**
  - Open-weight user-simulator fidelity.
  - Argument-source labels assigned by string match; non-verbatim user paraphrases get labeled as "tool".
  - Budget *B* selected from pilot data.
  - Interaction between masking placeholders and model-specific prompting.
  - tau2 task-quality fixes (pin the version).
- **Repo logging requirements for FP4:**
  - Per call: prompt and completion tokens, model id and version, seed.
  - Per compaction event: tokens before and after, policy, round.
  - Full message history before and after each compaction.
  - All tool calls and results, final DB hash, and gold-matching output.
  - Configs and the tau2 commit.

---

## 8. Bibliography

Sorted by first author. Tag `verified-arxiv/openalex` means the title, first author and year were confirmed against the arXiv API (ACL Anthology for venue DOIs). LibKey was not authenticated, so **no** entry carries `verified-libkey`. arXiv DOIs follow `10.48550/arXiv.<id>`.

- Akewar, M. et al. (2026). *SafeCommit: Certifying When Memory-Grounded Agents May Safely Act.* arXiv:2608.04289. `verified-arxiv/openalex` — https://arxiv.org/abs/2608.04289
- An, T. et al. (2025). *Fidelity Before Structure: Verbatim Chunks Beat Lossy Artifact Extraction in Long-Conversation LLM Memory.* arXiv:2601.00821. `verified-arxiv/openalex` — https://arxiv.org/abs/2601.00821
- Barres, V. et al. (2025). *τ²-Bench: Evaluating Conversational Agents in a Dual-Control Environment.* arXiv:2506.07982. `verified-arxiv/openalex` — https://arxiv.org/abs/2506.07982
- Cao, R. et al. (2026). *MemCalib: Benchmarking and Optimizing Memory Use in LLM Agents.* arXiv:2609.24259. `verified-arxiv/openalex` — https://arxiv.org/abs/2609.24259
- Cao, Y. (2026). *Procedural Memory Under Change: Reuse and Interference in Controlled Web Tasks.* arXiv:2609.09774. `verified-arxiv/openalex` — https://arxiv.org/abs/2609.09774
- Chao, H. et al. (2026). *STALE: Can LLM Agents Know When Their Memories Are No Longer Valid?* arXiv:2605.06527. `verified-arxiv/openalex` — https://arxiv.org/abs/2605.06527
- Chen, Y. et al. (2026). *Explicit State Elicitation Is Not Enough: A Controlled Audit of Memory-Policy Classification.* arXiv:2608.17247. `verified-arxiv/openalex` — https://arxiv.org/abs/2608.17247
- Chhikara, P. et al. (2025). *Mem0: Building Production-Ready AI Agents with Scalable Long-Term Memory.* arXiv:2504.19413. `verified-arxiv/openalex` — https://arxiv.org/abs/2504.19413
- Dabas, M. et al. (2026). *Memory-Induced Tool-Drift in LLM Agents.* arXiv:2605.24941. `verified-arxiv/openalex` — https://arxiv.org/abs/2605.24941
- Dong, J. et al. (2026). *MemArbiter: Decision-Time Memory Arbitration for Long-Horizon LLM Agents.* arXiv:2608.02113. `verified-arxiv/openalex` — https://arxiv.org/abs/2608.02113
- Fan, R.-Z. et al. (2026). *An Empirical Study of Harness Design for Coding Agents.* arXiv:2609.20804. `verified-arxiv/openalex` — https://arxiv.org/abs/2609.20804
- Feng, Z. et al. (2026). *Know It, Act on It: Investigating Memory Utilization in LLM Personalization.* arXiv:2607.29433. `verified-arxiv/openalex` — https://arxiv.org/abs/2607.29433
- Franke, J.-P. et al. (2026). *Agent-Controlled Forgetting for Tool-Using Agents: Reversible Context Curation in Practice.* arXiv:2610.10590. `verified-arxiv/openalex` — https://arxiv.org/abs/2610.10590
- He, Z. et al. (2026). *MemoryArena: Benchmarking Agent Memory in Interdependent Multi-Session Agentic Tasks.* arXiv:2602.16313. `verified-arxiv/openalex` — https://arxiv.org/abs/2602.16313
- Hu, J. et al. (2026). *The Delegation Danger Band: Why Mid-Capability Sub-Agents Over-Trust Inherited Stale State.* arXiv:2610.00041. `verified-arxiv/openalex` — https://arxiv.org/abs/2610.00041
- Hu, Y. (Yuanzhe) et al. (2025). *Evaluating Memory in LLM Agents via Incremental Multi-Turn Interactions* (MemoryAgentBench). arXiv:2507.05257. `verified-arxiv/openalex` (ICLR 2026 venue not confirmed) — https://arxiv.org/abs/2507.05257
- Hu, Y. (Yulin) et al. (2026). *OP-Bench: Benchmarking Over-Personalization for Memory-Augmented Personalized Conversational Agents.* arXiv:2601.13722. `verified-arxiv/openalex` — https://arxiv.org/abs/2601.13722
- Hwang, U. et al. (2026). *Rethinking the Role of Tool Graph Memory in Multi-Turn Tool Use.* arXiv:2610.21571. `verified-arxiv/openalex` — https://arxiv.org/abs/2610.21571
- Kang, M. et al. (2025). *ACON: Optimizing Context Compression for Long-horizon LLM Agents.* arXiv:2510.00615. `verified-arxiv/openalex` (scout reports ICML 2026; not independently confirmed) — https://arxiv.org/abs/2510.00615
- Khan, S. et al. (2026). *Verified Detection and Prevention of Concurrency Anomalies in Multi-Agent Large Language Model Systems.* arXiv:2606.17182. `verified-arxiv/openalex` — https://arxiv.org/abs/2606.17182
- Lei et al. (2026). *Deployment-Time Memorization in Foundation-Model Agents.* arXiv:2606.10062. `verified-arxiv/openalex` (the arXiv API listed only the surname "Lei") — https://arxiv.org/abs/2606.10062
- Li, B. et al. (2026). *Remember, Verify, or Ask? Evaluating Memory Decisions at Reuse Time.* arXiv:2608.19564. `verified-arxiv/openalex` — https://arxiv.org/abs/2608.19564
- Li, X. et al. (2026). *MemTX: Transactional Belief Commit for Stateful Agent Memory.* arXiv:2607.23929. `verified-arxiv/openalex` — https://arxiv.org/abs/2607.23929
- Lindenbauer, T. et al. (2025). *The Complexity Trap: Simple Observation Masking Is as Efficient as LLM Summarization for Agent Context Management.* arXiv:2508.21433. `verified-arxiv/openalex` — https://arxiv.org/abs/2508.21433
- Liu, J. et al. (2026). *Lost in Implicit Routing: How LLM Agents Fail to Load Relevant Skills at Scale.* arXiv:2610.18522. `verified-arxiv/openalex` — https://arxiv.org/abs/2610.18522
- Long, X. et al. (2026). *MemTrace: Probing What Final Accuracy Misses in Long-Term Memory.* arXiv:2606.17328. `verified-arxiv/openalex` — https://arxiv.org/abs/2606.17328
- Margalit, Y. et al. (2026). *Governed Shared Memory for Multi-Agent LLM Systems.* arXiv:2606.24535. `verified-arxiv/openalex` — https://arxiv.org/abs/2606.24535
- Mehrotra, N. et al. (2026). *Dude, Where's My State? Execution Information Requirements for Stateful Agents.* arXiv:2609.32687. `verified-arxiv/openalex` — https://arxiv.org/abs/2609.32687
- Min, G. et al. (2026). *Prune the Summary, Not the History: Source-Judged Compaction for Long-Horizon Agents.* arXiv:2610.20927. `verified-arxiv/openalex` — https://arxiv.org/abs/2610.20927
- Mishra, S. et al. (2026). *When Does Memory Help? A Cost-Aware Evaluation of Long-Term Memory in Tool-Using LLM Agents* (MERIT). arXiv:2609.05441. `verified-arxiv/openalex` — https://arxiv.org/abs/2609.05441
- Packer, C. et al. (2023). *MemGPT: Towards LLMs as Operating Systems.* arXiv:2310.08560. `verified-arxiv/openalex` — https://arxiv.org/abs/2310.08560
- Pakhomov, E. et al. (2026). *Does an Agent's History Tell You When Compaction Will Hurt? A Modest, Bounded Effect on the TRACE Paired-Replay Corpus.* arXiv:2610.08722. `verified-arxiv/openalex` — https://arxiv.org/abs/2610.08722
- Park, J. S. et al. (2023). *Generative Agents: Interactive Simulacra of Human Behavior.* arXiv:2304.03442. `verified-arxiv/openalex` — https://arxiv.org/abs/2304.03442
- Piriyakulkij, W. T. et al. (2026). *Subagents vs Agent Skills: Executing Reusable Knowledge for Long-Horizon Agentic Tasks.* arXiv:2609.09233. `verified-arxiv/openalex` — https://arxiv.org/abs/2609.09233
- Quan, Y. et al. (2026). *EconSkills: Studying Skill Transfer and Retrieval for Web Agents on Live Economic Data.* arXiv:2609.19523. `verified-arxiv/openalex` — https://arxiv.org/abs/2609.19523
- Rathi, S. et al. (2026). *DolphinBench: Mapping the Pareto Frontier of Agent Memory.* arXiv:2609.24971. `verified-arxiv/openalex` — https://arxiv.org/abs/2609.24971
- Shen, Y. T. (Yi Ting) et al. (2026). *Revoked but Still Authoritative: An Empirical Study of Revocation Enforcement in Agent-Memory Systems.* arXiv:2609.08258. `verified-arxiv/openalex` — https://arxiv.org/abs/2609.08258
- Shen, Y. (Yiting) et al. (2026). *Mem2ActBench: A Benchmark for Evaluating Long-Term Memory Utilization in Task-Oriented Autonomous Agents.* ACL 2026 (long), DOI 10.18653/v1/2026.acl-long.370; arXiv:2601.19935. `verified-arxiv/openalex` — https://aclanthology.org/2026.acl-long.370/
- Spencer, Q. et al. (2026). *Ground Truth First: A Longitudinal Evaluation Instrument for Agent Memory, and the Tenure Crossover in Memory-Architecture Rankings.* arXiv:2607.21962. `verified-arxiv/openalex` — https://arxiv.org/abs/2607.21962
- Su, J. et al. (2026). *U-Fold: Dynamic Intent-Aware Context Folding for User-Centric Agents.* arXiv:2601.18285. `verified-arxiv/openalex` — https://arxiv.org/abs/2601.18285
- Sun, H. et al. (2026). *When Memory Updates but Behavior Does Not: Repairing Implicit Stale Dependencies in Personalized Agent Responses.* arXiv:2608.01619. `verified-arxiv/openalex` — https://arxiv.org/abs/2608.01619
- Sun, W. et al. (2025). *Scaling Long-Horizon LLM Agent via Context-Folding.* arXiv:2510.11967. `verified-arxiv/openalex` — https://arxiv.org/abs/2510.11967
- Tao, Z. et al. (2026). *MemConflict: Evaluating Long-Term Memory Systems Under Memory Conflicts.* arXiv:2605.20926. `verified-arxiv/openalex` — https://arxiv.org/abs/2605.20926
- Trivedi, H. et al. (2024). *AppWorld: A Controllable World of Apps and People for Benchmarking Interactive Coding Agents.* arXiv:2407.18901. `verified-arxiv/openalex` — https://arxiv.org/abs/2407.18901
- Uddin, M. N. et al. (2026). *From Recall to Forgetting: Benchmarking Long-Term Memory for Personalized Agents* (Memora/FAMA). Findings of ACL 2026, DOI 10.18653/v1/2026.findings-acl.1337; arXiv:2604.20006. `verified-arxiv/openalex` — https://aclanthology.org/2026.findings-acl.1337/
- Volkov, S. et al. (2026). *StateFuse: Deterministic Conflict-Preserving Memory for Multi-Agent Systems.* arXiv:2607.05844. `verified-arxiv/openalex` — https://arxiv.org/abs/2607.05844
- Wang, M. et al. (2026). *MemTrapBench: Benchmarking Cognitive Traps in LLM Memory Use.* arXiv:2608.20202. `verified-arxiv/openalex` — https://arxiv.org/abs/2608.20202
- Wang, Y. et al. (2026). *EvoMemBench: Benchmarking Agent Memory from a Self-Evolving Perspective.* arXiv:2605.18421. `verified-arxiv/openalex` — https://arxiv.org/abs/2605.18421
- Wang, Z. et al. (2026). *The Right Memory in the Wrong Context: Verifying Retrieval Admissibility in Long-Term Agent Memory.* arXiv:2610.07309. `verified-arxiv/openalex` — https://arxiv.org/abs/2610.07309
- Wu, D. et al. (2024). *LongMemEval: Benchmarking Chat Assistants on Long-Term Interactive Memory.* ICLR 2025; arXiv:2410.10813. `verified-arxiv/openalex` — https://arxiv.org/abs/2410.10813
- Xie, B. et al. (2026). *Can Agents Forget When Asked? A Benchmark for Memory Unlearning in LLM Agents* (Bemula). arXiv:2610.18052. `verified-arxiv/openalex` — https://arxiv.org/abs/2610.18052
- Xu, W. et al. (2025). *A-MEM: Agentic Memory for LLM Agents.* arXiv:2502.12110. `verified-arxiv/openalex` — https://arxiv.org/abs/2502.12110
- Yang, L. et al. (2026). *When Personal Memory Has No Single Answer: Evaluating LLM Agents under Irreducible Conflict* (TANGLE). arXiv:2608.13921. `verified-arxiv/openalex` — https://arxiv.org/abs/2608.13921
- Yao, C. et al. (2026). *Forgetting Without Restarting: Execution-State Unlearning for Stateful LLM Agents.* arXiv:2609.04875. `verified-arxiv/openalex` — https://arxiv.org/abs/2609.04875
- Yin, X. et al. (2026). *UserToolBench: A User-Profile-Hidden Benchmark for Personalized Decision Making in Tool-Use LLMs.* arXiv:2608.10042. `verified-arxiv/openalex` — https://arxiv.org/abs/2608.10042
- Ying, Z. et al. (2026). *The Missing Boundary: How Autonomous Agents Lose Control.* arXiv:2609.11024. `verified-arxiv/openalex` — https://arxiv.org/abs/2609.11024
- Yuan, B. et al. (2026). *Diagnosing Retrieval vs. Utilization Bottlenecks in LLM Agent Memory.* arXiv:2603.02473. `verified-arxiv/openalex` — https://arxiv.org/abs/2603.02473
- Zerhoudi, S. et al. (2026). *The Compaction Cliff in Long-Running AI Agent Memory.* arXiv:2608.22752. `verified-arxiv/openalex` — https://arxiv.org/abs/2608.22752
- Zhan, Q. et al. (2026). *When Memory Becomes Authority: Benchmarking Authority Collapse at the Memory Consolidation Boundary.* arXiv:2608.01679. `verified-arxiv/openalex` — https://arxiv.org/abs/2608.01679
- Zhang, D. et al. (2026). *Useful Memories Become Faulty When Continuously Updated by LLMs.* arXiv:2605.12978. `verified-arxiv/openalex` — https://arxiv.org/abs/2605.12978
- Zhang, J. et al. (2026). *Beyond Similarity: Trustworthy Memory Search for Personal AI Agents* (MemGate). arXiv:2606.06054. `verified-arxiv/openalex` — https://arxiv.org/abs/2606.06054
- Zhao, Y. et al. (2026). *ShardMemo: Scope-Before-Routing for Agentic Memory Retrieval.* arXiv:2601.21545. `verified-arxiv/openalex` — https://arxiv.org/abs/2601.21545
- Zhou, Y. et al. (2026). *TEPA: Revoking Stale Memories for Conflict-Robust Language Agents.* arXiv:2608.07429. `verified-arxiv/openalex` — https://arxiv.org/abs/2608.07429

### ⚠️ Unverified (novelty context only; do not cite as gap evidence)
- *Context Rot* (Chroma technical report, 2025-07-14), research.trychroma.com/context-rot. A web report whose page lists no authors. `unverified`
- *MemScope / "Deletion Is Not Forgetting"*, SSRN abstract_id=7428966. Seen by the S1 scout on SSRN only. `unverified`
- writeitai/remember-stack PR #187: a third-party claim that 77/400 Mem2ActBench tasks lack session linkage. Our own check found 19. `unverified`
- arXiv:2609.32459 (context compression and subagents hurting SWE repository generation) and arXiv:2610.14774 (ProgAgent). The S3 scout saw these only in arXiv listings; the coordinator did not resolve them. `unverified`
