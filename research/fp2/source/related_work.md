## 1 Related Work

### 1.1 Context management for long-horizon agents

Agents that act over many turns must keep their prompt within a token budget, and three families of policy have emerged:
- **Removal without rewriting:** truncating old turns, or masking old tool observations with a placeholder. Production APIs now ship masking as tool-result clearing (Anthropic, 2025).
- **Rewriting into a summary:** with a fixed prompt (X. Wu et al., 2025; OpenAI, 2026) or with a learned compressor or memory state (Kang et al., 2025; Z. Zhou et al., 2025).
- **Agent-controlled:** the agent decides what to fold, evict or archive (Packer et al., 2023; W. Sun et al., 2025; Franke, 2026).

Controlled comparisons come almost entirely from coding and search. On SWE-bench Verified, Lindenbauer et al. (2025) found that observation masking halved the raw agent's cost while matching LLM summarization's solve rate, and that a mask-then-summarize hybrid saved a further 7–11%. Across 176 matched coding settings, R.-Z. Fan et al. (2026) found that context management helps mainly by preventing overflow, and that rule-based elision before summarization is the most efficient design. Later studies qualify these results. Masking's benefit depends on the model's regime (H. Zhang et al., 2026), fewer tokens do not always mean lower latency (Satish et al., 2026), and history predicts poorly when compaction will hurt (Pakhomov & Nijkamp, 2026).

Lindenbauer et al. (2025) note that long, verbose tool outputs favour masking, so their result "may not generalize" to domains with more succinct interactions. User-facing service tasks are such a domain: observations are short, and a sizeable share of write arguments is also stated by the customer in the dialogue. U-Fold (Su et al., 2026) shows that summary-based folding loses fine-grained user constraints on τ-bench and τ²-bench. It compares only against summarization baselines, however, and reports only pass rate. Two concurrent papers come closest:
- J. Yao et al. (2026) test, offline on recorded τ-bench trajectories, whether compacted states keep the identifiers a later call needs. They examine only tool-sourced IDs.
- Ho et al. (2026) show on τ²-bench that dropping the turns that carry tool results collapses success to 0%.

Neither compares budget-matched truncation, masking and summarization in live episodes, and neither attributes action errors to where the needed information came from.

### 1.2 What compaction and summarization lose

Recent work separates three ways a summary fails.

**Omission accumulates.** A production compactor keeps 53% of safety rules after one round and 10% after five (Zerhoudi et al., 2026). LLM summaries keep at most 16% of recurring task details, against 79% for mechanical extraction (R. Sun et al., 2026). Verbatim conversation chunks beat LLM-extracted memory by 16–22 points (An, 2025). Repeated rewriting erodes detail (Q. Zhang et al., 2025) and can push memory below a no-memory baseline (D. Zhang et al., 2026).

**Summaries add content.** Min and Chen (2026) trace 83% of failed runs to an action that executes a summary entry no environment output supports. False approvals in handoff summaries cause unauthorized actions (Chu, 2026). Flattening typed messages before summarizing erases who said what (Dabirsiaghi, 2026).

**Retention does not guarantee correct use.** Most post-compaction rule violations occur while the rule is still in context (Zha et al., 2026). Omitting control constraints during compaction raises loss of control from 0% to 87% (Ying et al., 2026). Agents recover dropped state only through extra retrieval calls (S. Liu, 2026). Full history is also an imperfect reference: models use mid-context information poorly (N. F. Liu et al., 2023) and degrade over multi-turn conversation (Laban et al., 2025).

Most of this evidence measures retained text, or tracks rules rather than the data a write needs, and it comes from coding, synthetic or memory-QA settings. In a service dialogue the asymmetry is sharper. A tool-sourced ID can be looked up again, but a user-stated constraint the agent no longer sees can be recovered only by asking the user again. Masking and summarization should therefore fail on different arguments.

### 1.3 Evaluating user-facing tool agents

τ-bench put an LLM-simulated user, a domain policy and stateful tools in one loop. It scored the final database state and introduced pass^k reliability (S. Yao et al., 2024). τ²-bench re-verified the airline and retail domains (Barres et al., 2025). Related benchmarks score finer units:
- required milestones and forbidden "minefields" in ToolSandbox (Lu et al., 2024);
- per-turn state checks in BFCL (Patil et al., 2025);
- collateral damage in AppWorld (Trivedi et al., 2024).

These benchmarks rest on the user simulator. τ²-bench's own annotation found simulator errors in 47% of airline and 40% of retail conversations (Barres et al., 2025). Changing only the simulator moves agent success by 9–15 points (Seshadri et al., 2026; Jain & Sandhu, 2026), and LLM users disclose information earlier than humans do (X. Zhou et al., 2026). We therefore hold the simulator fixed and report contrasts within it.

Memory benchmarks increasingly score what the agent does with memory: parameter grounding (Shen et al., 2026), acting on retrieved values, which happens only 55% of the time (S. Mishra & Mishra, 2026), and interdependent multi-session tasks (He et al., 2026). All of them evaluate memory stores or whole agents. None varies only the in-episode compaction policy at matched budgets.

Single τ-bench and τ²-bench conversations are short, so a study that stresses context must lengthen them. Two routes exist:
- **Concatenating sessions.** Long-memory benchmarks pad one user's history with filler sessions (D. Wu et al., 2024). MemoryArena argues that streams of independent tasks lack the cross-session dependencies that make memory matter (He et al., 2026).
- **Lengthening one episode with realistic tool data.** U-Fold's context-inflated VitaBench settings have tools return redundant records as noisy distractors, which "better reflects real deployments" (Su et al., 2026). BFCL's long-context category adds large volumes of extraneous records (Patil et al., 2025).

We take the second route. Each episode serves one customer whose full account is loaded into context, so the added history consists of the customer's own records rather than unrelated tasks.

### 1.4 Action-level and provenance-aware evaluation

Final-success metrics hide which actions failed. Kirgis et al. (2026) found defects in 25 of 50 τ-bench airline tasks. Error taxonomies separate omitted calls from wrong-argument calls (Kokane et al., 2024) and trace most parameter failures to their input sources (Xiong et al., 2025). On τ-bench, wrong arguments or information cause about 55% of gpt-4o retail failures, and agents sometimes omit requests made early in the conversation (S. Yao et al., 2024; V. Mishra et al., 2025). These analyses, however, were run after the fact on unmanipulated runs. Memory research has moved to the same unit: individual facts, where failing systems usually had the evidence within reach (Long et al., 2026), and preferences that agents recall but do not act on (Feng et al., 2026).

Provenance of values in agent actions has been studied mainly for security. CaMeL and FIDES track data flow and taint to enforce policy (Debenedetti et al., 2025; Costa et al., 2025). Agent-Sentry records, for each argument, a source set and a verbatim, derived or generated tag (Sequeira et al., 2026); this is the closest analogue to our user / tool / both / derived labels. PACT argues that the argument is the right unit of provenance and that inferring provenance is the hard step (L. Fan et al., 2026). A recent survey finds no benchmark that evaluates the full provenance chain of agent actions (Y. Wang et al., 2026). For label validation, we follow trace-annotation practice that reports κ (Cemri et al., 2025) and the 0.8 threshold that Artstein and Poesio (2008) recommend. We know of no work that uses argument provenance as a measured moderator of how a context policy changes actions.

### 1.5 Scope and gap

Persistent memory systems store and retrieve information across sessions (Park et al., 2023; Chhikara et al., 2025; Xu et al., 2025) and are evaluated mainly by recall (D. Wu et al., 2024; Hu et al., 2025). We keep no cross-episode store. We vary only how the live trajectory is shrunk to fit a budget.

Prior work establishes three things:
- in coding, masking matches summarization;
- summaries drop and invent content;
- compaction matters on user-facing benchmarks.

It does not establish which realistic policy causes which action error when the decisive value came from the user, a tool or both, or how that changes with the budget. Our method targets that gap.
