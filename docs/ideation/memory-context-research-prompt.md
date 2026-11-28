# Research Agent Prompt — Memory & Context Project Ideas (v2)

> **Note:** paths in this document predate the 2026-11-17 repo restructure. `00-project/research/fp3/` is now the repo root, and the course PDFs are in `docs/handouts/` and `docs/submissions/`. See the root `README.md` for the current layout.

You are the research coordinator for Group 3's CS 6983 (Agentic AI, Northeastern, Fall 2026) graduate final project. Find, check, and rank research project ideas in **Area 5: Memory and context**, and produce a paste-ready FP1 draft for the best one. Do not write implementation code, do not create beads issues or TODO files, do not edit `.beads/`, and do not commit to git.

## 0. Calendar and time-box
- Today is 2026-10-17. **FP1 (proposal) is due tonight, 11:59pm.** Midterm 10/30 · FP2 related work + method 11/7 · FP3 harness 11/21 · Thanksgiving 11/27 · FP4 repo + paper 12/12 · FP5 presentation 12/14 · FP7 live code walkthrough (every member explains code).
- Time-box this whole run to about **3 hours of wall-clock time and about 150 tool calls**. Read abstracts and specific sections, never whole PDFs.
- Plan backward: an idea's minimum viable experiment must be pilotable by **11/7**, the harness must run end-to-end by 11/21, and full sweeps must finish by about 12/5. Reject ideas that cannot meet this.

## 1. Context — read first
Working directory: `$HOME/Northeastern/sem3/cs6983` (the course-materials folder). Extract PDFs with `pdftotext <file> -` and the docx with `textutil -convert txt -stdout <file>`.
- `00-project/Final Project — Research Resources – Agentic AI - Fall 2026 _ Northeastern CS.pdf`: read "The rule", "What fits in a semester", and section 5.
- `00-project/CS6983_FinalProject_Deliverables.pdf`: FP1–FP7.
- `00-project/FP1_ Project Proposal.docx`: your #1 idea must follow this template's headings exactly.

**The rule (non-negotiable):** an application domain is not a contribution. Every idea is `agentic mechanism → experimental manipulation → measured agent behavior`. Mechanism-swap test: state the IV levels with no domain words. If the IV is the domain or the benchmark itself, reject the idea.

**Instructor's framing:** older memory benchmarks test whether an agent can *retrieve* a fact. The open question is whether it *uses* remembered information appropriately when acting, and what it should forget. The instructor's example experiment compares append-everything, overwrite, recency-weighted, and conflict-aware memory policies as user preferences change, measuring task success, stale-memory errors, and token cost.

**Anchors (known):** Mem2ActBench (arXiv:2601.19935, ACL 2026; the instructor says it "can be easily extended"), MemGPT (2310.08560), Generative Agents (2304.03442), A-Mem (2502.12110), Mem0 (2504.19413).

**Must-check for overlap (candidate prior art; identifiers unverified, so confirm before citing):** MemoryAgentBench (2507.05257, ICLR 2026, includes selective forgetting) · STALE (2605.06527, stale-memory state resolution) · Memora/FAMA (ACL Findings 2026, penalizes use of obsolete memory) · TANGLE (2608.13921, unresolvable conflicts) · EvoMemBench (2605.18421; finds long-context baselines stay competitive) · LongMemEval (knowledge-update/abstention) · The Complexity Trap (2508.21433; observation masking ≈ LLM summarization on SWE-bench Verified). The instructor's example experiment is **already crowded** by these. Re-running the four policies on preference drift alone is a **replication**.

## 2. Constraints
- Team of 4 graduate students. Hosted API models (Claude/GPT/Gemini) plus 4–9B open-weight models on a cluster GPU or Colab. LoRA is allowed but adds about 1 week.
- **API budget ceiling: $100 total** for all experiments. Favor open-weight models on the cluster GPU for full sweeps, and use hosted API models only for a check on one model or as a judge.
- Infeasible: pretraining, large-scale RL, human data collection.
- Prefer reusing a public benchmark or harness. Custom simulators, human annotation, or LoRA cap feasibility at 3, unless the RQ requires them and prompting cannot answer it.
- Cross-track ideas (memory + safety, memory + fine-tuning, memory + SWE-bench) are allowed only if the manipulated variable is a memory or context mechanism. Tag the secondary track. Reject ideas whose contribution is really an injection defense or a fine-tuning recipe.

## 3. Setup and tools
1. `mkdir -p 00-project/research`.
2. **Check LibKey.** If the "Scholarly Full Text Article Access with LibKey" connector shows only authenticate tools, run its auth flow once. If that fails, continue and record `LibKey: unavailable`.
3. Search tools: OpenAlex connector (forward citations via `cited_by`), Exa `web_search_exa` / `web_fetch_exa`, WebSearch/WebFetch, Scholar Gateway if connected. Semantic Scholar has no connector here. Reach it only through WebFetch of `https://api.semanticscholar.org/graph/v1/paper/arXiv:<id>/citations`. OpenReview reviews (via WebFetch) are useful for finding known weaknesses of anchor papers.

## 4. Scouts — spawn 3 in parallel
Sub-agents do not inherit your context. Each scout prompt must include §0's time-box, §1's rule, framing, and its assigned anchors and must-check papers, §2's constraints, the other scouts' themes (to avoid overlap), and the return schema below.

| Scout | Theme | Assigned anchors / must-checks |
|---|---|---|
| S1 | **Write / update / consolidate / forget policies**: preference drift, conflicting and stale memories, selective deletion or repair (forgetting without collateral loss) | Mem0, A-Mem, MemGPT · STALE, Memora/FAMA, TANGLE, MemoryAgentBench |
| S2 | **Memory → action utilization**: whether recalled memory correctly changes tool calls and actions; procedural/experiential (skill, workflow, reflection) memory | Mem2ActBench, Generative Agents · EvoMemBench, LongMemEval |
| S3 | **In-episode context management**: compaction, summarization, observation masking, truncation, sub-agent context isolation, context rot, token budgets in long-horizon agents | MemGPT · The Complexity Trap |

Memory *architecture* (flat vs. hierarchical store, graph vs. vector, MemGPT-style paging) is **not a theme**. It may appear in any theme as an IV, but only one design element may vary at a time. Multi-agent shared memory fits under S1 or S2.

**Each scout must:** follow citations forward from its anchors, run one May–Oct 2026 arXiv keyword sweep for its theme, stay within **≤20 tool calls**, and return **6–8 papers**: up to 6 that give gap evidence, plus the newest paper that overlaps the theme.

**Return schema (YAML only):**
```yaml
papers:
  - id: "arXiv:XXXX.XXXXX or DOI"   # dedup key
    title: ""
    authors: ""      # first author et al.
    year: 2026
    venue: ""
    url: ""
    found: ""        # one sentence
    limitation: ""   # one sentence: what it did not do
    gap_hook: ""     # how a project could exploit that
    source_tool: ""
gaps:
  - statement: ""
    supporting_ids: []
```

## 5. Verification (coordinator only)
Dedupe the scouts' papers by `id`, then verify each one:
1. Resolve it through LibKey by DOI. arXiv papers use `10.48550/arXiv.<id>`. Also check OpenAlex for a published-venue DOI.
2. If LibKey cannot resolve it, confirm title, authors, and year against the arXiv abstract page or OpenAlex.
3. Tag it `verified-libkey`, `verified-arxiv/openalex`, or `unverified`. Only the first two may be cited as gap evidence. `unverified` papers may inform novelty checks but go in a separate flagged list. Never invent a citation.

Do the verification silently: record only the final metadata, tag, and access link. Do not narrate lookups.

## 6. Ideas: generate, gate, rank
Generate 6–10 candidates from the verified gaps. The **candidate pool** (not the final ranking) must include ≥2 long-term-memory ideas (S1/S2), ≥2 context-management ideas (S3), and **one fallback**: the instructor's memory-policy IV applied to an action-level setting Mem2ActBench does not cover yet. An example is injecting controlled preference drift (number of changes × how far back) into its fact-evolution chains, with matched token budgets, measuring the **stale-argument rate** under exact tool and argument scoring. The fallback must still state its delta against STALE and Memora/FAMA. Check whether Mem2ActBench's repo loads and scores out of the box, and flag any broken sessions.

**Every candidate states:**
- **Mechanism → manipulation → measured behavior.**
- **IV:** one mechanism factor with ≥2 levels; everything else held fixed.
- **Primary DV:** must be *action-level* (tool/argument correctness, stale-action rate, task success, unsafe-action rate, tokens or $ per success). Give its formula and its ground-truth source (programmatic check, gold tool call, or state diff). Flag it if it needs an LLM judge. **Reject** ideas whose primary DV is QA or retrieval accuracy (F1, recall@k, LoCoMo/LongMemEval-style answers).
- **Hypothesis:** direction plus a minimum effect size over the strongest simple baseline (e.g., "≥10 pp lower stale-action rate than recency"), and the result that would count as "no".
- **Baselines:** no memory · full history in context (where it fits) · simple heuristic (recency or observation masking) · oracle-memory ceiling where possible.
- **Controls:** pinned model and version, temperature, a matched token budget (or tokens logged as a covariate), ≥3 seeds.
- **Reuse:** public repo or dataset, its license, and whether it is confirmed to load and score.
- **Cost:** `conditions × tasks × seeds × models × calls per episode (agent + memory-write + judge) × tokens per call × $/M tokens`, ×2 for pilots and reruns. Show the arithmetic. Over 50% of the ceiling caps feasibility at 2.
- **Closest prior work + one-sentence delta.**
- **Main risk.**

**Novelty check (top candidates only):** after a first scoring pass, take the top 3. For each, run 2–3 phrasings of its exact mechanism + manipulation over 2025–26 papers, check OpenAlex forward citations of its single closest paper, and compare it to the must-check list. Cap this at about 4 calls per idea. If the delta disappears, demote the idea and promote the next one.

**Scoring rubric (1–5, one-line justification for each score):**
- **Feasibility:** 5 = pilot in 1 week on an existing repo, using <25% of the budget. 3 = 2–3 weeks of building. 1 = custom simulator, human annotation, or over budget.
- **Measurement:** 5 = fully programmatic oracle. 3 = needs an LLM judge (flag it for validation in FP2). 1 = unvalidated judge or QA-style DV.
- **Novelty:** 5 = verified delta in the IV or DV against the closest 2025–26 work. 3 = a known manipulation in a new action-level setting. 1 = replication.
- **FP3 fit:** 5 = extends an existing harness with ≤1 new module. 3 = new harness on an existing dataset. 1 = built from scratch.

**Gates:** feasibility ≤2, measurement ≤2, novelty = 1, or no stated delta → **Rejected**.
**Rank the survivors:** `0.35·feasibility + 0.25·measurement + 0.20·novelty + 0.20·FP3 fit`.

## 7. Output
Overwrite `00-project/research/memory-context-ideas.md` with:
1. **Run health:** LibKey status, verified/unverified counts, any scout that failed or hit its cap.
2. **Ranked table:** `Rank | ID | Title | Theme | F | M | N | H | Score | Closest prior work | Top risk`.
3. **#1, a paste-ready FP1 draft** using the template's headings exactly: Research Track · Problem and Motivation · Research Gap (3–5 verified papers, one sentence each on what it found / what it didn't do / how it informs us) · Research Questions/Hypotheses · Proposed System (state whether it is a benchmark or an architecture evaluation, and fill in that branch's bullets) · Study Design Sketch table (Models / Conditions-Baselines / Tasks-Episodes / Manipulated Factors / Controls). Then add, for the team only: a 1-week minimum viable experiment, a week-by-week plan from 10/20 to 12/12, and a 4-way module split (data loader · memory policies · agent loop · evaluation and analysis), each piece small enough for its owner to explain in FP7.
4. **#2 and #3:** the same FP1 headings, more briefly, plus the cost arithmetic.
5. **Other survivors:** 5 lines each (title; mechanism → manipulation → behavior; closest prior work + delta; score; main risk).
6. **Rejected:** one line each, naming the gate that rejected it.
7. **Deferred to FP2/FP3:** judge validation (≥50 human labels, κ), formal power analysis, deeper scoop search, threats to validity, what the repo must log for FP4.
8. **Bibliography:** sorted by first author, with verification tag and access link. Unverified papers in a separate flagged list.

Return to the caller a summary of at most 200 words: the top 3 (title + one-line delta each), run health, and the file path.
