# Product
<!-- impeccable:product-schema 1 -->

Scope: this record covers the **demo** surface (`demo/`), not the research harness.
Facts marked *(inferred)* came from the user's brief of 2026-11-26 and the repository while
the user was away; confirm or correct them.

## Platform
web

## Stack
Static HTML/CSS/JS, no build step, no network at runtime; must open from `file://`
(user requirement: offline-safe demo with no GPU or server on demo day). Data is a generated
`demo/data.js` built by `demo/build_data.py` from recorded sweep traces.

## Users
- **Presenter** (the student team) driving the page live in front of an audience, narrating
  each step; needs keyboard control and moments that are easy to explain.
- **Audience**: the course professor and classmates/reviewers (CS6983 Agentic AI) watching on a
  projector or screen share *(inferred)*. They know LLMs and agents but not this study's
  harness, policies, or τ²-bench.

## Product Purpose
Show, on real recorded runs, what happens to a tool-using agent (Qwen3.5-9B) when its context
is compacted: which messages a policy removes, what the model saw afterwards, and the
consequences: re-fetching records it already had, wrong or extra writes, failing the task.
Success: the audience understands the five policies and can see the failure modes with their
own eyes, and trusts that nothing on screen is staged.

## Positioning
Every view on screen is the exact context the model received, rebuilt by the study's own
harness and checked against the hash logged during the run; repeat counts equal the study's
re-lookup measure. No other explainer of context compaction can show the model's literal
working memory before and after each cut.

## Operating Context
Live academic demo, presented by the team; venue undecided (in person, remote, or recorded).
The presenter steps through one τ²-bench airline customer-service task (task 7: cancel two
reservations, upgrade first, list remaining flights) under policies L0–L4 and r ∈ {0.3, 0.5,
0.7}, across runs (DeltaAI seed 2 = analysed; Delta A40 seed 1 = cross-check, not pooled).

## Capabilities and Constraints
- Replay only (user decision 2026-11-26): no live model in this stage.
- **Stay blind** (user decision 2026-11-26): no aggregate outcomes by condition (pass rates,
  repeat counts or write labels per policy across tasks). Individual example episodes only.
- Policies: L0 none · L1 truncate oldest · L2 hide old tool outputs (then truncate) ·
  L3 summarize everything old into a running summary · L4 hide tool outputs + summarize them.
  Compaction fires when the visible history passes budget B and cuts to r·B.
- The harness does not label hallucination; the demo must not claim it does.

## Evidence on Hand
Recorded traces in the fp4 worktree's `results/` (read-only). Per episode: messages, tool
calls, compaction events with dropped/masked/summarized indices, summaries, token counts,
reward, write labels. No testimonials, benchmarks or aggregate results may be shown.

## Product Principles
1. Nothing staged: every on-screen fact traces to a recorded trace and the harness's checks.
2. One run is an anecdote: say so, and show seed-to-seed variation where it exists.
3. Explainable in a sentence per step: each beat has one thing to look at.
4. The presenter is in control: keyboard-first, no surprises, works offline.

## Accessibility & Inclusion
Readable from the back of a room on a projector *(inferred)*: large type, strong contrast,
meaning never carried by colour alone.
