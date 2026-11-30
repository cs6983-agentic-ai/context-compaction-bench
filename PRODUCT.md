# Product
<!-- impeccable:product-schema 1 -->

Scope: the demo (`demo/`), not the research harness.

## Platform
web

## Stack
Static HTML/CSS/JS, no build step, no network; must open from `file://` (no GPU or server on
demo day). `make demo-build` generates `demo/data.js` from the runs in the Makefile's `DEMO_RUNS`.

## Users
Graduate CS students (CS6983 Agentic AI): watching a live presentation, or browsing alone.
They know LLMs and agents, not this study's harness, policies or τ²-bench.

## Product Purpose
Show, on real recorded runs, what a tool-using agent (Qwen3.5-9B) loses when its context is
compacted, and what follows: re-fetches, wrong or extra writes, failed tasks. Success: the
viewer understands the five policies, sees the failure modes, and trusts nothing is staged.

## Operating Context
τ²-bench airline task 7 under L0–L4 × r ∈ {0.3, 0.5, 0.7} (13 conditions), seeds 1–3.

## Capabilities and Constraints
- Replay only; no live model.
- Outcome totals cover task 7 only (per condition across seeds, per seed across conditions).
  Don't pick showcase tasks from the full sweep.
- The harness does not label hallucination; the demo must not claim it does.

## Product Principles
1. Nothing staged: every on-screen fact traces to a trace and passes the build's checks.
2. One run is an anecdote: show seed-to-seed variation.
3. Plain words, cut hard: each step has one thing to look at.
4. Keyboard-first, offline, readable on a projector; meaning never by colour alone.
