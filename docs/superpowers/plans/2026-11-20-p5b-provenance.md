# P5b: Instruction-level provenance labeler and CustomerIndex — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:test-driven-development. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** port the feasibility provenance labeler into the evaluator, so every gold-write leaf
carries the method's *instruction-level* label (user / tool / both / derived, flags `user_fuzzy`
and `low_info`, and a tool source preload / fetched), reproducing
`analysis/feasibility/out/provenance.json` exactly. Add a `CustomerIndex` (the task customer's
records in the initial DB) for same-customer confusion later.

**Architecture:** one new module, `harness/evaluation/provenance.py` (layer 2, spec §5):
- pure text matching (no τ²): `norm_text`, `norm_num`, `text_index`, `in_text`, `leaf_values`,
  `is_low_info`, `label_leaf`;
- τ²-backed labeler (τ² imported lazily): `instructions_text`, `tool_outputs`,
  `instruction_labels`, plus `domain_report` (the summary block of `provenance.json`);
- `CustomerIndex.build(domain, db, user_id)` over a plain-dict DB;
- `episode_labels(sim, gold, cutoffs)`: signature and docstring only (per-episode labels need the
  trace work in P2).

**Spec:** `docs/superpowers/specs/2026-11-19-fp4-design.md` §6.10 Provenance, Same-customer
confusion; §14 (regression). Method: `paper/fp2/method.md` "Argument error by provenance".
Reference: `analysis/feasibility/scripts/provenance.py` + `common.py` (not modified).
Ticket: provenance half of `fp4-5e8.2`.

**Out of scope:** per-episode labels (dialogue / record-only / derived), the L0-run join,
provenance at episode end for missing writes, the confusion measures themselves, the Q4
`tool_output_tokens_cl100k` block of `provenance.json` (token sizes, not provenance; needs tiktoken).

**Environment fact (checked):** running the reference script in this worktree's venv reproduces
`provenance.json` byte for byte, and `harness.episode._resolve_user_id` returns the same customer as
`common.task_user_id` for every task with a gold write, so the port can reuse the harness resolver
and preload recipe.

---

## Design decisions

| # | Decision | Choice |
|---|---|---|
| 1 | Leaves | From `matching.compare_args(gold_args, None)` — the same leaves, order and `arg` join key as `leaves.csv` (already asserted equal to the reference `flatten_args`). Each row also carries `gold_index`, `leaf_index`, `leaf` (path), so labels join `leaves.csv` 1:1 |
| 2 | Normalization | Text matching keeps the reference's own normalization (lower-case, whitespace collapsed, `#` stripped, numbers canonicalized to ≤ 2 dp, word boundaries). It is a *containment* test in free text, not leaf equality, so it cannot reuse `matching.norm_scalar`; reproducing the reference requires it verbatim. `CustomerIndex` compares leaf values and does reuse `norm_scalar` |
| 3 | Label names | Method names: instruction-level `user` / `tool` / `both` / `derived`; `tool_source` ∈ `preload` / `fetched` / `None`; flags `user_exact`, `user_fuzzy`, `low_info`, `in_tool_gold_reads`, `in_tool` (reference fields kept) |
| 4 | Tool outputs | Reference definition: gold-trajectory reads executed in order with the writes interleaved, plus records reachable from the customer on the initial DB (= the harness preload: profile, reservations / orders + their products) and, airline, direct and one-stop searches on the gold legs' airports and dates |
| 5 | Tool source | `preload` if the value occurs in a preload output, else `fetched` if it occurs in any other tool output (gold reads after writes, flight searches), else `None`. Checked against the method's counts on effective gold (airline high-info: 25 tool-only and 9 both fetched; retail: 0 and 6) |
| 6 | Effective gold | `instruction_labels(domain, task, gold=None)` labels `gold` (default: all gold writes, as the reference); the tool outputs always replay the full gold trajectory. The evaluator passes `effective_gold_writes`, so `gold_index` equals `leaves.csv`'s |
| 7 | CustomerIndex | Records of the customer in the initial DB: reservations (airline) / orders (retail), payment methods, and (retail) every variant of the products in the customer's orders. Maps each normalized scalar leaf value to the set of records holding it |

---

## Tasks

### Task 1: text matching (pure)
**Files:** create `harness/evaluation/provenance.py`; test `tests/test_provenance.py`.
- [ ] Failing tests: `norm_num` (commas, `$`, `500.0` → `500`); exact match with word boundaries
  and `#`; numbers match only as whole numbers; booleans never match; fuzzy dates ("May 26",
  "26 may", "5/26", "tomorrow" for 2024-05-16), enums with `_` → space / hyphen; `leaf_values`
  takes keys and values, adds `num:` keys, strips `#`; `is_low_info`; `label_leaf` labels.
- [ ] Run, confirm `ModuleNotFoundError`.
- [ ] Implement.
- [ ] `uv run pytest -q` green; commit.

### Task 2: instruction-level labeler + regression
**Files:** modify `harness/evaluation/provenance.py`; test `tests/test_provenance_tau2.py`.
- [ ] Failing tests: `instruction_labels` + `domain_report` reproduce every domain block of
  `provenance.json` exactly (rows projected to the reference fields; summaries, examples, fuzzy
  examples); rows join `compare_args` leaves 1:1; effective gold drops excluded writes and keeps
  `gold_index` aligned with `effective_gold_writes`; tool-source counts equal the method's.
- [ ] Run, confirm failure.
- [ ] Implement `instructions_text`, `tool_outputs`, `instruction_labels`, `domain_report`.
- [ ] `uv run pytest -q` green; commit.

### Task 3: CustomerIndex
**Files:** modify `harness/evaluation/provenance.py`; tests in `tests/test_provenance.py` (dict DB)
and `tests/test_provenance_tau2.py` (real DB).
- [ ] Failing tests: tiny dict DBs (airline, retail): records, value → records lookup with
  `norm_scalar` (`"500"` = `500.0`), other customers' records excluded; real retail customer: every
  order, payment method and order-product variant is indexed.
- [ ] Implement `CustomerIndex.build(domain, db, user_id)` and `customer_index(domain, task)`.
- [ ] `uv run pytest -q` green; commit.

### Task 4: per-episode signature
- [ ] Add `episode_labels(sim, gold, cutoffs)` with docstring (labels `dialogue` / `record-only` /
  `derived`; cutoff = message index of the matched write call, `None` = episode end for a missing
  write) raising `NotImplementedError`; commit with Task 3 or alone.
