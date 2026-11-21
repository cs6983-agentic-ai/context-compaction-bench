# Annotation tooling (`analysis/annotate/`) — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:test-driven-development. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** the sheets, HTML context packets, agreement statistics and guidelines that teammates use to hand-label (1) a 150-leaf sample of the instruction-level provenance labels, (2) 40 sampled failures into an error taxonomy, (3) 20 episodes for simulator errors. Ticket `fp4-1ey.4` (SHOULD). We build the tools; teammates label.

**Spec:** `docs/superpowers/specs/2026-11-19-fp4-design.md` §6.12; FP2 `paper/fp2/method.md` §2.5 "Label validation", §2.6 (40 failures), §2.7 (20-episode simulator spot-check); PREREG draft §11 rule 3 (gold defects found by annotation are decided on a task packet).

**Architecture:** layer 3 tooling; reads the τ² clone (leaves) or a run's eval CSVs + episode files (failures, spot-check). No network, no LLM.
- `analysis/annotate/annotate.py`: sampling, packets, sheets, κ, adjudication.
- `analysis/annotate/__main__.py`: CLI `python -m analysis.annotate {leaves,failures,spotcheck,kappa}`.
- `analysis/annotate/GUIDELINES.md`: what each label means, how to use packets, file naming, where to commit.
- Leaf labels come from `provenance.instruction_labels(domain, task, episode.effective_gold_writes(...))` over `episode.study_tasks` (the same call `run_eval` makes, so `(domain, task, gold_index, leaf_index)` joins `leaves.csv`). κ reuses `analysis/study/stats.py` `cohen_kappa` / `confusion_matrix`. Failure and spot-check packets link to `harness.viewer` pages generated next to them.

## Decisions
| # | Decision | Choice |
|---|---|---|
| 1 | Leaf population | High-information leaves of the 129 study tasks' effective gold writes (low-information leaves are excluded from every provenance analysis, so they need no validation): 1,058 leaves = tool 880 (855 preload, 25 fetched), both 150 (16 of them paraphrase-only), user 14, derived 14. |
| 2 | Leaf strata (mutually exclusive, first match) and fixed quotas (150) | `paraphrase` (user_fuzzy) 16 (all), `derived` 14 (all), `user` 14 (all), `both` 46, `tool-fetched` 10, `tool-preload` 50. A shortfall (only in tests or after exclusions) goes to the stratum with the most unsampled leaves. |
| 3 | Blindness | `annotators/sheet.csv` carries no automatic label, flag, tool source or stratum; items are shuffled (seeded) before ids `L001…` are given, so order leaks no stratum. The key (`key.csv`) sits outside `annotators/`. |
| 4 | Leaf packet | Instructions; the gold write as a leaf table with the target row marked; every read output the labeler searched, verbatim: preload (in order), gold-trajectory reads (writes interleaved, as `provenance.tool_outputs`), airline flight searches. Showing all of them leaks nothing (the labeler's whole search space). |
| 5 | Annotator columns (leaves) | `label` ∈ user/tool/both/derived, `paraphrase` ∈ yes/no (customer gives the value only in another form; blank = no), `gold_defect` (optional), `notes`. |
| 6 | κ | Per category one-vs-rest (`cohen_kappa` on the 2×2), plus overall K×K, for A–B, A–labeler, B–labeler; plus `paraphrase` (binary). A category is flagged `fully hand-label` if either annotator–labeler κ < 0.8 or is undefined (NaN, conservative). Adjudication sheet: every item where any two of A, B, labeler differ. |
| 7 | Failure unit and sample | An episode with `success == 0` in `eval/episodes.csv`; 40 drawn evenly over policies L0–L4 (8 each), shortfall redistributed; seeded. |
| 8 | Error codes | FP2/spec name no codes; 11 **proposed** codes F01–F11 (GUIDELINES.md), one primary per failure + optional secondary, plus a `context_loss` yes/no/unclear flag. |
| 9 | Spot-check | 20 episodes from `eval/episodes.csv`, 10 per domain (shortfall redistributed), seeded; packet = user-scenario instructions + the dialogue's text turns + viewer link. |
| 10 | Seeds, determinism | Default seed 20261207 (as `stats.weights`); sorted inputs, no timestamps; same inputs → identical bytes. |
| 11 | Escaping | Every task, record and trace string through `html.escape(quote=True)`; no `<script>`. |

## Tasks
- [ ] T1 `stratum`, `allocate` (quotas with shortfall redistribution), `sample_leaves` (seeded, shuffled ids), blind sheet + key writers (synthetic rows).
- [ ] T2 leaf packets: `reachable_outputs` (verbatim outputs; leaf_values of them equal `provenance.tool_outputs`), `leaf_packet` HTML (escaping), `build_leaf_sample` on real tasks; `leaves` CLI.
- [ ] T3 κ + adjudication: read/validate label sheets, per-category κ (known matrix), flags, adjudication CSV; `kappa` CLI.
- [ ] T4 failures: sample from eval CSVs, packets (gold-write table, wrong leaves, agent writes, viewer link); `failures` CLI on the fake run (`tests/run_eval_fakes.build_run`).
- [ ] T5 spot-check sheet + packets; `spotcheck` CLI on the fake run.
- [ ] T6 GUIDELINES.md (labels with examples, packets, file naming, where to commit); test that every code and label in the code is documented.
- [ ] T7 generate the real 150-leaf sample into the session scratchpad (not committed).
