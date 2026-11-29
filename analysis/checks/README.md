# analysis/checks

Small, reproducible checks over the committed seed folders. Each backs a number that the paper
(`paper/fp4/main.tex`) or `docs/DEVIATIONS.md` states by hand because it is not a macro in
`numbers.tex`. They are descriptive: no pre-registered rule reads them (the analysis is
`analysis/study`, frozen by `docs/PROTOCOL-FREEZE.md`). Each module's docstring defines its
counts. Each reads only `<run>/eval/*.csv` (or, for `count_fold`, `<run>/episodes/` traces) and
`analysis/study/exclusions.json`. The CSV checks drop the same episodes as the primary analysis
(A2 blocks included; `--keep-a2` keeps them). Tests: `tests/test_count_fold.py` and
`tests/test_paper_checks.py`, on synthetic data.

In the table, `$RUNS` stands for the three final seed folders, written out in full:

```
--run results/2026-11-25-core-qwen3.5-9b-seed1-dtai --run results/2026-11-25-core-qwen3.5-9b-seed2 --run results/2026-11-26-core-qwen3.5-9b-seed3-dtai
```

| Check | Command | Paper sentence it backs | Output fields → paper value (seeds 1–3) |
|---|---|---|---|
| `count_fold` | `uv run python -m analysis.checks.count_fold $RUNS` | §Method, L4 Hybrid: "4,375 of 4,956 live agent tool-call messages under L4 (88%) carried text, and 1,857 of these texts (median 63 tokens) were folded, in 940 of 2,228 L4 rounds". §Limitations, L4: "accompanies 88% of live tool calls (1,857 such texts folded)" | `pooled` line: `text` 4375, `calls` 4956, `text_share` 0.8828, `folded` 1857, `tok_median` 63, `rounds_fold_text` 940, `fired` 2228. All L4 traces, A2 blocks included, as the paper says |
| `agreement` | `uv run python -m analysis.checks.agreement $RUNS` | §Measures, Accuracy and reward: "coincide in 96.6% of the 4,810 analysed episodes (96.4% with task success) … Of the 163 disagreements, 157 have every write correct but reward 0: 32 hit the step cap …, 118 made an extra write and 7 hit the item-order bug. The other 6 have reward 1 …" | `n_episodes` 4810, `agree_db_pct` 96.61, `agree_success_pct` 96.4, `disagree_db` 163, `acc1_reward0` 157, `categories`: `step_cap` 32, `extra_write` 118, `item_order_bug` 7, `acc_lt1_reward1` 6, `other` 0. `step_cap_with_extra` 13 is in the source comment |
| `agreement` (seeds 1+2) | `uv run python -m analysis.checks.agreement --run results/2026-11-25-core-qwen3.5-9b-seed1-dtai --run results/2026-11-25-core-qwen3.5-9b-seed2` | §Results, Interim look: "the verdicts table, last column; 3,198 episodes" | `n_episodes` 3198 (= `n_episodes` in `results/interim-2026-11-27-seeds12/analysis-primary/scope.json`) |
| `later_writes` | `uv run python -m analysis.checks.later_writes $RUNS` | §Measures, Later writes: "45 correct writes in 38 episodes of seeds 1–3, e.g. airline task 37 under L4 and 23 under L3 and L4" | `n_writes` 45, `n_episodes` 38; `episodes` lists `airline_37_L4_r0.7_s2`, `airline_23_L3_r0.7_s2` and `airline_23_L4_r0.5_s2` |
| `decision_timing` | `uv run python -m analysis.checks.decision_timing $RUNS --show retail_110_L3_r0.3_s1` | §Measures, Decision timing: "lacks its value in view far more often than an issued one (37% against 1% for correct writes, L1–L4)" and the example "retail task 110, L3, r = 0.3" | `by_label.missing.not_in_view_pct` 36.53 (1,249 of 1,968 in view), `by_label.correct.not_in_view_pct` 1.35 (4,591 of 4,654). `show`: `first_round_call` 2; the correct `modify_pending_order_items` has `decision_call` 5 and `under_pressure` true |

`count_fold` also backs the D20 correction in `docs/DEVIATIONS.md`. The source comment next to
each number in `main.tex` gives its exact command.
