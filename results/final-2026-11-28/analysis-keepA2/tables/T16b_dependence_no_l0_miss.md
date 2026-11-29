**Dependence subset without the writes L0 missed (not preregistered; review R3-3; no verdicts): T16 and the T15 share with every gold write whose L0-run write is missing dropped, for every condition, and its leaves from both sums of the share (sweep L0 episodes, ratio of sums, %). The framing stays T15's; the column shows what this share would give. This subset still conditions on L0's outcome, in L0's favour, so its Pi1 is not an effect of compaction either. Contrasts in pp, unadjusted p; a replicate that draws no task with a subset write for one of the conditions is undefined, and CI and p use the others (Replicates; range-test p needs them all). Sensitivity: A2 blocks kept.**

| ID | Statistic | Scope | r | Estimate (pp; share %) | 95% CI | p (unadj.) | Test | Episodes | Writes | Leaves in subset | Framing (check) | Replicates | Seeds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| share | dependence leaf share, L0 episodes | all |  | 1.8 | [0.8, 2.8] |  | ratio of sums | 387 |  | 43 of 2443 | cost of recovering compacted state |  | 1,2,3 |
| share | dependence leaf share, L0 episodes | airline |  | 3.4 | [1.2, 5.1] |  | ratio of sums | 78 |  | 26 of 770 |  |  | 1,2,3 |
| share | dependence leaf share, L0 episodes | retail |  | 1.0 | [0.1, 2.2] |  | ratio of sums | 309 |  | 17 of 1673 |  |  | 1,2,3 |
| A1 | L3 - L2 | all | 0.3 | 0.0 | [-17.4, 18.8] | 1.000 | two-sided | 32 | 42 |  |  |  | 1,2,3 |
| A2 | L3 - L2 | all | 0.5 | 12.5 | [0.0, 33.3] | 0.284 | two-sided | 32 | 42 |  |  |  | 1,2,3 |
| A3 | L3 - L2 | all | 0.7 | 0.0 | [-28.6, 25.0] | 1.000 | two-sided | 32 | 42 |  |  |  | 1,2,3 |
| A4 | gap: max - min of L1-L4 | all | 0.3 | 0.0 | [0.0, 21.4] | 1.000 | range test | 64 | 84 |  |  |  | 1,2,3 |
| A5 | gap: max - min of L1-L4 | all | 0.5 | 18.8 | [7.1, 41.7] | 0.317 | range test | 64 | 84 |  |  |  | 1,2,3 |
| A6 | gap: max - min of L1-L4 | all | 0.7 | 25.0 | [14.3, 58.9] | 0.348 | range test | 64 | 84 |  |  |  | 1,2,3 |
| A7 | gap(0.3) - gap(0.7) | all | 0.3 vs 0.7 | -25.0 | [-50.0, -5.0] | 0.042 | two-sided | 128 | 168 |  |  |  | 1,2,3 |
| A8 | L4 - best single of L1-L3 | all | pooled | -10.4 | [-23.8, 0.0] | 0.065 | two-sided | 192 | 252 |  |  |  | 1,2,3 |
| A8 | L4 - best single of L1-L3 | all | 0.3 | 0.0 | [-17.4, 0.0] | 1.000 | two-sided | 64 | 84 |  |  |  | 1,2,3 |
| A8 | L4 - best single of L1-L3 | all | 0.5 | -6.2 | [-27.8, 16.7] | 0.820 | two-sided | 64 | 84 |  |  |  | 1,2,3 |
| A8 | L4 - best single of L1-L3 | all | 0.7 | -25.0 | [-55.6, -14.3] | 0.003 | two-sided | 64 | 84 |  |  |  | 1,2,3 |
| E1 | L3 - L2 (H1a margin statistic) | all | 0.5 | 12.5 | [0.0, 33.3] | 0.598 | one-sided margin, H0: δ ≥ +10 pp | 32 | 42 |  |  |  | 1,2,3 |
| E2 | best single - L4 (H4 shortfall) | all | pooled | 10.4 | [0.0, 23.8] | 0.540 | one-sided margin, H0: δ ≥ +10 pp | 192 | 252 |  |  |  | 1,2,3 |
| Pi1 | L0 - L1 (precondition contrast) | all | 0.3 | 18.8 | [-13.3, 50.0] | 0.315 | two-sided | 32 | 42 |  |  |  | 1,2,3 |
| A1 | L3 - L2 | airline | 0.3 | 0.0 | [0.0, 0.0] | 1.000 | two-sided | 18 | 26 |  |  |  | 1,2,3 |
| A2 | L3 - L2 | airline | 0.5 | 0.0 | [0.0, 0.0] | 1.000 | two-sided | 18 | 26 |  |  |  | 1,2,3 |
| A3 | L3 - L2 | airline | 0.7 | 11.1 | [-33.3, 50.0] | 0.774 | two-sided | 18 | 26 |  |  |  | 1,2,3 |
| A4 | gap: max - min of L1-L4 | airline | 0.3 | 0.0 | [0.0, 0.0] | 1.000 | range test | 36 | 52 |  |  |  | 1,2,3 |
| A5 | gap: max - min of L1-L4 | airline | 0.5 | 0.0 | [0.0, 0.0] | 1.000 | range test | 36 | 52 |  |  |  | 1,2,3 |
| A6 | gap: max - min of L1-L4 | airline | 0.7 | 33.3 | [11.1, 71.4] | 0.162 | range test | 36 | 52 |  |  |  | 1,2,3 |
| A7 | gap(0.3) - gap(0.7) | airline | 0.3 vs 0.7 | -33.3 | [-71.4, -11.1] | 0.030 | two-sided | 72 | 104 |  |  |  | 1,2,3 |
| A8 | L4 - best single of L1-L3 | airline | pooled | -11.1 | [-23.8, -3.7] | 0.030 | two-sided | 108 | 156 |  |  |  | 1,2,3 |
| A8 | L4 - best single of L1-L3 | airline | 0.3 | 0.0 | [0.0, 0.0] | 1.000 | two-sided | 36 | 52 |  |  |  | 1,2,3 |
| A8 | L4 - best single of L1-L3 | airline | 0.5 | 0.0 | [0.0, 0.0] | 1.000 | two-sided | 36 | 52 |  |  |  | 1,2,3 |
| A8 | L4 - best single of L1-L3 | airline | 0.7 | -33.3 | [-71.4, -11.1] | 0.030 | two-sided | 36 | 52 |  |  |  | 1,2,3 |
| E1 | L3 - L2 (H1a margin statistic) | airline | 0.5 | 0.0 | [0.0, 0.0] | <0.001 | one-sided margin, H0: δ ≥ +10 pp | 18 | 26 |  |  |  | 1,2,3 |
| E2 | best single - L4 (H4 shortfall) | airline | pooled | 11.1 | [3.7, 23.8] | 0.702 | one-sided margin, H0: δ ≥ +10 pp | 108 | 156 |  |  |  | 1,2,3 |
| Pi1 | L0 - L1 (precondition contrast) | airline | 0.3 | 55.6 | [28.6, 83.3] | 0.009 | two-sided | 18 | 26 |  |  |  | 1,2,3 |
| A1 | L3 - L2 | retail | 0.3 | 0.0 | [-50.0, 50.0] | 1.000 | two-sided | 14 | 16 |  |  | 1997 of 2000 | 1,2,3 |
| A2 | L3 - L2 | retail | 0.5 | 28.6 | [0.0, 75.0] | 0.281 | two-sided | 14 | 16 |  |  | 1997 of 2000 | 1,2,3 |
| A3 | L3 - L2 | retail | 0.7 | -14.3 | [-50.0, 0.0] | 0.704 | two-sided | 14 | 16 |  |  | 1997 of 2000 | 1,2,3 |
| A4 | gap: max - min of L1-L4 | retail | 0.3 | 0.0 | [0.0, 50.0] |  | range test | 28 | 32 |  |  | 1997 of 2000 | 1,2,3 |
| A5 | gap: max - min of L1-L4 | retail | 0.5 | 42.9 | [25.0, 100.0] |  | range test | 28 | 32 |  |  | 1997 of 2000 | 1,2,3 |
| A6 | gap: max - min of L1-L4 | retail | 0.7 | 28.6 | [0.0, 100.0] |  | range test | 28 | 32 |  |  | 1997 of 2000 | 1,2,3 |
| A7 | gap(0.3) - gap(0.7) | retail | 0.3 vs 0.7 | -28.6 | [-82.0, 14.3] | 0.397 | two-sided | 56 | 64 |  |  | 1997 of 2000 | 1,2,3 |
| A8 | L4 - best single of L1-L3 | retail | pooled | -9.5 | [-33.3, 15.0] | 0.476 | two-sided | 84 | 96 |  |  | 1997 of 2000 | 1,2,3 |
| A8 | L4 - best single of L1-L3 | retail | 0.3 | 0.0 | [-50.0, 0.0] | 1.000 | two-sided | 28 | 32 |  |  | 1997 of 2000 | 1,2,3 |
| A8 | L4 - best single of L1-L3 | retail | 0.5 | -14.3 | [-60.0, 50.0] | 0.818 | two-sided | 28 | 32 |  |  | 1997 of 2000 | 1,2,3 |
| A8 | L4 - best single of L1-L3 | retail | 0.7 | -28.6 | [-100.0, 0.0] | 0.118 | two-sided | 28 | 32 |  |  | 1997 of 2000 | 1,2,3 |
| E1 | L3 - L2 (H1a margin statistic) | retail | 0.5 | 28.6 | [0.0, 75.0] | 0.845 | one-sided margin, H0: δ ≥ +10 pp | 14 | 16 |  |  | 1997 of 2000 | 1,2,3 |
| E2 | best single - L4 (H4 shortfall) | retail | pooled | 9.5 | [-15.0, 33.3] | 0.528 | one-sided margin, H0: δ ≥ +10 pp | 84 | 96 |  |  | 1997 of 2000 | 1,2,3 |
| Pi1 | L0 - L1 (precondition contrast) | retail | 0.3 | -28.6 | [-62.5, 0.0] | 0.264 | two-sided | 14 | 16 |  |  | 1997 of 2000 | 1,2,3 |
