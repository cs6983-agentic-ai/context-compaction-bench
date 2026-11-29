**Accuracy contrasts restricted to the dependence subset (PREREG §8 item 5; no verdicts): gold writes with a high-information value last visible > 4k tokens before the write in the L0 run. Unadjusted p (margin p one-sided for E1, E2). The subset is selected on the L0 run's own outcome (a missing write is timed at the episode's last call, so writes L0 missed are far likelier to be in it), so a contrast with L0 in it (Pi1) regresses to the mean against L0 and is not an effect of compaction; T16b drops the writes L0 missed. Sensitivity: A2 blocks kept.**

| ID | Contrast | Scope | r | Estimate (pp) | 95% CI (pp) | p (unadj.) | Test | Episodes | Writes | Seeds |
|---|---|---|---|---|---|---|---|---|---|---|
| A1 | L3 - L2 | all | 0.3 | -2.2 | [-14.5, 10.3] | 0.789 | two-sided | 90 | 104 | 1,2,3 |
| A2 | L3 - L2 | all | 0.5 | 16.7 | [1.0, 33.3] | 0.046 | two-sided | 90 | 104 | 1,2,3 |
| A3 | L3 - L2 | all | 0.7 | -7.8 | [-25.0, 8.8] | 0.409 | two-sided | 90 | 104 | 1,2,3 |
| A4 | gap: max - min of L1-L4 | all | 0.3 | 7.8 | [3.0, 22.4] | 0.609 | range test | 180 | 208 | 1,2,3 |
| A5 | gap: max - min of L1-L4 | all | 0.5 | 22.2 | [11.1, 40.2] | 0.045 | range test | 180 | 208 | 1,2,3 |
| A6 | gap: max - min of L1-L4 | all | 0.7 | 20.0 | [9.6, 37.0] | 0.153 | range test | 180 | 208 | 1,2,3 |
| A7 | gap(0.3) - gap(0.7) | all | 0.3 vs 0.7 | -12.2 | [-26.7, 6.1] | 0.204 | two-sided | 360 | 416 | 1,2,3 |
| A8 | L4 - best single of L1-L3 | all | pooled | -9.3 | [-18.5, -2.3] | 0.012 | two-sided | 540 | 624 | 1,2,3 |
| A8 | L4 - best single of L1-L3 | all | 0.3 | 2.2 | [-11.6, 11.9] | 1.000 | two-sided | 180 | 208 | 1,2,3 |
| A8 | L4 - best single of L1-L3 | all | 0.5 | -20.0 | [-38.7, -2.0] | 0.037 | two-sided | 180 | 208 | 1,2,3 |
| A8 | L4 - best single of L1-L3 | all | 0.7 | -20.0 | [-36.1, -7.0] | 0.007 | two-sided | 180 | 208 | 1,2,3 |
| E1 | L3 - L2 (H1a margin statistic) | all | 0.5 | 16.7 | [1.0, 33.3] | 0.794 | one-sided margin, H0: δ ≥ +10 pp | 90 | 104 | 1,2,3 |
| E2 | best single - L4 (H4 shortfall) | all | pooled | 9.3 | [2.3, 18.5] | 0.509 | one-sided margin, H0: δ ≥ +10 pp | 540 | 624 | 1,2,3 |
| Pi1 | L0 - L1 (precondition contrast) | all | 0.3 | -7.8 | [-23.1, 6.4] | 0.341 | two-sided | 90 | 104 | 1,2,3 |
| A1 | L3 - L2 | airline | 0.3 | -3.3 | [-10.7, 0.0] | 0.751 | two-sided | 30 | 40 | 1,2,3 |
| A2 | L3 - L2 | airline | 0.5 | 6.7 | [0.0, 20.0] | 0.735 | two-sided | 30 | 40 | 1,2,3 |
| A3 | L3 - L2 | airline | 0.7 | 0.0 | [-36.4, 30.0] | 1.000 | two-sided | 30 | 40 | 1,2,3 |
| A4 | gap: max - min of L1-L4 | airline | 0.3 | 3.3 | [0.0, 10.7] | 0.520 | range test | 60 | 80 | 1,2,3 |
| A5 | gap: max - min of L1-L4 | airline | 0.5 | 16.7 | [0.0, 36.4] | 0.111 | range test | 60 | 80 | 1,2,3 |
| A6 | gap: max - min of L1-L4 | airline | 0.7 | 16.7 | [6.7, 50.0] | 0.496 | range test | 60 | 80 | 1,2,3 |
| A7 | gap(0.3) - gap(0.7) | airline | 0.3 vs 0.7 | -13.3 | [-46.7, 0.0] | 0.045 | two-sided | 120 | 160 | 1,2,3 |
| A8 | L4 - best single of L1-L3 | airline | pooled | -8.9 | [-19.0, -4.8] | <0.001 | two-sided | 180 | 240 | 1,2,3 |
| A8 | L4 - best single of L1-L3 | airline | 0.3 | 0.0 | [0.0, 0.0] | 1.000 | two-sided | 60 | 80 | 1,2,3 |
| A8 | L4 - best single of L1-L3 | airline | 0.5 | -16.7 | [-36.4, 0.0] | 0.080 | two-sided | 60 | 80 | 1,2,3 |
| A8 | L4 - best single of L1-L3 | airline | 0.7 | -13.3 | [-46.2, 0.0] | 0.101 | two-sided | 60 | 80 | 1,2,3 |
| E1 | L3 - L2 (H1a margin statistic) | airline | 0.5 | 6.7 | [0.0, 20.0] | 0.290 | one-sided margin, H0: δ ≥ +10 pp | 30 | 40 | 1,2,3 |
| E2 | best single - L4 (H4 shortfall) | airline | pooled | 8.9 | [4.8, 19.0] | 0.620 | one-sided margin, H0: δ ≥ +10 pp | 180 | 240 | 1,2,3 |
| Pi1 | L0 - L1 (precondition contrast) | airline | 0.3 | 33.3 | [12.5, 55.6] | 0.009 | two-sided | 30 | 40 | 1,2,3 |
| A1 | L3 - L2 | retail | 0.3 | -1.7 | [-20.7, 16.1] | 0.932 | two-sided | 60 | 64 | 1,2,3 |
| A2 | L3 - L2 | retail | 0.5 | 21.7 | [-1.3, 45.0] | 0.072 | two-sided | 60 | 64 | 1,2,3 |
| A3 | L3 - L2 | retail | 0.7 | -11.7 | [-30.8, 7.9] | 0.282 | two-sided | 60 | 64 | 1,2,3 |
| A4 | gap: max - min of L1-L4 | retail | 0.3 | 10.0 | [4.1, 33.3] | 0.712 | range test | 120 | 128 | 1,2,3 |
| A5 | gap: max - min of L1-L4 | retail | 0.5 | 25.0 | [11.1, 50.0] | 0.146 | range test | 120 | 128 | 1,2,3 |
| A6 | gap: max - min of L1-L4 | retail | 0.7 | 23.3 | [9.5, 48.3] | 0.227 | range test | 120 | 128 | 1,2,3 |
| A7 | gap(0.3) - gap(0.7) | retail | 0.3 vs 0.7 | -13.3 | [-34.6, 12.5] | 0.366 | two-sided | 240 | 256 | 1,2,3 |
| A8 | L4 - best single of L1-L3 | retail | pooled | -9.4 | [-23.2, 0.0] | 0.064 | two-sided | 360 | 384 | 1,2,3 |
| A8 | L4 - best single of L1-L3 | retail | 0.3 | 3.3 | [-17.4, 16.7] | 1.000 | two-sided | 120 | 128 | 1,2,3 |
| A8 | L4 - best single of L1-L3 | retail | 0.5 | -21.7 | [-47.7, 4.3] | 0.132 | two-sided | 120 | 128 | 1,2,3 |
| A8 | L4 - best single of L1-L3 | retail | 0.7 | -23.3 | [-47.4, -6.7] | 0.016 | two-sided | 120 | 128 | 1,2,3 |
| E1 | L3 - L2 (H1a margin statistic) | retail | 0.5 | 21.7 | [-1.3, 45.0] | 0.840 | one-sided margin, H0: δ ≥ +10 pp | 60 | 64 | 1,2,3 |
| E2 | best single - L4 (H4 shortfall) | retail | pooled | 9.4 | [0.0, 23.2] | 0.542 | one-sided margin, H0: δ ≥ +10 pp | 360 | 384 | 1,2,3 |
| Pi1 | L0 - L1 (precondition contrast) | retail | 0.3 | -28.3 | [-46.6, -13.0] | <0.001 | two-sided | 60 | 64 | 1,2,3 |
