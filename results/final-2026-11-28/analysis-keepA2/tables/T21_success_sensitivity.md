**Success sensitivity (PREREG A4 Change 3; descriptive, no verdict): task success by condition and the success-based cost ratios with and without retail tasks 20, 21, 36, 37 and 100, whose multi-item modify is hit by the tau2 modify_pending_order_items bug (DEVIATIONS D60). Same bootstrap W, percentile 95% CIs. Sensitivity: A2 blocks kept.**

| Statistic | Unit | Primary [95% CI] | Without retail 20, 21, 36, 37 and 100 [95% CI] | Change (pp) | Arm flips | Seeds |
|---|---|---|---|---|---|---|
| L0 | success (%) | 54.5 [48.1, 61.0] | 56.7 [50.5, 62.9] | +2.2 |  | 1,2,3 |
| L1 r=0.3 | success (%) | 44.7 [38.8, 50.6] | 46.0 [39.9, 52.2] | +1.3 |  | 1,2,3 |
| L1 r=0.5 | success (%) | 47.0 [40.8, 53.5] | 48.7 [42.3, 54.9] | +1.6 |  | 1,2,3 |
| L1 r=0.7 | success (%) | 50.1 [43.9, 56.6] | 51.3 [45.1, 58.1] | +1.2 |  | 1,2,3 |
| L2 r=0.3 | success (%) | 42.9 [37.0, 49.4] | 44.1 [38.2, 50.5] | +1.2 |  | 1,2,3 |
| L2 r=0.5 | success (%) | 47.0 [40.8, 53.5] | 48.4 [42.0, 54.8] | +1.4 |  | 1,2,3 |
| L2 r=0.7 | success (%) | 47.8 [41.9, 54.0] | 49.2 [43.2, 55.6] | +1.4 |  | 1,2,3 |
| L3 r=0.3 | success (%) | 46.0 [39.8, 52.5] | 47.6 [41.4, 54.0] | +1.6 |  | 1,2,3 |
| L3 r=0.5 | success (%) | 50.6 [44.4, 56.8] | 51.9 [45.5, 58.3] | +1.2 |  | 1,2,3 |
| L3 r=0.7 | success (%) | 52.7 [46.2, 59.4] | 54.6 [48.0, 61.3] | +1.9 |  | 1,2,3 |
| L4 r=0.3 | success (%) | 44.4 [38.2, 50.9] | 45.4 [39.3, 52.0] | +1.0 |  | 1,2,3 |
| L4 r=0.5 | success (%) | 46.0 [40.1, 52.5] | 47.3 [41.3, 53.9] | +1.3 |  | 1,2,3 |
| L4 r=0.7 | success (%) | 50.9 [44.4, 57.9] | 52.4 [45.7, 59.5] | +1.5 |  | 1,2,3 |
| rho (H1a cost arm: point <= 0.75 and CI hi < 1) | ratio | 1.03 [0.91, 1.18] fails | 1.03 [0.91, 1.18] fails |  |  | 1,2,3 |
| rho4 (H4 cost arm: point <= 0.90 and CI hi < 1) | ratio | 1.07 [1.00, 1.17] fails | 1.07 [1.00, 1.17] fails |  |  | 1,2,3 |
| kappa (H4 cost disconfirmation: CI lo > 1) | ratio | 1.06 [0.98, 1.15] fails | 1.06 [0.98, 1.15] fails |  |  | 1,2,3 |
