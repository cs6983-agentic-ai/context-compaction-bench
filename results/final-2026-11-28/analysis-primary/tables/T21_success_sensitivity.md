**Success sensitivity (PREREG A4 Change 3; descriptive, no verdict): task success by condition and the success-based cost ratios with and without retail tasks 20, 21, 36, 37 and 100, whose multi-item modify is hit by the tau2 modify_pending_order_items bug (DEVIATIONS D60). Same bootstrap W, percentile 95% CIs. Primary (A2 applied).**

| Statistic | Unit | Primary [95% CI] | Without retail 20, 21, 36, 37 and 100 [95% CI] | Change (pp) | Arm flips | Seeds |
|---|---|---|---|---|---|---|
| L0 | success (%) | 57.0 [50.5, 63.7] | 59.1 [52.9, 65.4] | +2.1 |  | 1,2,3 |
| L1 r=0.3 | success (%) | 46.5 [40.5, 52.8] | 47.6 [41.6, 53.8] | +1.1 |  | 1,2,3 |
| L1 r=0.5 | success (%) | 49.2 [42.8, 55.5] | 50.7 [44.3, 56.9] | +1.5 |  | 1,2,3 |
| L1 r=0.7 | success (%) | 52.4 [46.1, 58.9] | 53.5 [47.2, 60.5] | +1.1 |  | 1,2,3 |
| L2 r=0.3 | success (%) | 44.9 [38.9, 51.5] | 45.9 [40.1, 52.4] | +1.1 |  | 1,2,3 |
| L2 r=0.5 | success (%) | 49.2 [42.9, 55.4] | 50.4 [44.0, 56.8] | +1.2 |  | 1,2,3 |
| L2 r=0.7 | success (%) | 49.7 [43.8, 56.1] | 51.0 [45.0, 57.3] | +1.3 |  | 1,2,3 |
| L3 r=0.3 | success (%) | 47.8 [41.5, 54.3] | 49.3 [42.9, 55.7] | +1.5 |  | 1,2,3 |
| L3 r=0.5 | success (%) | 53.0 [46.8, 59.1] | 54.1 [47.6, 60.2] | +1.1 |  | 1,2,3 |
| L3 r=0.7 | success (%) | 55.1 [48.5, 61.8] | 56.9 [50.1, 63.4] | +1.7 |  | 1,2,3 |
| L4 r=0.3 | success (%) | 46.2 [40.1, 52.7] | 47.1 [40.8, 53.5] | +0.8 |  | 1,2,3 |
| L4 r=0.5 | success (%) | 47.8 [41.9, 54.4] | 49.0 [43.1, 55.7] | +1.2 |  | 1,2,3 |
| L4 r=0.7 | success (%) | 53.0 [46.3, 59.9] | 54.3 [47.7, 61.4] | +1.4 |  | 1,2,3 |
| rho (H1a cost arm: point <= 0.75 and CI hi < 1) | ratio | 1.03 [0.91, 1.18] fails | 1.03 [0.91, 1.18] fails |  |  | 1,2,3 |
| rho4 (H4 cost arm: point <= 0.90 and CI hi < 1) | ratio | 1.07 [1.00, 1.17] fails | 1.07 [1.00, 1.17] fails |  |  | 1,2,3 |
| kappa (H4 cost disconfirmation: CI lo > 1) | ratio | 1.06 [0.98, 1.15] fails | 1.06 [0.98, 1.15] fails |  |  | 1,2,3 |
