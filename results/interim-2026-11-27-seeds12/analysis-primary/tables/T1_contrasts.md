**Planned contrasts (PREREG §5): family A and RQ3 with Holm within family; margin tests E1-E2 with Holm across both. Paired task-clustered bootstrap, percentile 95% CIs.**

| ID | Contrast | Metric | r | Estimate (pp) | 95% CI (pp) | p | Holm p | Test | Seeds |
|---|---|---|---|---|---|---|---|---|---|
| A1 | L3 - L2 | accuracy | 0.3 | 5.6 | [-1.2, 12.2] | 0.109 | 0.981 | two-sided | 1,2 |
| A2 | L3 - L2 | accuracy | 0.5 | 2.3 | [-4.1, 9.1] | 0.493 | 1.000 | two-sided | 1,2 |
| A3 | L3 - L2 | accuracy | 0.7 | 4.2 | [-1.7, 10.2] | 0.162 | 1.000 | two-sided | 1,2 |
| A4 | gap: max - min of L1-L4 | accuracy | 0.3 | 5.6 | [2.1, 12.6] | 0.326 | 1.000 | range test | 1,2 |
| A5 | gap: max - min of L1-L4 | accuracy | 0.5 | 4.5 | [1.9, 11.8] | 0.515 | 1.000 | range test | 1,2 |
| A6 | gap: max - min of L1-L4 | accuracy | 0.7 | 4.2 | [1.8, 10.5] | 0.488 | 1.000 | range test | 1,2 |
| A7 | gap(0.3) - gap(0.7) | accuracy | 0.3 vs 0.7 | 1.4 | [-5.0, 7.8] | 0.728 | 1.000 | two-sided | 1,2 |
| A8 | L4 - best single of L1-L3 | accuracy | pooled | -2.5 | [-6.4, 1.1] | 0.180 | 1.000 | two-sided | 1,2 |
| A9 | H2 interaction I = (e_rec + e_dia)/2, L2 vs L3 | leaf error rate | pooled | -1.1 | [-3.7, 1.5] | 0.383 | 1.000 | two-sided | 1,2 |
| E1 | L3 - L2 (H1a margin) | accuracy | 0.5 | 2.3 | [-4.1, 9.1] | 0.015 | 0.015 | one-sided margin, H0: δ ≥ +10 pp | 1,2 |
| E2 | best single - L4 (H4 shortfall) | accuracy | pooled | 2.5 | [-1.1, 6.4] | <0.001 | <0.001 | one-sided margin, H0: δ ≥ +10 pp | 1,2 |
| B1 | L1 - L2 | share missing | pooled | -1.9 | [-5.2, 1.4] | 0.291 | 1.000 | two-sided | 1,2 |
| B2 | L3 - L2 | share missing | pooled | -4.9 | [-8.5, -1.0] | 0.009 | 0.045 | two-sided | 1,2 |
| B3 | L3 - L1 | confusion rate | pooled | 0.9 | [-1.6, 3.7] | 0.525 | 1.000 | two-sided | 1,2 |
| B4 | L3 - L2 | confusion rate | pooled | 1.6 | [-1.2, 4.5] | 0.303 | 1.000 | two-sided | 1,2 |
| B5 | L3 - L4 | confusion rate | pooled | -0.4 | [-3.3, 2.4] | 0.805 | 1.000 | two-sided | 1,2 |
