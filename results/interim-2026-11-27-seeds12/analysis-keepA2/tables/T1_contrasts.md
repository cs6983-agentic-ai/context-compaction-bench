**Planned contrasts (PREREG §5): family A and RQ3 with Holm within family; margin tests E1-E2 with Holm across both. Paired task-clustered bootstrap, percentile 95% CIs.**

| ID | Contrast | Metric | r | Estimate (pp) | 95% CI (pp) | p | Holm p | Test | Seeds |
|---|---|---|---|---|---|---|---|---|---|
| A1 | L3 - L2 | accuracy | 0.3 | 5.5 | [-1.0, 11.8] | 0.100 | 0.900 | two-sided | 1,2 |
| A2 | L3 - L2 | accuracy | 0.5 | 2.2 | [-3.9, 8.7] | 0.493 | 1.000 | two-sided | 1,2 |
| A3 | L3 - L2 | accuracy | 0.7 | 3.6 | [-2.4, 9.5] | 0.224 | 1.000 | two-sided | 1,2 |
| A4 | gap: max - min of L1-L4 | accuracy | 0.3 | 5.5 | [2.1, 12.1] | 0.303 | 1.000 | range test | 1,2 |
| A5 | gap: max - min of L1-L4 | accuracy | 0.5 | 4.1 | [1.9, 11.2] | 0.574 | 1.000 | range test | 1,2 |
| A6 | gap: max - min of L1-L4 | accuracy | 0.7 | 3.6 | [1.6, 9.9] | 0.585 | 1.000 | range test | 1,2 |
| A7 | gap(0.3) - gap(0.7) | accuracy | 0.3 vs 0.7 | 1.9 | [-4.7, 7.8] | 0.672 | 1.000 | two-sided | 1,2 |
| A8 | L4 - best single of L1-L3 | accuracy | pooled | -2.0 | [-5.7, 1.6] | 0.272 | 1.000 | two-sided | 1,2 |
| A9 | H2 interaction I = (e_rec + e_dia)/2, L2 vs L3 | leaf error rate | pooled | -1.2 | [-3.8, 1.4] | 0.315 | 1.000 | two-sided | 1,2 |
| E1 | L3 - L2 (H1a margin) | accuracy | 0.5 | 2.2 | [-3.9, 8.7] | 0.008 | 0.008 | one-sided margin, H0: δ ≥ +10 pp | 1,2 |
| E2 | best single - L4 (H4 shortfall) | accuracy | pooled | 2.0 | [-1.6, 5.7] | <0.001 | <0.001 | one-sided margin, H0: δ ≥ +10 pp | 1,2 |
| B1 | L1 - L2 | share missing | pooled | -1.6 | [-4.8, 1.6] | 0.345 | 1.000 | two-sided | 1,2 |
| B2 | L3 - L2 | share missing | pooled | -4.6 | [-8.0, -0.9] | 0.010 | 0.050 | two-sided | 1,2 |
| B3 | L3 - L1 | confusion rate | pooled | 0.9 | [-1.6, 3.5] | 0.525 | 1.000 | two-sided | 1,2 |
| B4 | L3 - L2 | confusion rate | pooled | 1.6 | [-1.2, 4.4] | 0.303 | 1.000 | two-sided | 1,2 |
| B5 | L3 - L4 | confusion rate | pooled | -0.5 | [-3.4, 2.2] | 0.748 | 1.000 | two-sided | 1,2 |
