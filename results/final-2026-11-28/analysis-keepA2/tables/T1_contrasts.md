**Planned contrasts (PREREG §5): family A and RQ3 with Holm within family; margin tests E1-E2 with Holm across both. Paired task-clustered bootstrap, percentile 95% CIs. Accuracy (family A, E) is the mean of per-episode accuracy (episode-weighted); share missing (B1-B2) is missing ÷ gold writes summed over episodes (write-weighted); A9's leaf error rates are summed over leaves (leaf-weighted); confusion rate (B3-B5) is a share of episodes (episode-weighted).**

| ID | Contrast | Metric | r | Estimate (pp) | 95% CI (pp) | p | Holm p | Test | Seeds |
|---|---|---|---|---|---|---|---|---|---|
| A1 | L3 - L2 | accuracy | 0.3 | 3.5 | [-2.2, 8.9] | 0.210 | 1.000 | two-sided | 1,2,3 |
| A2 | L3 - L2 | accuracy | 0.5 | 2.0 | [-3.1, 7.1] | 0.434 | 1.000 | two-sided | 1,2,3 |
| A3 | L3 - L2 | accuracy | 0.7 | 4.7 | [-0.4, 9.5] | 0.067 | 0.536 | two-sided | 1,2,3 |
| A4 | gap: max - min of L1-L4 | accuracy | 0.3 | 3.8 | [1.5, 9.6] | 0.503 | 1.000 | range test | 1,2,3 |
| A5 | gap: max - min of L1-L4 | accuracy | 0.5 | 3.0 | [1.4, 9.0] | 0.621 | 1.000 | range test | 1,2,3 |
| A6 | gap: max - min of L1-L4 | accuracy | 0.7 | 4.7 | [2.0, 9.7] | 0.208 | 1.000 | range test | 1,2,3 |
| A7 | gap(0.3) - gap(0.7) | accuracy | 0.3 vs 0.7 | -0.9 | [-5.5, 5.2] | 0.875 | 1.000 | two-sided | 1,2,3 |
| A8 | L4 - best single of L1-L3 | accuracy | pooled | -1.4 | [-5.1, 2.0] | 0.448 | 1.000 | two-sided | 1,2,3 |
| A9 | H2 interaction I = (e_rec + e_dia)/2, L2 vs L3 | leaf error rate | pooled | -2.7 | [-5.3, -0.3] | 0.032 | 0.288 | two-sided | 1,2,3 |
| E1 | L3 - L2 (H1a margin) | accuracy | 0.5 | 2.0 | [-3.1, 7.1] | 0.003 | 0.003 | one-sided margin, H0: δ ≥ +10 pp | 1,2,3 |
| E2 | best single - L4 (H4 shortfall) | accuracy | pooled | 1.4 | [-2.0, 5.1] | <0.001 | <0.001 | one-sided margin, H0: δ ≥ +10 pp | 1,2,3 |
| B1 | L1 - L2 | share missing | pooled | -1.2 | [-3.8, 1.4] | 0.369 | 1.000 | two-sided | 1,2,3 |
| B2 | L3 - L2 | share missing | pooled | -4.0 | [-7.3, -0.7] | 0.024 | 0.120 | two-sided | 1,2,3 |
| B3 | L3 - L1 | confusion rate | pooled | 1.0 | [-1.0, 3.2] | 0.350 | 1.000 | two-sided | 1,2,3 |
| B4 | L3 - L2 | confusion rate | pooled | 0.8 | [-1.3, 2.9] | 0.524 | 1.000 | two-sided | 1,2,3 |
| B5 | L3 - L4 | confusion rate | pooled | -0.9 | [-3.0, 0.9] | 0.366 | 1.000 | two-sided | 1,2,3 |
