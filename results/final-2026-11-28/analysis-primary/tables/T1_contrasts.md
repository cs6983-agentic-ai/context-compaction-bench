**Planned contrasts (PREREG §5): family A and RQ3 with Holm within family; margin tests E1-E2 with Holm across both. Paired task-clustered bootstrap, percentile 95% CIs. Accuracy (family A, E) is the mean of per-episode accuracy (episode-weighted); share missing (B1-B2) is missing ÷ gold writes summed over episodes (write-weighted); A9's leaf error rates are summed over leaves (leaf-weighted); confusion rate (B3-B5) is a share of episodes (episode-weighted).**

| ID | Contrast | Metric | r | Estimate (pp) | 95% CI (pp) | p | Holm p | Test | Seeds |
|---|---|---|---|---|---|---|---|---|---|
| A1 | L3 - L2 | accuracy | 0.3 | 3.5 | [-2.6, 9.2] | 0.227 | 1.000 | two-sided | 1,2,3 |
| A2 | L3 - L2 | accuracy | 0.5 | 2.0 | [-3.2, 7.5] | 0.434 | 1.000 | two-sided | 1,2,3 |
| A3 | L3 - L2 | accuracy | 0.7 | 5.2 | [0.0, 10.1] | 0.050 | 0.400 | two-sided | 1,2,3 |
| A4 | gap: max - min of L1-L4 | accuracy | 0.3 | 3.7 | [1.5, 9.9] | 0.562 | 1.000 | range test | 1,2,3 |
| A5 | gap: max - min of L1-L4 | accuracy | 0.5 | 3.4 | [1.5, 9.5] | 0.550 | 1.000 | range test | 1,2,3 |
| A6 | gap: max - min of L1-L4 | accuracy | 0.7 | 5.2 | [2.2, 10.4] | 0.160 | 1.000 | range test | 1,2,3 |
| A7 | gap(0.3) - gap(0.7) | accuracy | 0.3 vs 0.7 | -1.5 | [-5.8, 5.0] | 0.818 | 1.000 | two-sided | 1,2,3 |
| A8 | L4 - best single of L1-L3 | accuracy | pooled | -1.7 | [-5.5, 1.8] | 0.355 | 1.000 | two-sided | 1,2,3 |
| A9 | H2 interaction I = (e_rec + e_dia)/2, L2 vs L3 | leaf error rate | pooled | -2.7 | [-5.4, -0.2] | 0.036 | 0.324 | two-sided | 1,2,3 |
| E1 | L3 - L2 (H1a margin) | accuracy | 0.5 | 2.0 | [-3.2, 7.5] | 0.006 | 0.006 | one-sided margin, H0: δ ≥ +10 pp | 1,2,3 |
| E2 | best single - L4 (H4 shortfall) | accuracy | pooled | 1.7 | [-1.8, 5.5] | <0.001 | <0.001 | one-sided margin, H0: δ ≥ +10 pp | 1,2,3 |
| B1 | L1 - L2 | share missing | pooled | -1.4 | [-4.2, 1.4] | 0.337 | 1.000 | two-sided | 1,2,3 |
| B2 | L3 - L2 | share missing | pooled | -4.2 | [-7.7, -0.7] | 0.021 | 0.105 | two-sided | 1,2,3 |
| B3 | L3 - L1 | confusion rate | pooled | 1.1 | [-1.1, 3.3] | 0.350 | 1.000 | two-sided | 1,2,3 |
| B4 | L3 - L2 | confusion rate | pooled | 0.8 | [-1.4, 3.0] | 0.524 | 1.000 | two-sided | 1,2,3 |
| B5 | L3 - L4 | confusion rate | pooled | -0.9 | [-3.0, 1.1] | 0.410 | 1.000 | two-sided | 1,2,3 |
