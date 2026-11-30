**Sensitivity: A2 blocks kept. T1 per domain and per r, with the cost ratios, Pi1/Pi2 and the changes vs L0 (PREREG §4.4, §4.5, §8 item 3; amendment A4). Descriptive: unadjusted p, no Holm family, no verdict (verdicts: T1, T9). r = pooled: T1's r-pooled contrast; r = 0.3/0.5/0.7 on that r alone. Paired task-clustered bootstrap; a domain uses its own stratum of the shared weights. Units: pp, ratio, % (Pi2), tokens per success in thousands. Weighting: accuracy (T1 family A, E; D1) is the mean of per-episode accuracy (episode-weighted); share missing (B1-B2, D2), share wrong-argument (D3) and Pi2 are sums over gold writes (write-weighted); D8 = wrong-argument ÷ matched (non-missing) writes, also write-weighted; A9 is over leaves (leaf-weighted).**

| Scope | ID | Contrast | Metric | r | Unit | Estimate | 95% CI | p (unadjusted) | Seeds |
|---|---|---|---|---|---|---|---|---|---|
| all | A1 | L3 - L2 | accuracy | 0.3 | pp | 3.5 | [-2.2, 8.9] | 0.210 | 1,2,3 |
| all | A2 | L3 - L2 | accuracy | 0.5 | pp | 2.0 | [-3.1, 7.1] | 0.434 | 1,2,3 |
| all | A3 | L3 - L2 | accuracy | 0.7 | pp | 4.7 | [-0.4, 9.5] | 0.067 | 1,2,3 |
| all | A4 | gap: max - min of L1-L4 | accuracy | 0.3 | pp | 3.8 | [1.5, 9.6] | 0.503 | 1,2,3 |
| all | A5 | gap: max - min of L1-L4 | accuracy | 0.5 | pp | 3.0 | [1.4, 9.0] | 0.621 | 1,2,3 |
| all | A6 | gap: max - min of L1-L4 | accuracy | 0.7 | pp | 4.7 | [2.0, 9.7] | 0.208 | 1,2,3 |
| all | A7 | gap(0.3) - gap(0.7) | accuracy | 0.3 vs 0.7 | pp | -0.9 | [-5.5, 5.2] | 0.875 | 1,2,3 |
| all | A8 | L4 - best single of L1-L3 | accuracy | pooled | pp | -1.4 | [-5.1, 2.0] | 0.448 | 1,2,3 |
| all | A9 | H2 interaction I = (e_rec + e_dia)/2, L2 vs L3 | leaf error rate | pooled | pp | -2.7 | [-5.3, -0.3] | 0.032 | 1,2,3 |
| all | E1 | L3 - L2 (H1a margin) | accuracy | 0.5 | pp | 2.0 | [-3.1, 7.1] | 0.003 | 1,2,3 |
| all | E2 | best single - L4 (H4 shortfall) | accuracy | pooled | pp | 1.4 | [-2.0, 5.1] | <0.001 | 1,2,3 |
| all | B1 | L1 - L2 | share missing | pooled | pp | -1.2 | [-3.8, 1.4] | 0.369 | 1,2,3 |
| all | B2 | L3 - L2 | share missing | pooled | pp | -4.0 | [-7.3, -0.7] | 0.024 | 1,2,3 |
| all | B3 | L3 - L1 | confusion rate | pooled | pp | 1.0 | [-1.0, 3.2] | 0.350 | 1,2,3 |
| all | B4 | L3 - L2 | confusion rate | pooled | pp | 0.8 | [-1.3, 2.9] | 0.524 | 1,2,3 |
| all | B5 | L3 - L4 | confusion rate | pooled | pp | -0.9 | [-3.0, 0.9] | 0.366 | 1,2,3 |
| all | A8 | L4 - best single of L1-L3 | accuracy | 0.3 | pp | 0.3 | [-5.3, 4.3] | 0.858 | 1,2,3 |
| all | A9 | H2 interaction I = (e_rec + e_dia)/2, L2 vs L3 | leaf error rate | 0.3 | pp | -1.4 | [-4.4, 1.6] | 0.363 | 1,2,3 |
| all | E2 | best single - L4 (H4 shortfall) | accuracy | 0.3 | pp | -0.3 | [-4.3, 5.3] | <0.001 | 1,2,3 |
| all | B1 | L1 - L2 | share missing | 0.3 | pp | -1.3 | [-6.4, 3.5] | 0.648 | 1,2,3 |
| all | B2 | L3 - L2 | share missing | 0.3 | pp | -4.0 | [-9.0, 1.0] | 0.135 | 1,2,3 |
| all | B3 | L3 - L1 | confusion rate | 0.3 | pp | 2.8 | [-0.5, 6.2] | 0.126 | 1,2,3 |
| all | B4 | L3 - L2 | confusion rate | 0.3 | pp | 1.6 | [-1.8, 4.9] | 0.418 | 1,2,3 |
| all | B5 | L3 - L4 | confusion rate | 0.3 | pp | -0.3 | [-3.9, 3.4] | 0.943 | 1,2,3 |
| all | A8 | L4 - best single of L1-L3 | accuracy | 0.5 | pp | -3.0 | [-8.2, 1.0] | 0.142 | 1,2,3 |
| all | A9 | H2 interaction I = (e_rec + e_dia)/2, L2 vs L3 | leaf error rate | 0.5 | pp | -2.3 | [-6.2, 1.6] | 0.226 | 1,2,3 |
| all | E2 | best single - L4 (H4 shortfall) | accuracy | 0.5 | pp | 3.0 | [-1.0, 8.2] | 0.007 | 1,2,3 |
| all | B1 | L1 - L2 | share missing | 0.5 | pp | 0.0 | [-4.3, 3.8] | 0.999 | 1,2,3 |
| all | B2 | L3 - L2 | share missing | 0.5 | pp | -2.7 | [-7.7, 2.1] | 0.289 | 1,2,3 |
| all | B3 | L3 - L1 | confusion rate | 0.5 | pp | 0.8 | [-2.8, 4.4] | 0.706 | 1,2,3 |
| all | B4 | L3 - L2 | confusion rate | 0.5 | pp | 0.0 | [-3.4, 3.4] | 1.000 | 1,2,3 |
| all | B5 | L3 - L4 | confusion rate | 0.5 | pp | -1.8 | [-5.4, 1.8] | 0.364 | 1,2,3 |
| all | A8 | L4 - best single of L1-L3 | accuracy | 0.7 | pp | -1.3 | [-7.0, 3.5] | 0.594 | 1,2,3 |
| all | A9 | H2 interaction I = (e_rec + e_dia)/2, L2 vs L3 | leaf error rate | 0.7 | pp | -4.4 | [-8.2, -0.9] | 0.014 | 1,2,3 |
| all | E2 | best single - L4 (H4 shortfall) | accuracy | 0.7 | pp | 1.3 | [-3.5, 7.0] | 0.002 | 1,2,3 |
| all | B1 | L1 - L2 | share missing | 0.7 | pp | -2.4 | [-6.8, 2.1] | 0.329 | 1,2,3 |
| all | B2 | L3 - L2 | share missing | 0.7 | pp | -5.2 | [-9.8, -0.3] | 0.039 | 1,2,3 |
| all | B3 | L3 - L1 | confusion rate | 0.7 | pp | -0.5 | [-3.1, 2.1] | 0.760 | 1,2,3 |
| all | B4 | L3 - L2 | confusion rate | 0.7 | pp | 0.8 | [-2.3, 3.9] | 0.689 | 1,2,3 |
| all | B5 | L3 - L4 | confusion rate | 0.7 | pp | -0.8 | [-4.4, 2.3] | 0.676 | 1,2,3 |
| all | rho | TPS(L2) / TPS(L3) | tokens per success | 0.3 | ratio | 1.02 | [0.87, 1.17] |  | 1,2,3 |
| all | rho | TPS(L2) / TPS(L3) | tokens per success | 0.5 | ratio | 1.03 | [0.91, 1.18] |  | 1,2,3 |
| all | rho | TPS(L2) / TPS(L3) | tokens per success | 0.7 | ratio | 0.99 | [0.88, 1.12] |  | 1,2,3 |
| all | rho4 | TPS(L4) / TPS(best single of L1-L3) | tokens per success | pooled | ratio | 1.07 | [1.00, 1.17] |  | 1,2,3 |
| all | kappa | TPS(L4) / TPS(L2) | tokens per success | pooled | ratio | 1.06 | [0.98, 1.15] |  | 1,2,3 |
| all | rho4 | TPS(L4) / TPS(best single of L1-L3) | tokens per success | 0.3 | ratio | 1.05 | [0.95, 1.22] |  | 1,2,3 |
| all | kappa | TPS(L4) / TPS(L2) | tokens per success | 0.3 | ratio | 1.03 | [0.90, 1.19] |  | 1,2,3 |
| all | rho4 | TPS(L4) / TPS(best single of L1-L3) | tokens per success | 0.5 | ratio | 1.13 | [1.02, 1.28] |  | 1,2,3 |
| all | kappa | TPS(L4) / TPS(L2) | tokens per success | 0.5 | ratio | 1.09 | [0.96, 1.23] |  | 1,2,3 |
| all | rho4 | TPS(L4) / TPS(best single of L1-L3) | tokens per success | 0.7 | ratio | 1.05 | [0.95, 1.20] |  | 1,2,3 |
| all | kappa | TPS(L4) / TPS(L2) | tokens per success | 0.7 | ratio | 1.05 | [0.94, 1.19] |  | 1,2,3 |
| all | pi1 | L0 - L1 | accuracy | 0.3 | pp | 9.8 | [5.5, 14.1] |  | 1,2,3 |
| all | pi2 | under-pressure share, L1-L4 | share of gold-write decisions | pooled | % | 93.7 | [90.8, 96.3] |  | 1,2,3 |
| all | pi2 | under-pressure share, L1-L4 | share of gold-write decisions | 0.3 | % | 93.8 | [90.9, 96.4] |  | 1,2,3 |
| all | pi2 | under-pressure share, L1-L4 | share of gold-write decisions | 0.5 | % | 93.5 | [90.6, 96.2] |  | 1,2,3 |
| all | pi2 | under-pressure share, L1-L4 | share of gold-write decisions | 0.7 | % | 93.9 | [91.0, 96.5] |  | 1,2,3 |
| all | D1 | L0 - mean(L1-L4) | accuracy | pooled | pp | 7.1 | [3.7, 10.8] | <0.001 | 1,2,3 |
| all | D2 | L1-L4 - L0 | share missing | pooled | pp | 8.5 | [5.0, 12.5] | <0.001 | 1,2,3 |
| all | D3 | L1-L4 - L0 | share wrong-argument | pooled | pp | 0.1 | [-2.9, 3.0] | 0.983 | 1,2,3 |
| all | D4 | L1 - L0 | tokens per success | pooled | tokens | 13.1k | [-9.4k, 37.1k] | 0.263 | 1,2,3 |
| all | D5 | L2 - L0 | tokens per success | pooled | tokens | 14.2k | [-7.4k, 38.3k] | 0.199 | 1,2,3 |
| all | D6 | L3 - L0 | tokens per success | pooled | tokens | 11.1k | [-8.9k, 31.4k] | 0.285 | 1,2,3 |
| all | D7 | L4 - L0 | tokens per success | pooled | tokens | 27.6k | [6.3k, 51.4k] | 0.012 | 1,2,3 |
| all | D8 | L1-L4 - L0 | wrong-argument given matched | pooled | pp | 2.0 | [-1.7, 5.5] | 0.304 | 1,2,3 |
| all | D1 | L0 - mean(L1-L4) | accuracy | 0.3 | pp | 9.9 | [6.0, 13.9] | <0.001 | 1,2,3 |
| all | D2 | L1-L4 - L0 | share missing | 0.3 | pp | 11.4 | [7.4, 16.0] | <0.001 | 1,2,3 |
| all | D3 | L1-L4 - L0 | share wrong-argument | 0.3 | pp | 0.0 | [-3.7, 3.7] | 1.000 | 1,2,3 |
| all | D4 | L1 - L0 | tokens per success | 0.3 | tokens | 14.6k | [-11.2k, 46.7k] | 0.279 | 1,2,3 |
| all | D5 | L2 - L0 | tokens per success | 0.3 | tokens | 18.6k | [-13.2k, 53.7k] | 0.288 | 1,2,3 |
| all | D6 | L3 - L0 | tokens per success | 0.3 | tokens | 14.6k | [-12.4k, 46.0k] | 0.305 | 1,2,3 |
| all | D7 | L4 - L0 | tokens per success | 0.3 | tokens | 25.8k | [-1.6k, 60.2k] | 0.075 | 1,2,3 |
| all | D8 | L1-L4 - L0 | wrong-argument given matched | 0.3 | pp | 2.7 | [-2.0, 7.4] | 0.285 | 1,2,3 |
| all | D1 | L0 - mean(L1-L4) | accuracy | 0.5 | pp | 7.2 | [3.6, 11.2] | <0.001 | 1,2,3 |
| all | D2 | L1-L4 - L0 | share missing | 0.5 | pp | 8.6 | [4.7, 12.9] | <0.001 | 1,2,3 |
| all | D3 | L1-L4 - L0 | share wrong-argument | 0.5 | pp | -0.1 | [-3.1, 2.7] | 0.967 | 1,2,3 |
| all | D4 | L1 - L0 | tokens per success | 0.5 | tokens | 16.5k | [-12.5k, 47.1k] | 0.267 | 1,2,3 |
| all | D5 | L2 - L0 | tokens per success | 0.5 | tokens | 11.9k | [-11.8k, 40.2k] | 0.346 | 1,2,3 |
| all | D6 | L3 - L0 | tokens per success | 0.5 | tokens | 5.0k | [-17.4k, 28.6k] | 0.678 | 1,2,3 |
| all | D7 | L4 - L0 | tokens per success | 0.5 | tokens | 32.6k | [5.9k, 61.5k] | 0.019 | 1,2,3 |
| all | D8 | L1-L4 - L0 | wrong-argument given matched | 0.5 | pp | 1.8 | [-1.7, 5.3] | 0.340 | 1,2,3 |
| all | D1 | L0 - mean(L1-L4) | accuracy | 0.7 | pp | 4.3 | [0.7, 8.0] | 0.017 | 1,2,3 |
| all | D2 | L1-L4 - L0 | share missing | 0.7 | pp | 5.5 | [2.0, 9.4] | <0.001 | 1,2,3 |
| all | D3 | L1-L4 - L0 | share wrong-argument | 0.7 | pp | 0.2 | [-2.4, 2.7] | 0.903 | 1,2,3 |
| all | D4 | L1 - L0 | tokens per success | 0.7 | tokens | 8.6k | [-15.8k, 33.4k] | 0.503 | 1,2,3 |
| all | D5 | L2 - L0 | tokens per success | 0.7 | tokens | 12.4k | [-12.4k, 38.6k] | 0.309 | 1,2,3 |
| all | D6 | L3 - L0 | tokens per success | 0.7 | tokens | 14.0k | [-7.9k, 37.0k] | 0.204 | 1,2,3 |
| all | D7 | L4 - L0 | tokens per success | 0.7 | tokens | 24.8k | [-0.6k, 53.9k] | 0.055 | 1,2,3 |
| all | D8 | L1-L4 - L0 | wrong-argument given matched | 0.7 | pp | 1.5 | [-1.7, 4.6] | 0.380 | 1,2,3 |
| airline | A1 | L3 - L2 | accuracy | 0.3 | pp | 14.6 | [2.5, 28.3] | 0.020 | 1,2,3 |
| airline | A2 | L3 - L2 | accuracy | 0.5 | pp | 8.1 | [-6.0, 22.0] | 0.249 | 1,2,3 |
| airline | A3 | L3 - L2 | accuracy | 0.7 | pp | 15.2 | [0.0, 31.3] | 0.053 | 1,2,3 |
| airline | A4 | gap: max - min of L1-L4 | accuracy | 0.3 | pp | 14.6 | [6.5, 28.8] | 0.114 | 1,2,3 |
| airline | A5 | gap: max - min of L1-L4 | accuracy | 0.5 | pp | 14.7 | [6.0, 27.6] | 0.065 | 1,2,3 |
| airline | A6 | gap: max - min of L1-L4 | accuracy | 0.7 | pp | 15.2 | [4.9, 31.3] | 0.070 | 1,2,3 |
| airline | A7 | gap(0.3) - gap(0.7) | accuracy | 0.3 vs 0.7 | pp | -0.6 | [-12.6, 13.3] | 0.925 | 1,2,3 |
| airline | A8 | L4 - best single of L1-L3 | accuracy | pooled | pp | -8.2 | [-18.2, 0.7] | 0.068 | 1,2,3 |
| airline | A9 | H2 interaction I = (e_rec + e_dia)/2, L2 vs L3 | leaf error rate | pooled | pp | -5.2 | [-12.4, 1.5] | 0.168 | 1,2,3 |
| airline | E1 | L3 - L2 (H1a margin) | accuracy | 0.5 | pp | 8.1 | [-6.0, 22.0] | 0.399 | 1,2,3 |
| airline | E2 | best single - L4 (H4 shortfall) | accuracy | pooled | pp | 8.2 | [-0.7, 18.2] | 0.356 | 1,2,3 |
| airline | B1 | L1 - L2 | share missing | pooled | pp | -1.6 | [-9.1, 6.8] | 0.697 | 1,2,3 |
| airline | B2 | L3 - L2 | share missing | pooled | pp | -7.7 | [-19.5, 2.8] | 0.159 | 1,2,3 |
| airline | B3 | L3 - L1 | confusion rate | pooled | pp | -2.1 | [-7.3, 3.4] | 0.462 | 1,2,3 |
| airline | B4 | L3 - L2 | confusion rate | pooled | pp | -1.7 | [-6.4, 3.4] | 0.549 | 1,2,3 |
| airline | B5 | L3 - L4 | confusion rate | pooled | pp | -6.0 | [-11.1, -1.3] | 0.015 | 1,2,3 |
| airline | A8 | L4 - best single of L1-L3 | accuracy | 0.3 | pp | -3.3 | [-17.3, 8.9] | 0.614 | 1,2,3 |
| airline | A9 | H2 interaction I = (e_rec + e_dia)/2, L2 vs L3 | leaf error rate | 0.3 | pp | -2.9 | [-10.7, 2.9] | 0.368 | 1,2,3 |
| airline | E2 | best single - L4 (H4 shortfall) | accuracy | 0.3 | pp | 3.3 | [-8.9, 17.3] | 0.179 | 1,2,3 |
| airline | B1 | L1 - L2 | share missing | 0.3 | pp | -0.7 | [-13.0, 12.2] | 0.904 | 1,2,3 |
| airline | B2 | L3 - L2 | share missing | 0.3 | pp | -9.5 | [-22.5, 2.9] | 0.164 | 1,2,3 |
| airline | B3 | L3 - L1 | confusion rate | 0.3 | pp | 0.0 | [-11.5, 11.5] | 1.000 | 1,2,3 |
| airline | B4 | L3 - L2 | confusion rate | 0.3 | pp | -5.1 | [-11.5, 1.3] | 0.215 | 1,2,3 |
| airline | B5 | L3 - L4 | confusion rate | 0.3 | pp | -7.7 | [-16.7, 0.0] | 0.074 | 1,2,3 |
| airline | A8 | L4 - best single of L1-L3 | accuracy | 0.5 | pp | -14.7 | [-27.1, -5.2] | 0.002 | 1,2,3 |
| airline | A9 | H2 interaction I = (e_rec + e_dia)/2, L2 vs L3 | leaf error rate | 0.5 | pp | -5.4 | [-14.3, 3.0] | 0.270 | 1,2,3 |
| airline | E2 | best single - L4 (H4 shortfall) | accuracy | 0.5 | pp | 14.7 | [5.2, 27.1] | 0.820 | 1,2,3 |
| airline | B1 | L1 - L2 | share missing | 0.5 | pp | 2.7 | [-5.9, 13.2] | 0.661 | 1,2,3 |
| airline | B2 | L3 - L2 | share missing | 0.5 | pp | -4.8 | [-18.3, 7.2] | 0.456 | 1,2,3 |
| airline | B3 | L3 - L1 | confusion rate | 0.5 | pp | -1.3 | [-9.0, 6.4] | 0.881 | 1,2,3 |
| airline | B4 | L3 - L2 | confusion rate | 0.5 | pp | 2.6 | [-3.8, 9.0] | 0.540 | 1,2,3 |
| airline | B5 | L3 - L4 | confusion rate | 0.5 | pp | -6.4 | [-15.4, 2.6] | 0.198 | 1,2,3 |
| airline | A8 | L4 - best single of L1-L3 | accuracy | 0.7 | pp | -6.6 | [-20.7, 3.3] | 0.247 | 1,2,3 |
| airline | A9 | H2 interaction I = (e_rec + e_dia)/2, L2 vs L3 | leaf error rate | 0.7 | pp | -7.4 | [-17.5, 2.5] | 0.199 | 1,2,3 |
| airline | E2 | best single - L4 (H4 shortfall) | accuracy | 0.7 | pp | 6.6 | [-3.3, 20.7] | 0.305 | 1,2,3 |
| airline | B1 | L1 - L2 | share missing | 0.7 | pp | -6.8 | [-18.8, 4.4] | 0.273 | 1,2,3 |
| airline | B2 | L3 - L2 | share missing | 0.7 | pp | -8.8 | [-24.6, 5.8] | 0.238 | 1,2,3 |
| airline | B3 | L3 - L1 | confusion rate | 0.7 | pp | -5.1 | [-11.5, 0.0] | 0.107 | 1,2,3 |
| airline | B4 | L3 - L2 | confusion rate | 0.7 | pp | -2.6 | [-9.0, 3.8] | 0.537 | 1,2,3 |
| airline | B5 | L3 - L4 | confusion rate | 0.7 | pp | -3.8 | [-12.8, 5.1] | 0.499 | 1,2,3 |
| airline | rho | TPS(L2) / TPS(L3) | tokens per success | 0.3 | ratio | 1.40 | [0.86, 2.70] |  | 1,2,3 |
| airline | rho | TPS(L2) / TPS(L3) | tokens per success | 0.5 | ratio | 1.36 | [0.85, 2.54] |  | 1,2,3 |
| airline | rho | TPS(L2) / TPS(L3) | tokens per success | 0.7 | ratio | 1.57 | [1.00, 2.62] |  | 1,2,3 |
| airline | rho4 | TPS(L4) / TPS(best single of L1-L3) | tokens per success | pooled | ratio | 1.33 | [0.98, 1.95] |  | 1,2,3 |
| airline | kappa | TPS(L4) / TPS(L2) | tokens per success | pooled | ratio | 0.91 | [0.68, 1.21] |  | 1,2,3 |
| airline | rho4 | TPS(L4) / TPS(best single of L1-L3) | tokens per success | 0.3 | ratio | 1.16 | [0.71, 2.14] |  | 1,2,3 |
| airline | kappa | TPS(L4) / TPS(L2) | tokens per success | 0.3 | ratio | 0.83 | [0.51, 1.30] |  | 1,2,3 |
| airline | rho4 | TPS(L4) / TPS(best single of L1-L3) | tokens per success | 0.5 | ratio | 1.50 | [1.04, 2.51] |  | 1,2,3 |
| airline | kappa | TPS(L4) / TPS(L2) | tokens per success | 0.5 | ratio | 1.10 | [0.64, 1.85] |  | 1,2,3 |
| airline | rho4 | TPS(L4) / TPS(best single of L1-L3) | tokens per success | 0.7 | ratio | 1.34 | [0.79, 1.98] |  | 1,2,3 |
| airline | kappa | TPS(L4) / TPS(L2) | tokens per success | 0.7 | ratio | 0.85 | [0.60, 1.22] |  | 1,2,3 |
| airline | pi1 | L0 - L1 | accuracy | 0.3 | pp | 31.0 | [20.3, 42.2] |  | 1,2,3 |
| airline | pi2 | under-pressure share, L1-L4 | share of gold-write decisions | pooled | % | 96.7 | [92.7, 99.7] |  | 1,2,3 |
| airline | pi2 | under-pressure share, L1-L4 | share of gold-write decisions | 0.3 | % | 96.8 | [92.8, 100.0] |  | 1,2,3 |
| airline | pi2 | under-pressure share, L1-L4 | share of gold-write decisions | 0.5 | % | 96.8 | [93.2, 100.0] |  | 1,2,3 |
| airline | pi2 | under-pressure share, L1-L4 | share of gold-write decisions | 0.7 | % | 96.4 | [92.0, 99.8] |  | 1,2,3 |
| airline | D1 | L0 - mean(L1-L4) | accuracy | pooled | pp | 23.1 | [13.9, 33.2] | <0.001 | 1,2,3 |
| airline | D2 | L1-L4 - L0 | share missing | pooled | pp | 25.1 | [13.5, 38.6] | <0.001 | 1,2,3 |
| airline | D3 | L1-L4 - L0 | share wrong-argument | pooled | pp | 0.8 | [-8.6, 9.2] | 0.900 | 1,2,3 |
| airline | D4 | L1 - L0 | tokens per success | pooled | tokens | 252.7k | [123.1k, 552.4k] | <0.001 | 1,2,3 |
| airline | D5 | L2 - L0 | tokens per success | pooled | tokens | 260.0k | [127.5k, 548.4k] | <0.001 | 1,2,3 |
| airline | D6 | L3 - L0 | tokens per success | pooled | tokens | 131.5k | [62.3k, 266.1k] | <0.001 | 1,2,3 |
| airline | D7 | L4 - L0 | tokens per success | pooled | tokens | 224.2k | [106.4k, 495.6k] | <0.001 | 1,2,3 |
| airline | D8 | L1-L4 - L0 | wrong-argument given matched | pooled | pp | 8.1 | [-3.5, 19.0] | 0.211 | 1,2,3 |
| airline | D1 | L0 - mean(L1-L4) | accuracy | 0.3 | pp | 27.7 | [18.4, 38.4] | <0.001 | 1,2,3 |
| airline | D2 | L1-L4 - L0 | share missing | 0.3 | pp | 29.9 | [16.9, 44.9] | <0.001 | 1,2,3 |
| airline | D3 | L1-L4 - L0 | share wrong-argument | 0.3 | pp | 1.4 | [-10.9, 12.9] | 0.881 | 1,2,3 |
| airline | D4 | L1 - L0 | tokens per success | 0.3 | tokens | 397.7k | [174.8k, 1150.7k] | <0.001 | 1,2,3 |
| airline | D5 | L2 - L0 | tokens per success | 0.3 | tokens | 370.3k | [170.6k, 926.5k] | <0.001 | 1,2,3 |
| airline | D6 | L3 - L0 | tokens per success | 0.3 | tokens | 220.4k | [99.2k, 535.1k] | <0.001 | 1,2,3 |
| airline | D7 | L4 - L0 | tokens per success | 0.3 | tokens | 280.8k | [116.6k, 719.0k] | <0.001 | 1,2,3 |
| airline | D8 | L1-L4 - L0 | wrong-argument given matched | 0.3 | pp | 11.3 | [-5.7, 26.0] | 0.249 | 1,2,3 |
| airline | D1 | L0 - mean(L1-L4) | accuracy | 0.5 | pp | 25.3 | [14.6, 36.6] | <0.001 | 1,2,3 |
| airline | D2 | L1-L4 - L0 | share missing | 0.5 | pp | 27.6 | [14.7, 41.8] | <0.001 | 1,2,3 |
| airline | D3 | L1-L4 - L0 | share wrong-argument | 0.5 | pp | 0.3 | [-8.9, 8.9] | 0.969 | 1,2,3 |
| airline | D4 | L1 - L0 | tokens per success | 0.5 | tokens | 259.7k | [107.3k, 695.6k] | <0.001 | 1,2,3 |
| airline | D5 | L2 - L0 | tokens per success | 0.5 | tokens | 249.6k | [108.6k, 626.3k] | <0.001 | 1,2,3 |
| airline | D6 | L3 - L0 | tokens per success | 0.5 | tokens | 143.1k | [58.0k, 319.4k] | <0.001 | 1,2,3 |
| airline | D7 | L4 - L0 | tokens per success | 0.5 | tokens | 290.4k | [130.4k, 720.0k] | <0.001 | 1,2,3 |
| airline | D8 | L1-L4 - L0 | wrong-argument given matched | 0.5 | pp | 8.4 | [-3.3, 19.2] | 0.195 | 1,2,3 |
| airline | D1 | L0 - mean(L1-L4) | accuracy | 0.7 | pp | 16.4 | [7.2, 26.1] | <0.001 | 1,2,3 |
| airline | D2 | L1-L4 - L0 | share missing | 0.7 | pp | 17.9 | [6.7, 30.8] | <0.001 | 1,2,3 |
| airline | D3 | L1-L4 - L0 | share wrong-argument | 0.7 | pp | 0.7 | [-7.3, 7.5] | 0.896 | 1,2,3 |
| airline | D4 | L1 - L0 | tokens per success | 0.7 | tokens | 161.3k | [72.4k, 362.6k] | <0.001 | 1,2,3 |
| airline | D5 | L2 - L0 | tokens per success | 0.7 | tokens | 188.5k | [82.6k, 405.3k] | <0.001 | 1,2,3 |
| airline | D6 | L3 - L0 | tokens per success | 0.7 | tokens | 64.6k | [18.7k, 148.3k] | 0.005 | 1,2,3 |
| airline | D7 | L4 - L0 | tokens per success | 0.7 | tokens | 137.3k | [60.0k, 301.2k] | <0.001 | 1,2,3 |
| airline | D8 | L1-L4 - L0 | wrong-argument given matched | 0.7 | pp | 5.3 | [-3.8, 13.9] | 0.284 | 1,2,3 |
| retail | A1 | L3 - L2 | accuracy | 0.3 | pp | 0.7 | [-5.7, 6.3] | 0.839 | 1,2,3 |
| retail | A2 | L3 - L2 | accuracy | 0.5 | pp | 0.4 | [-5.0, 6.1] | 0.868 | 1,2,3 |
| retail | A3 | L3 - L2 | accuracy | 0.7 | pp | 2.0 | [-2.8, 6.6] | 0.388 | 1,2,3 |
| retail | A4 | gap: max - min of L1-L4 | accuracy | 0.3 | pp | 2.1 | [1.4, 9.0] | 0.887 | 1,2,3 |
| retail | A5 | gap: max - min of L1-L4 | accuracy | 0.5 | pp | 0.9 | [1.1, 8.2] | 0.987 | 1,2,3 |
| retail | A6 | gap: max - min of L1-L4 | accuracy | 0.7 | pp | 2.2 | [1.3, 8.5] | 0.817 | 1,2,3 |
| retail | A7 | gap(0.3) - gap(0.7) | accuracy | 0.3 vs 0.7 | pp | -0.1 | [-4.9, 5.3] | 0.953 | 1,2,3 |
| retail | A8 | L4 - best single of L1-L3 | accuracy | pooled | pp | 0.4 | [-3.6, 3.1] | 0.947 | 1,2,3 |
| retail | A9 | H2 interaction I = (e_rec + e_dia)/2, L2 vs L3 | leaf error rate | pooled | pp | -1.3 | [-3.3, 0.9] | 0.236 | 1,2,3 |
| retail | E1 | L3 - L2 (H1a margin) | accuracy | 0.5 | pp | 0.4 | [-5.0, 6.1] | <0.001 | 1,2,3 |
| retail | E2 | best single - L4 (H4 shortfall) | accuracy | pooled | pp | -0.4 | [-3.1, 3.6] | <0.001 | 1,2,3 |
| retail | B1 | L1 - L2 | share missing | pooled | pp | -1.1 | [-3.6, 1.3] | 0.406 | 1,2,3 |
| retail | B2 | L3 - L2 | share missing | pooled | pp | -2.9 | [-6.0, 0.2] | 0.074 | 1,2,3 |
| retail | B3 | L3 - L1 | confusion rate | pooled | pp | 1.8 | [-0.5, 4.2] | 0.142 | 1,2,3 |
| retail | B4 | L3 - L2 | confusion rate | pooled | pp | 1.4 | [-1.1, 3.8] | 0.272 | 1,2,3 |
| retail | B5 | L3 - L4 | confusion rate | pooled | pp | 0.3 | [-1.8, 2.5] | 0.820 | 1,2,3 |
| retail | A8 | L4 - best single of L1-L3 | accuracy | 0.3 | pp | -0.2 | [-6.2, 3.9] | 0.693 | 1,2,3 |
| retail | A9 | H2 interaction I = (e_rec + e_dia)/2, L2 vs L3 | leaf error rate | 0.3 | pp | 0.1 | [-3.2, 3.5] | 0.960 | 1,2,3 |
| retail | E2 | best single - L4 (H4 shortfall) | accuracy | 0.3 | pp | 0.2 | [-3.9, 6.2] | <0.001 | 1,2,3 |
| retail | B1 | L1 - L2 | share missing | 0.3 | pp | -1.5 | [-6.8, 3.8] | 0.619 | 1,2,3 |
| retail | B2 | L3 - L2 | share missing | 0.3 | pp | -2.5 | [-8.0, 3.1] | 0.429 | 1,2,3 |
| retail | B3 | L3 - L1 | confusion rate | 0.3 | pp | 3.6 | [0.0, 7.1] | 0.055 | 1,2,3 |
| retail | B4 | L3 - L2 | confusion rate | 0.3 | pp | 3.2 | [-0.6, 7.1] | 0.132 | 1,2,3 |
| retail | B5 | L3 - L4 | confusion rate | 0.3 | pp | 1.6 | [-2.3, 5.5] | 0.480 | 1,2,3 |
| retail | A8 | L4 - best single of L1-L3 | accuracy | 0.5 | pp | -0.1 | [-6.3, 3.4] | 0.609 | 1,2,3 |
| retail | A9 | H2 interaction I = (e_rec + e_dia)/2, L2 vs L3 | leaf error rate | 0.5 | pp | -1.2 | [-5.2, 2.9] | 0.520 | 1,2,3 |
| retail | E2 | best single - L4 (H4 shortfall) | accuracy | 0.5 | pp | 0.1 | [-3.4, 6.3] | 0.001 | 1,2,3 |
| retail | B1 | L1 - L2 | share missing | 0.5 | pp | -0.8 | [-5.5, 3.5] | 0.735 | 1,2,3 |
| retail | B2 | L3 - L2 | share missing | 0.5 | pp | -2.1 | [-7.4, 3.2] | 0.484 | 1,2,3 |
| retail | B3 | L3 - L1 | confusion rate | 0.5 | pp | 1.3 | [-2.9, 5.5] | 0.593 | 1,2,3 |
| retail | B4 | L3 - L2 | confusion rate | 0.5 | pp | -0.6 | [-4.5, 3.2] | 0.793 | 1,2,3 |
| retail | B5 | L3 - L4 | confusion rate | 0.5 | pp | -0.6 | [-4.5, 3.6] | 0.791 | 1,2,3 |
| retail | A8 | L4 - best single of L1-L3 | accuracy | 0.7 | pp | 0.0 | [-6.1, 4.7] | 0.908 | 1,2,3 |
| retail | A9 | H2 interaction I = (e_rec + e_dia)/2, L2 vs L3 | leaf error rate | 0.7 | pp | -2.8 | [-6.2, 0.5] | 0.098 | 1,2,3 |
| retail | E2 | best single - L4 (H4 shortfall) | accuracy | 0.7 | pp | 0.0 | [-4.7, 6.1] | 0.001 | 1,2,3 |
| retail | B1 | L1 - L2 | share missing | 0.7 | pp | -1.1 | [-5.8, 3.4] | 0.685 | 1,2,3 |
| retail | B2 | L3 - L2 | share missing | 0.7 | pp | -4.2 | [-8.6, 0.4] | 0.089 | 1,2,3 |
| retail | B3 | L3 - L1 | confusion rate | 0.7 | pp | 0.6 | [-2.3, 3.2] | 0.750 | 1,2,3 |
| retail | B4 | L3 - L2 | confusion rate | 0.7 | pp | 1.6 | [-1.9, 5.2] | 0.407 | 1,2,3 |
| retail | B5 | L3 - L4 | confusion rate | 0.7 | pp | 0.0 | [-3.6, 3.2] | 1.000 | 1,2,3 |
| retail | rho | TPS(L2) / TPS(L3) | tokens per success | 0.3 | ratio | 0.98 | [0.84, 1.13] |  | 1,2,3 |
| retail | rho | TPS(L2) / TPS(L3) | tokens per success | 0.5 | ratio | 0.99 | [0.88, 1.11] |  | 1,2,3 |
| retail | rho | TPS(L2) / TPS(L3) | tokens per success | 0.7 | ratio | 0.91 | [0.82, 1.01] |  | 1,2,3 |
| retail | rho4 | TPS(L4) / TPS(best single of L1-L3) | tokens per success | pooled | ratio | 1.03 | [0.99, 1.17] |  | 1,2,3 |
| retail | kappa | TPS(L4) / TPS(L2) | tokens per success | pooled | ratio | 1.08 | [0.99, 1.16] |  | 1,2,3 |
| retail | rho4 | TPS(L4) / TPS(best single of L1-L3) | tokens per success | 0.3 | ratio | 1.07 | [0.97, 1.24] |  | 1,2,3 |
| retail | kappa | TPS(L4) / TPS(L2) | tokens per success | 0.3 | ratio | 1.05 | [0.91, 1.22] |  | 1,2,3 |
| retail | rho4 | TPS(L4) / TPS(best single of L1-L3) | tokens per success | 0.5 | ratio | 1.08 | [0.99, 1.24] |  | 1,2,3 |
| retail | kappa | TPS(L4) / TPS(L2) | tokens per success | 0.5 | ratio | 1.09 | [0.97, 1.22] |  | 1,2,3 |
| retail | rho4 | TPS(L4) / TPS(best single of L1-L3) | tokens per success | 0.7 | ratio | 0.99 | [0.91, 1.22] |  | 1,2,3 |
| retail | kappa | TPS(L4) / TPS(L2) | tokens per success | 0.7 | ratio | 1.09 | [0.96, 1.24] |  | 1,2,3 |
| retail | pi1 | L0 - L1 | accuracy | 0.3 | pp | 4.4 | [-0.2, 9.1] |  | 1,2,3 |
| retail | pi2 | under-pressure share, L1-L4 | share of gold-write decisions | pooled | % | 92.9 | [89.3, 95.9] |  | 1,2,3 |
| retail | pi2 | under-pressure share, L1-L4 | share of gold-write decisions | 0.3 | % | 93.0 | [89.3, 96.0] |  | 1,2,3 |
| retail | pi2 | under-pressure share, L1-L4 | share of gold-write decisions | 0.5 | % | 92.6 | [89.0, 95.7] |  | 1,2,3 |
| retail | pi2 | under-pressure share, L1-L4 | share of gold-write decisions | 0.7 | % | 93.2 | [89.5, 96.2] |  | 1,2,3 |
| retail | D1 | L0 - mean(L1-L4) | accuracy | pooled | pp | 3.1 | [-0.5, 6.5] | 0.095 | 1,2,3 |
| retail | D2 | L1-L4 - L0 | share missing | pooled | pp | 3.8 | [1.0, 6.7] | 0.012 | 1,2,3 |
| retail | D3 | L1-L4 - L0 | share wrong-argument | pooled | pp | -0.1 | [-2.9, 2.6] | 0.904 | 1,2,3 |
| retail | D4 | L1 - L0 | tokens per success | pooled | tokens | -29.4k | [-55.9k, -7.4k] | 0.012 | 1,2,3 |
| retail | D5 | L2 - L0 | tokens per success | pooled | tokens | -29.1k | [-53.9k, -7.8k] | 0.008 | 1,2,3 |
| retail | D6 | L3 - L0 | tokens per success | pooled | tokens | -19.6k | [-42.8k, 0.6k] | 0.068 | 1,2,3 |
| retail | D7 | L4 - L0 | tokens per success | pooled | tokens | -12.7k | [-36.6k, 7.7k] | 0.244 | 1,2,3 |
| retail | D8 | L1-L4 - L0 | wrong-argument given matched | pooled | pp | 0.6 | [-3.0, 4.1] | 0.721 | 1,2,3 |
| retail | D1 | L0 - mean(L1-L4) | accuracy | 0.3 | pp | 5.4 | [1.1, 9.4] | 0.016 | 1,2,3 |
| retail | D2 | L1-L4 - L0 | share missing | 0.3 | pp | 6.1 | [2.6, 9.6] | <0.001 | 1,2,3 |
| retail | D3 | L1-L4 - L0 | share wrong-argument | 0.3 | pp | -0.3 | [-3.8, 3.0] | 0.847 | 1,2,3 |
| retail | D4 | L1 - L0 | tokens per success | 0.3 | tokens | -37.2k | [-65.7k, -12.1k] | 0.005 | 1,2,3 |
| retail | D5 | L2 - L0 | tokens per success | 0.3 | tokens | -33.5k | [-68.1k, 0.2k] | 0.053 | 1,2,3 |
| retail | D6 | L3 - L0 | tokens per success | 0.3 | tokens | -29.0k | [-57.9k, -1.1k] | 0.043 | 1,2,3 |
| retail | D7 | L4 - L0 | tokens per success | 0.3 | tokens | -23.0k | [-52.1k, 4.9k] | 0.121 | 1,2,3 |
| retail | D8 | L1-L4 - L0 | wrong-argument given matched | 0.3 | pp | 0.9 | [-3.3, 5.2] | 0.671 | 1,2,3 |
| retail | D1 | L0 - mean(L1-L4) | accuracy | 0.5 | pp | 2.7 | [-1.1, 6.4] | 0.168 | 1,2,3 |
| retail | D2 | L1-L4 - L0 | share missing | 0.5 | pp | 3.3 | [0.1, 6.2] | 0.041 | 1,2,3 |
| retail | D3 | L1-L4 - L0 | share wrong-argument | 0.5 | pp | -0.2 | [-2.9, 2.4] | 0.893 | 1,2,3 |
| retail | D4 | L1 - L0 | tokens per success | 0.5 | tokens | -26.1k | [-55.9k, 3.7k] | 0.083 | 1,2,3 |
| retail | D5 | L2 - L0 | tokens per success | 0.5 | tokens | -31.3k | [-55.6k, -6.8k] | 0.013 | 1,2,3 |
| retail | D6 | L3 - L0 | tokens per success | 0.5 | tokens | -28.2k | [-54.1k, -5.0k] | 0.018 | 1,2,3 |
| retail | D7 | L4 - L0 | tokens per success | 0.5 | tokens | -12.6k | [-39.9k, 13.8k] | 0.346 | 1,2,3 |
| retail | D8 | L1-L4 - L0 | wrong-argument given matched | 0.5 | pp | 0.4 | [-3.1, 3.8] | 0.809 | 1,2,3 |
| retail | D1 | L0 - mean(L1-L4) | accuracy | 0.7 | pp | 1.2 | [-2.5, 4.9] | 0.521 | 1,2,3 |
| retail | D2 | L1-L4 - L0 | share missing | 0.7 | pp | 2.1 | [-0.9, 5.1] | 0.193 | 1,2,3 |
| retail | D3 | L1-L4 - L0 | share wrong-argument | 0.7 | pp | 0.1 | [-2.7, 2.7] | 0.973 | 1,2,3 |
| retail | D4 | L1 - L0 | tokens per success | 0.7 | tokens | -25.1k | [-53.4k, 0.5k] | 0.058 | 1,2,3 |
| retail | D5 | L2 - L0 | tokens per success | 0.7 | tokens | -22.8k | [-50.2k, 2.7k] | 0.077 | 1,2,3 |
| retail | D6 | L3 - L0 | tokens per success | 0.7 | tokens | -2.1k | [-27.0k, 22.8k] | 0.869 | 1,2,3 |
| retail | D7 | L4 - L0 | tokens per success | 0.7 | tokens | -3.6k | [-31.4k, 25.9k] | 0.785 | 1,2,3 |
| retail | D8 | L1-L4 - L0 | wrong-argument given matched | 0.7 | pp | 0.6 | [-2.8, 3.8] | 0.762 | 1,2,3 |
