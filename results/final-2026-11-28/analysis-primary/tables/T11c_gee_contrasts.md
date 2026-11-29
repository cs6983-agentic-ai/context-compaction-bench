**GEE analogues of the planned contrasts for the PREREG §8.6 models (T1 IDs; e_rec, e_dia and A9 = I as in PREREG §7.3, on the log-odds of leaf error, conditional on write tool and tokens since visible). PREREG §8.6 robustness models (FP2 §2.6 with GEE in place of random task intercepts; D34, D64): binomial-logit GEE, clusters = task, exchangeable working correlation (independence where exchangeable does not converge; see T10c_gee_models), robust (sandwich) SEs and 95% Wald CIs. accuracy_tool: one row per effective gold write, condition (L0 reference) + write tool (nests domain). leaf_error: one row per high-information leaf in the H2 strata (L0-run label; derived and low-information leaves dropped; a missing write's leaves are wrong), condition x provenance (record-only reference) + write tool + tokens since visible in the L0 run (per 1k). Robustness check only; p unadjusted; no verdicts (PREREG §8.6). A8 picks the best single policy in-sample, so its p is optimistic.**

| ID | Model | Contrast | r | Odds ratio | 95% CI | Statistic | p |
|---|---|---|---|---|---|---|---|
| A1 | accuracy_tool | L3 vs L2 | 0.3 | 1.15 | [0.903, 1.48] | 1.15 (Wald z, robust) | 0.252 |
| A2 | accuracy_tool | L3 vs L2 | 0.5 | 1.12 | [0.901, 1.39] | 1.02 (Wald z, robust) | 0.307 |
| A3 | accuracy_tool | L3 vs L2 | 0.7 | 1.22 | [0.99, 1.51] | 1.87 (Wald z, robust) | 0.062 |
| A4 | accuracy_tool | L1-L4 equal | 0.3 |  |  | 1.43 (Wald chi2 (3 df), robust) | 0.698 |
| A5 | accuracy_tool | L1-L4 equal | 0.5 |  |  | 1.4 (Wald chi2 (3 df), robust) | 0.705 |
| A6 | accuracy_tool | L1-L4 equal | 0.7 |  |  | 4.83 (Wald chi2 (3 df), robust) | 0.185 |
| A8 | accuracy_tool | L4 vs best single (L3) | pooled | 0.917 | [0.789, 1.06] | -1.14 (Wald z, robust) | 0.256 |
| e_rec | leaf_error | L2 vs L3, record-only | pooled | 1.06 | [0.848, 1.33] | 0.525 (Wald z, robust) | 0.599 |
| e_dia | leaf_error | L3 vs L2, dialogue | pooled | 0.707 | [0.549, 0.91] | -2.7 (Wald z, robust) | 0.007 |
| A9 | leaf_error | I = (e_rec + e_dia)/2 | pooled | 0.866 | [0.753, 0.997] | -2 (Wald z, robust) | 0.045 |
