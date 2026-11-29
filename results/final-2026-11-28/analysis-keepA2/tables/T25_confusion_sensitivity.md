**Post-hoc H3b confusion sensitivity (written after the seed 1-2 outcomes were seen, PREREG A4; descriptive, no verdict): B3-B5 and confusion rates with leaf confusions on payment_id, payment_method_id and new_item_ids[] not counted (record confusions kept). Same bootstrap W, percentile 95% CIs, Holm over the RQ3 family as in the primary, for comparability only. Construct caveat: for payment_id, payment_method_id and new_item_ids the tools accept only the customer's own payment methods and ordered products' variants, so a wrong value there counts as same-customer confusion almost automatically (airline 32 L4 r=0.7 counts although the user asked for that gift card). Sensitivity: A2 blocks kept.**

| Statistic | Primary [95% CI] Holm p | Without payment_id, payment_method_id and new_item_ids[] [95% CI] Holm p | Seeds |
|---|---|---|---|
| B3 (L3 - L1, r-pooled), pp | +1.0 [-1.0, +3.2] p=1.000 | +0.2 [-1.1, +1.6] p=1.000 | 1,2,3 |
| B4 (L3 - L2, r-pooled), pp | +0.8 [-1.3, +2.9] p=1.000 | -0.7 [-2.2, +0.7] p=1.000 | 1,2,3 |
| B5 (L3 - L4, r-pooled), pp | -0.9 [-3.0, +0.9] p=1.000 | -0.7 [-1.8, +0.3] p=0.916 | 1,2,3 |
| H3b rule (descriptive) | inconclusive | inconclusive (not a verdict) |  |
| confusion rate L0, % | 8.5 [5.4, 11.9] | 2.8 [1.0, 4.7] | 1,2,3 |
| confusion rate L1, r-pooled, % | 9.0 [6.2, 12.1] | 2.8 [1.4, 4.3] | 1,2,3 |
| confusion rate L2, r-pooled, % | 9.3 [6.4, 12.7] | 3.6 [2.1, 5.3] | 1,2,3 |
| confusion rate L3, r-pooled, % | 10.1 [6.9, 13.5] | 2.9 [1.4, 4.7] | 1,2,3 |
| confusion rate L4, r-pooled, % | 11.0 [8.1, 14.0] | 3.6 [2.2, 5.2] | 1,2,3 |
| payment_id: wrong leaves flagged as confusion | 115/115 (s1 42/42, s2 45/45, s3 28/28) | excluded |  |
| payment_method_id: wrong leaves flagged as confusion | 102/102 (s1 30/30, s2 39/39, s3 33/33) | excluded |  |
| new_item_ids[]: wrong leaves flagged as confusion | 233/295 (s1 72/88, s2 90/97, s3 71/110) | excluded |  |
| other: wrong leaves flagged as confusion | 361/1165 (s1 117/349, s2 77/442, s3 167/374) | kept |  |
| share of confusion leaves on excluded arguments, % | 55.5 (450/811) |  |  |
