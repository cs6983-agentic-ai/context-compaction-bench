**Post-hoc H3b confusion sensitivity (written after the seed 1-2 outcomes were seen, PREREG A4; descriptive, no verdict): B3-B5 and confusion rates with leaf confusions on payment_id, payment_method_id and new_item_ids[] not counted (record confusions kept). Same bootstrap W, percentile 95% CIs, Holm over the RQ3 family as in the primary, for comparability only. Construct caveat: for payment_id, payment_method_id and new_item_ids the tools accept only the customer's own payment methods and ordered products' variants, so a wrong value there counts as same-customer confusion almost automatically (airline 32 L4 r=0.7 counts although the user asked for that gift card). Primary (A2 applied).**

| Statistic | Primary [95% CI] Holm p | Without payment_id, payment_method_id and new_item_ids[] [95% CI] Holm p | Seeds |
|---|---|---|---|
| B3 (L3 - L1, r-pooled), pp | +1.1 [-1.1, +3.3] p=1.000 | +0.2 [-1.2, +1.7] p=1.000 | 1,2,3 |
| B4 (L3 - L2, r-pooled), pp | +0.8 [-1.4, +3.0] p=1.000 | -0.7 [-2.3, +0.7] p=1.000 | 1,2,3 |
| B5 (L3 - L4, r-pooled), pp | -0.9 [-3.0, +1.1] p=1.000 | -0.7 [-1.9, +0.4] p=0.916 | 1,2,3 |
| H3b rule (descriptive) | inconclusive | inconclusive (not a verdict) |  |
| confusion rate L0, % | 8.9 [5.6, 12.5] | 3.0 [1.1, 5.0] | 1,2,3 |
| confusion rate L1, r-pooled, % | 9.5 [6.5, 12.6] | 2.9 [1.4, 4.5] | 1,2,3 |
| confusion rate L2, r-pooled, % | 9.7 [6.6, 13.3] | 3.8 [2.2, 5.5] | 1,2,3 |
| confusion rate L3, r-pooled, % | 10.5 [7.3, 14.1] | 3.1 [1.4, 4.9] | 1,2,3 |
| confusion rate L4, r-pooled, % | 11.4 [8.4, 14.5] | 3.8 [2.4, 5.4] | 1,2,3 |
| payment_id: wrong leaves flagged as confusion | 115/115 (s1 42/42, s2 45/45, s3 28/28) | excluded |  |
| payment_method_id: wrong leaves flagged as confusion | 102/102 (s1 30/30, s2 39/39, s3 33/33) | excluded |  |
| new_item_ids[]: wrong leaves flagged as confusion | 232/294 (s1 71/87, s2 90/97, s3 71/110) | excluded |  |
| other: wrong leaves flagged as confusion | 361/1162 (s1 117/349, s2 77/442, s3 167/371) | kept |  |
| share of confusion leaves on excluded arguments, % | 55.4 (449/810) |  |  |
