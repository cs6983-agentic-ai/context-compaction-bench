# PREREG A5: airline compaction effect at step caps 44 and 88

- cap 44: results/2026-12-04-airline-cap88-qwen3.5-9b/eval-cap44
- cap 88: results/2026-12-04-airline-cap88-qwen3.5-9b/eval
- reference: results/2026-11-25-core-qwen3.5-9b-seed1-dtai/eval, results/2026-11-25-core-qwen3.5-9b-seed2/eval, results/2026-11-26-core-qwen3.5-9b-seed3-dtai/eval
- Seeds 4, 5, 6; 988 airline episodes per cap; paired task-clustered bootstrap (2000 replicates).

| % (difference: pp), 95% CI | cap 44 | cap 88 | 88 − 44 |
|---|---|---|---|
| Drop D, L0 − mean(L1–L4) | 28.3 [17.1, 39.4] | 22.7 [12.0, 33.6] | -5.5 [-7.6, -3.8] |
| Wrong argument among writes made, L1–L4 | 22.5 [10.4, 36.4] | 24.6 [13.4, 37.2] | 2.1 [0.1, 4.8] |
| L3 − mean(L1, L2) accuracy | 17.1 [8.0, 28.0] | 15.0 [7.5, 23.8] | -2.1 [-5.7, 1.5] |
| L1+L2 episodes ending at the cap | 41.4 [30.7, 52.2] | 14.3 [6.4, 22.6] | |
| L1–L4 episodes ending at the cap | 33.2 [23.1, 43.5] | 11.5 [5.3, 18.5] | |
| L0 episodes ending at the cap | 1.3 [0.0, 4.0] | 0.0 [0.0, 0.0] | |
| Headroom (missing writes of capped episodes), L1–L4 | 25.6 [16.8, 34.6] | 9.7 [4.5, 15.5] | |
| Headroom, L0 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | |

Recovery fraction G = (D(44) − D(88)) / (headroom L1–L4 − headroom L0 at 44): 0.216 [0.151, 0.299]. Wrong argument among the 139 late L1–L4 writes (made after the cap-44 cut): 38.8 [25.6, 49.4]; L0 at 88: 13.6 [4.5, 22.5]; excess 25.3 [16.0, 33.8] pp. Drop at any larger cap if capped episodes only fill missing writes: 13.0 to 22.7 pp.

Descriptive: D(88)/D(44) 0.804 [0.672, 0.878]; D(88) − 0.5 · D(44) 8.6 [3.2, 14.2] pp. Wall-clock timeouts: 0 at 44, 0 at 88.

**Verdict: loss persists at 2x steps.** (inconclusive: D(44) lower bound <= 0; recovers with more steps: G lower bound > 0.5 and late-write excess lower bound <= 5 pp; loss persists at 2x steps: G upper bound < 0.5; otherwise mixed. A loss that persists at 88 may need more than 88 steps or never recover: this run cannot tell which.)

Consistency check (cap 44 − seeds 1–3: drop 5.2 [-4.6, 14.9] pp, L1+L2 cap rate 4.1 [-0.9, 9.0] pp; each CI must contain 0; it detects only large drift): consistent.
