**Cache-aware tokens per success (descriptive sensitivity, no verdict). PREREG: every prompt token counted (w=1). Cached x w: prompt tokens that repeat the previous call's exact token prefix in the same episode are priced at w = 0.5 and 0.1 of an uncached token (assumed provider discounts); completion tokens at 1. L1-L4 r-pooled; vs L0 = paired difference; 95% CIs from the task-clustered bootstrap (seed 20261207, 2000 replicates). Cache hits = cached share of all prompt tokens.**

| scope | policy | weighting | TPS | TPS 95% CI | vs L0 | vs L0 95% CI | cache hits |
|---|---|---|---|---|---|---|---|
| all | L0 | PREREG (w=1) | 214.8k | [185.9k, 251.9k] |  |  | 83.6% |
| all | L1 | PREREG (w=1) | 227.9k | [196.2k, 266.5k] | 13.1k | [-9.4k, 37.1k] | 76.0% |
| all | L2 | PREREG (w=1) | 229.0k | [196.4k, 266.9k] | 14.2k | [-7.4k, 38.3k] | 75.6% |
| all | L3 | PREREG (w=1) | 225.9k | [194.3k, 262.8k] | 11.1k | [-8.9k, 31.4k] | 64.7% |
| all | L4 | PREREG (w=1) | 242.4k | [207.5k, 283.2k] | 27.6k | [6.3k, 51.4k] | 65.0% |
| all | L0 | cached x0.5 | 126.9k | [110.3k, 148.0k] |  |  | 83.6% |
| all | L1 | cached x0.5 | 143.7k | [124.2k, 167.2k] | 16.8k | [3.4k, 31.7k] | 76.0% |
| all | L2 | cached x0.5 | 144.9k | [125.3k, 168.1k] | 18.0k | [5.0k, 32.6k] | 75.6% |
| all | L3 | cached x0.5 | 155.1k | [134.1k, 179.4k] | 28.2k | [15.8k, 42.1k] | 64.7% |
| all | L4 | cached x0.5 | 166.0k | [142.8k, 192.6k] | 39.1k | [25.0k, 55.5k] | 65.0% |
| all | L0 | cached x0.1 | 56.6k | [49.9k, 65.0k] |  |  | 83.6% |
| all | L1 | cached x0.1 | 76.3k | [66.6k, 87.9k] | 19.7k | [13.4k, 27.5k] | 76.0% |
| all | L2 | cached x0.1 | 77.7k | [67.8k, 89.0k] | 21.1k | [14.5k, 28.5k] | 75.6% |
| all | L3 | cached x0.1 | 98.4k | [85.9k, 112.9k] | 41.8k | [33.5k, 51.2k] | 64.7% |
| all | L4 | cached x0.1 | 104.9k | [90.8k, 120.6k] | 48.3k | [38.8k, 59.8k] | 65.0% |
| airline | L0 | PREREG (w=1) | 151.4k | [109.4k, 217.1k] |  |  | 83.3% |
| airline | L1 | PREREG (w=1) | 404.0k | [244.7k, 748.6k] | 252.7k | [123.1k, 552.4k] | 81.1% |
| airline | L2 | PREREG (w=1) | 411.4k | [256.0k, 730.8k] | 260.0k | [127.5k, 548.4k] | 81.3% |
| airline | L3 | PREREG (w=1) | 282.8k | [188.9k, 468.1k] | 131.5k | [62.3k, 266.1k] | 68.3% |
| airline | L4 | PREREG (w=1) | 375.5k | [233.4k, 684.9k] | 224.2k | [106.4k, 495.6k] | 68.9% |
| airline | L0 | cached x0.5 | 90.8k | [66.3k, 129.1k] |  |  | 83.3% |
| airline | L1 | cached x0.5 | 247.9k | [151.0k, 457.0k] | 157.1k | [77.8k, 341.2k] | 81.1% |
| airline | L2 | cached x0.5 | 252.4k | [157.8k, 447.5k] | 161.6k | [80.4k, 338.8k] | 81.3% |
| airline | L3 | cached x0.5 | 191.7k | [127.8k, 318.2k] | 100.9k | [52.9k, 198.3k] | 68.3% |
| airline | L4 | cached x0.5 | 253.3k | [157.5k, 462.0k] | 162.4k | [82.1k, 349.1k] | 68.9% |
| airline | L0 | cached x0.1 | 42.4k | [31.3k, 59.6k] |  |  | 83.3% |
| airline | L1 | cached x0.1 | 123.0k | [75.6k, 224.4k] | 80.6k | [40.9k, 170.2k] | 81.1% |
| airline | L2 | cached x0.1 | 125.3k | [78.4k, 222.3k] | 82.9k | [43.1k, 169.3k] | 81.3% |
| airline | L3 | cached x0.1 | 118.9k | [79.2k, 196.5k] | 76.5k | [44.0k, 140.7k] | 68.3% |
| airline | L4 | cached x0.1 | 155.5k | [96.3k, 282.2k] | 113.1k | [62.3k, 230.0k] | 68.9% |
| retail | L0 | PREREG (w=1) | 234.0k | [198.4k, 279.1k] |  |  | 83.6% |
| retail | L1 | PREREG (w=1) | 204.7k | [175.7k, 241.5k] | -29.4k | [-55.9k, -7.4k] | 74.7% |
| retail | L2 | PREREG (w=1) | 205.0k | [174.5k, 242.4k] | -29.1k | [-53.9k, -7.8k] | 74.1% |
| retail | L3 | PREREG (w=1) | 214.5k | [182.9k, 253.6k] | -19.6k | [-42.8k, 0.6k] | 63.8% |
| retail | L4 | PREREG (w=1) | 221.3k | [189.0k, 260.9k] | -12.7k | [-36.6k, 7.7k] | 64.0% |
| retail | L0 | cached x0.5 | 137.8k | [117.5k, 163.3k] |  |  | 83.6% |
| retail | L1 | cached x0.5 | 129.9k | [112.4k, 152.2k] | -7.9k | [-22.7k, 5.2k] | 74.7% |
| retail | L2 | cached x0.5 | 130.8k | [112.2k, 153.7k] | -7.1k | [-21.1k, 5.8k] | 74.1% |
| retail | L3 | cached x0.5 | 147.7k | [126.8k, 172.7k] | 9.8k | [-3.8k, 23.1k] | 63.8% |
| retail | L4 | cached x0.5 | 152.2k | [130.8k, 177.9k] | 14.3k | [0.5k, 27.7k] | 64.0% |
| retail | L0 | cached x0.1 | 60.9k | [52.8k, 70.9k] |  |  | 83.6% |
| retail | L1 | cached x0.1 | 70.1k | [61.4k, 81.1k] | 9.2k | [2.5k, 15.6k] | 74.7% |
| retail | L2 | cached x0.1 | 71.4k | [62.1k, 82.6k] | 10.5k | [4.2k, 16.8k] | 74.1% |
| retail | L3 | cached x0.1 | 94.3k | [82.1k, 109.1k] | 33.3k | [25.8k, 41.8k] | 63.8% |
| retail | L4 | cached x0.1 | 96.9k | [84.3k, 111.6k] | 36.0k | [28.1k, 44.7k] | 64.0% |
