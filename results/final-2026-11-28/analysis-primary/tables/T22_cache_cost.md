**Cache-aware tokens per success (descriptive sensitivity, no verdict). PREREG: every prompt token counted (w=1). Cached x w: prompt tokens that repeat the previous call's exact token prefix in the same episode are priced at w = 0.5 and 0.1 of an uncached token (assumed provider discounts); completion tokens at 1. L1-L4 r-pooled; vs L0 = paired difference; 95% CIs from the task-clustered bootstrap (seed 20261207, 2000 replicates). Cache hits = cached share of all prompt tokens.**

| scope | policy | weighting | TPS | TPS 95% CI | vs L0 | vs L0 95% CI | cache hits |
|---|---|---|---|---|---|---|---|
| all | L0 | PREREG (w=1) | 213.2k | [184.3k, 249.9k] |  |  | 83.5% |
| all | L1 | PREREG (w=1) | 228.0k | [196.2k, 266.6k] | 14.8k | [-7.5k, 38.9k] | 76.0% |
| all | L2 | PREREG (w=1) | 228.5k | [196.0k, 266.9k] | 15.3k | [-6.3k, 39.4k] | 75.6% |
| all | L3 | PREREG (w=1) | 225.6k | [193.9k, 262.6k] | 12.4k | [-7.3k, 32.8k] | 64.7% |
| all | L4 | PREREG (w=1) | 242.0k | [206.9k, 283.2k] | 28.8k | [7.1k, 52.7k] | 65.0% |
| all | L0 | cached x0.5 | 126.0k | [109.4k, 146.9k] |  |  | 83.5% |
| all | L1 | cached x0.5 | 143.7k | [124.3k, 167.2k] | 17.7k | [4.6k, 32.7k] | 76.0% |
| all | L2 | cached x0.5 | 144.6k | [125.0k, 167.8k] | 18.6k | [5.9k, 33.5k] | 75.6% |
| all | L3 | cached x0.5 | 154.9k | [133.9k, 179.0k] | 28.9k | [16.8k, 43.2k] | 64.7% |
| all | L4 | cached x0.5 | 165.7k | [142.3k, 192.5k] | 39.7k | [25.6k, 56.3k] | 65.0% |
| all | L0 | cached x0.1 | 56.2k | [49.5k, 64.5k] |  |  | 83.5% |
| all | L1 | cached x0.1 | 76.3k | [66.5k, 87.9k] | 20.1k | [13.7k, 27.9k] | 76.0% |
| all | L2 | cached x0.1 | 77.5k | [67.6k, 88.9k] | 21.3k | [14.8k, 28.8k] | 75.6% |
| all | L3 | cached x0.1 | 98.3k | [85.7k, 112.8k] | 42.1k | [33.8k, 51.6k] | 64.7% |
| all | L4 | cached x0.1 | 104.7k | [90.6k, 120.6k] | 48.5k | [38.8k, 60.2k] | 65.0% |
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
| retail | L0 | PREREG (w=1) | 231.9k | [196.2k, 277.3k] |  |  | 83.6% |
| retail | L1 | PREREG (w=1) | 204.7k | [175.7k, 241.5k] | -27.2k | [-54.0k, -4.6k] | 74.7% |
| retail | L2 | PREREG (w=1) | 204.4k | [174.0k, 241.8k] | -27.5k | [-51.6k, -6.1k] | 74.1% |
| retail | L3 | PREREG (w=1) | 214.1k | [182.8k, 252.9k] | -17.8k | [-41.2k, 2.6k] | 63.8% |
| retail | L4 | PREREG (w=1) | 220.6k | [188.4k, 260.3k] | -11.3k | [-34.8k, 10.0k] | 64.0% |
| retail | L0 | cached x0.5 | 136.6k | [116.4k, 162.5k] |  |  | 83.6% |
| retail | L1 | cached x0.5 | 129.9k | [112.3k, 152.2k] | -6.7k | [-21.9k, 7.0k] | 74.7% |
| retail | L2 | cached x0.5 | 130.4k | [112.0k, 153.3k] | -6.2k | [-20.2k, 6.6k] | 74.1% |
| retail | L3 | cached x0.5 | 147.4k | [126.7k, 172.4k] | 10.8k | [-2.8k, 24.1k] | 63.8% |
| retail | L4 | cached x0.5 | 151.7k | [130.5k, 177.6k] | 15.1k | [1.3k, 29.2k] | 64.0% |
| retail | L0 | cached x0.1 | 60.4k | [52.3k, 70.3k] |  |  | 83.6% |
| retail | L1 | cached x0.1 | 70.1k | [61.4k, 81.2k] | 9.7k | [3.0k, 16.3k] | 74.7% |
| retail | L2 | cached x0.1 | 71.2k | [62.0k, 82.4k] | 10.8k | [4.5k, 17.3k] | 74.1% |
| retail | L3 | cached x0.1 | 94.1k | [81.8k, 108.8k] | 33.7k | [26.0k, 42.3k] | 63.8% |
| retail | L4 | cached x0.1 | 96.6k | [84.1k, 111.3k] | 36.2k | [28.4k, 45.2k] | 64.0% |
