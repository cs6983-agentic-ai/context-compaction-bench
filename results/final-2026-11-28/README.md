# Final confirmatory analysis, seeds 1–3 (PREREG A4)

This folder is the final confirmatory analysis that PREREG amendment A4 (Change 1) requires. A4
says it runs at 2026-12-01 12:00 CST or as soon as seed 3 is complete, whichever comes first.
Seed 3 (DeltaAI job 3684152) completed on 2026-11-28 at 16:50 CST with 1,677 of 1,677 episodes,
so the analysis ran on **2026-11-28**. The user approved the run that day, before any seed-3
outcome was computed (A4, last line). Seed 3 is complete as `stats.complete_seeds` defines it,
so it enters the primary analysis: `scope.json` lists `seeds_used` [1, 2, 3], and
`seeds_excluded_incomplete` is empty.

Every file except this README is the output exactly as generated. Do not regenerate or edit it.

| Path | What | Code commit (`scope.json` `git`) |
|---|---|---|
| `analysis-primary/` | `make analysis`, primary variant (A2 zero-call blocks excluded: 17 blocks, 221 episodes; 4,810 episodes analysed) | `a91ca57`, `dirty: false` |
| `analysis-keepA2/` | the A2 sensitivity (blocks kept; 5,031 episodes), compared with the primary (`tables/T13_a2_sensitivity`) | `8fdeced`, `dirty: false` |

`8fdeced` is `a91ca57` plus the committed `analysis-primary/` folder. No code or rule changed
between the two runs.

Inputs: the `eval/` folders of `results/2026-11-25-core-qwen3.5-9b-seed1-dtai`,
`results/2026-11-25-core-qwen3.5-9b-seed2` and `results/2026-11-26-core-qwen3.5-9b-seed3-dtai`.
The exclusions file is `analysis/study/exclusions.json` (sha256 `697abcf6…`), after `make a2` over
all three seeds. Bootstrap seed 20261207 with 2,000 replicates.

Commands:

```bash
SEEDS="results/2026-11-25-core-qwen3.5-9b-seed1-dtai results/2026-11-25-core-qwen3.5-9b-seed2 results/2026-11-26-core-qwen3.5-9b-seed3-dtai"
make analysis RUN="$SEEDS" ANALYSIS_OUT=results/final-2026-11-28/analysis-primary
make analysis RUN="$SEEDS" KEEP_A2=1 ANALYSIS_OUT=results/final-2026-11-28/analysis-keepA2 \
    COMPARE_WITH=results/final-2026-11-28/analysis-primary
```

The interim look on seeds 1 and 2 is in `results/interim-2026-11-27-seeds12/`. A4 (Change 2)
requires the paper to report it beside this result.
