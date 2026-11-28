# Interim look, seeds 1 and 2 (frozen record)

This folder is the full verdict run on seeds 1 and 2 that PREREG amendment A4 lists as outcome
look 2 ("Outcome looks before this amendment"). It was generated on **2026-11-26 at 22:46 PST**
(2026-11-27 00:46 CST, hence the folder name), before A4 was written. It was committed on
2026-11-27 (fp4-35k.4) exactly as generated. Every file except this README is a byte-for-byte
copy of the original output. Do not regenerate or edit it: A4 cites it as it is.

| Path | What |
|---|---|
| `analysis-primary/` | `make analysis`, primary variant (A2 zero-call blocks excluded) |
| `analysis-keepA2/` | the A2 sensitivity (blocks kept), compared with the primary (`tables/T13_a2_sensitivity`) |

Inputs: `results/2026-11-25-core-qwen3.5-9b-seed1-dtai/eval/` and
`results/2026-11-25-core-qwen3.5-9b-seed2/eval/`, graded at 22:45 the same evening. Those CSVs
are byte-identical to the `eval/` CSVs now committed in the two seed folders.

## Which code commit produced it

The code commit was not recorded: `scope.json` had no git stamp then. The stamp was added
later by fp4-35k.4. The evidence points to commit **`0014cfe`** ("Analysis: A2 zero-call exclusion
(primary) + kept-blocks sensitivity …", committed 2026-11-26 22:13 PST):

- `0014cfe` is the last commit on any branch before 22:46. The next ones are from 23:38.
- A rebuild at `0014cfe` reproduces all 109 output files **byte-for-byte**, including the PDFs
  and PNGs (2026-11-27). The rebuild used the original eval CSVs and the commands below.
- `scope.json` gives the exclusions file's sha256 as `2f480858…`. That matches
  `analysis/study/exclusions.json` from `0014cfe` until `17913bd` (2026-11-27). The original
  `eval/exclusions.json` files give the same sha256.
- `scope.json` has no `secondary` key. Commit `8d353d4` (23:52) added that key.

Uncommitted edits on top of `0014cfe` cannot be ruled out. Any such edits left every output
file unchanged.

Commands, reconstructed (they reproduce the files at `0014cfe`):

```bash
SEEDS="results/2026-11-25-core-qwen3.5-9b-seed1-dtai results/2026-11-25-core-qwen3.5-9b-seed2"
make analysis RUN="$SEEDS" ANALYSIS_OUT=results/interim-2026-11-27-seeds12/analysis-primary
make analysis RUN="$SEEDS" KEEP_A2=1 ANALYSIS_OUT=results/interim-2026-11-27-seeds12/analysis-keepA2 \
    COMPARE_WITH=results/interim-2026-11-27-seeds12/analysis-primary
```

The final confirmatory analysis is separate. It runs at the A4 stop (2026-12-01 12:00 CST) and
goes in `results/final-<date>/` (see `results/README.md`).
