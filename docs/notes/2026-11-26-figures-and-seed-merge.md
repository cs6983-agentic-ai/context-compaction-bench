# Presentation figures, report and seed merge (2026-11-26)

## What `make analysis` now produces

Besides the required F1, F3, F5 and F7 figures and the tables, the analysis writes:

- **Figures P1–P6** (`analysis/study/present.py`). These follow the design chosen for the
  2026-11-25 interim report:
  - P1: change in accuracy vs full history
  - P2: cost map
  - P3: P1 at each r
  - P4: failure mix by domain
  - P5: hypothesis scorecard
  - P6: H2 detail
- **`presentation.json`**: the numbers behind P1–P6.
- **`report.pdf`** (`analysis/study/report.py`): a cover page plus one page per figure, with
  bullets. The report says "interim" while a seed listed in `--planned-seeds` (default 1,2) is
  missing.

## Style

All figures share one style:

- **Colours and markers.** Okabe-Ito colours plus one marker per policy (`figures.COLORS`,
  `MARKERS`). The palette passed the colourblind validator. Its closest pair is hybrid vs
  summarization for red-green colourblind readers (ΔE 7.6). That is allowed because every
  policy also has its own marker and a direct label.
- **Intervals.** Dot = estimate, thick bar = middle 50%, thin line = 95% range.
- **Restyle.** F1, F3, F5 and F7 were restyled to the same colours and markers.

## Titles and claims come from rules

A title or bullet states a finding only when a fixed rule finds the data support it. Otherwise
it falls back to a neutral description. The rules live in `present.title_*` and
`report.key_findings` / `page_bullets`, and each is tested both ways.

A 95% range "reaches zero" unless its bound is strictly beyond zero. This is the same
convention as `hypotheses.py`.

On seed 2, summarization at r = 0.5 has an upper bound of exactly 0.0, so P3 names it as close
to full history alongside hybrid at 0.7. The emailed interim PDF said "only hybrid at 70%". That
PDF came from a prototype bootstrap with a different random draw. The pipeline's pre-registered
bootstrap (seed 20261207) is the one that counts.

## Merging seeds

Seed 1 will land in its own results folder. Rebuild with:

```
make analysis RUN="results/<seed2-run> results/<seed1-run>" ANALYSIS_OUT=results/<merged>/analysis
```

- **Duplicates.** Episodes from all folders are concatenated. An episode id, or a
  (domain, task, seed, policy, r) cell, that appears twice is an error. This catches the 113
  A40 seed-1 episodes (D54) if they are passed next to the DeltaAI re-run.
- **Leaves.** `leaves.csv` is used only if every folder has one.
- **Gold-write exclusions.** Each folder's gold-write exclusion record must match the
  exclusions file.
- **Seed completeness (review B2).** A seed counts as complete only when it has every task of
  the global task set. The global set is every (domain, task) seen in any seed, minus (task,
  seed) blocks excluded by rule U14, which reach `stats` through `W.excluded`. A partial seed 1
  is therefore left out of figures, T1 and verdicts until it is complete. Rehearsed with a fake
  seed 1 on 2026-11-26: partial → "Seed 2 only; seed 1 pending"; complete → "Seeds 1 and 2".

On seed 2 alone, `hypotheses.json`, T1, T9, `numbers.tex` and the F-figure CSVs are
byte-identical before and after these changes.

## Still open (not part of this change)

- GEE still receives every row rather than complete seeds only (review m7).
- The PREREG §8 analyses (M3).
- Amendments B1, seed-3 rule, M1 and M2. These must now state that seed-2 outcomes were seen.
