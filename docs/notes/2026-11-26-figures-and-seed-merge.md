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
  bullets. The report says "interim" while a seed listed in `--planned-seeds` (default 1,2,3)
  is missing.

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

Each seed lands in its own results folder (seed 1: DeltaAI re-run, seed 2, later seed 3). Grade
each folder once, then analyse them together, primary and sensitivity:

```
make eval RUN=results/<seed1-run>        # likewise seed 2 and seed 3
make analysis RUN="results/<seed1-run> results/<seed2-run> results/<seed3-run>" \
     ANALYSIS_OUT=results/<merged>/analysis
make analysis RUN="..." ANALYSIS_OUT=results/<merged>/analysis-keepA2 KEEP_A2=1
```

(`python -m analysis.study --run A --run B --run C --out O [--keep-a2]`.)

- **Duplicates.** Episodes from all folders are concatenated. An episode id, or a
  (domain, task, seed, policy, r) cell, that appears twice is an error. This catches the 113
  A40 seed-1 episodes (D54) if they are passed next to the DeltaAI re-run.
- **Leaves.** `leaves.csv` is used only if every folder has one.
- **Gold-write exclusions.** Each folder's gold-write exclusion record must match the
  exclusions file.
- **Global task set (review B2).** The study manifest named in each folder's
  `runs/*/run.json` (or `--manifest`) gives the tasks every seed must cover, minus whole-task
  exclusions; the folders' manifests must agree. Without a manifest (test fixtures) the set is
  every task seen in any seed, and the output says so.
- **Whole seeds (amendment A2).** A seed enters the analysis only if it is complete as a
  whole: every manifest task, minus its excluded (task, seed) blocks (U14, A2), in every study
  condition. A partly run seed is dropped from everything and the output prints
  `seed N dropped as incomplete: ...`; `scope.json` lists the seeds used and dropped. Each
  contrast then uses the seeds in which its conditions are complete (U15).
- **Rule A2 (zero-call blocks).** `python -m analysis.study.first_turn --run ... --write`
  (`make a2 RUN="..."`) regenerates the A2 entries of the scanned seeds in
  `analysis/study/exclusions.json` (re-run it with the seed-3 folder when seed 3 is in).
  run_eval evaluates A2 blocks; the analysis drops them (primary) or keeps them (`--keep-a2`,
  sensitivity). The sensitivity output goes to its own folder (default `<run>/analysis-keepA2`),
  its `numbers.tex` macros are prefixed `KeepAtwo`, its figure notes and report say
  "Sensitivity: A2 blocks kept", and `scope.json` records the variant. One output folder holds
  one variant.

## Still open (not part of this change)

- GEE receives every row of the complete seeds (incomplete seeds are dropped first), not only
  each contrast's seeds (review m7).
- The PREREG §8 analyses (M3).
- Amendments B1, seed-3 rule, M1 and M2. These must now state that seed-2 outcomes were seen.
