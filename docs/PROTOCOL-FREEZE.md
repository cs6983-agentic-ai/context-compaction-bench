# Protocol freeze (from 2026-11-28)

*Group 3, CS 6983. Written 2026-11-28 (ticket fp4-35k.17). Applies until the FP4 submission (2026-12-07).*

## What is frozen

From 2026-11-28 the study protocol is frozen. `analysis/study/PREREG.md` ends at amendment A4,
and A4's stop decides when the final analysis runs: 2026-12-01 12:00 CST, or when seed 3 is
complete, whichever comes first. It ran on 2026-11-28, when seed 3 completed (DeltaAI job
3684152, 1,677 of 1,677 episodes): [`results/final-2026-11-28/`](../results/final-2026-11-28/).
One later amendment, A5 (airline at step cap 88, seeds 4–6), was registered on 2026-12-02 before
any seed 4–6 run, under the rules below; it leaves seeds 1–3 and their analysis unchanged
(`analysis/study/PREREG-A5-DRAFT.md`, deviation D69).
From now on there are:

- no new PREREG amendments;
- no new hypotheses, metrics, decision rules or verdict rules;
- no new review rounds of the protocol or the pipeline.

Two kinds of change are still allowed:

1. **Bug fixes that cannot change `hypotheses.json`.** Show it in the commit or DEVIATIONS
   entry: rerun `make analysis` on the seed-1 and seed-2 folders and check that `hypotheses.json`
   is byte-identical (`cmp`) to `results/interim-2026-11-27-seeds12/analysis-primary/hypotheses.json`.
   The added descriptive and sensitivity reports so far (D60–D64, T17–T26) all meet this rule.
2. **Write-up work:** the paper (`paper/fp4/`), the FP5 presentation, the FP7 walkthrough, and the
   two human annotation tasks (`analysis/annotate/packages/leaves-2026-11-27` and
   `mechanism-2026-11-28`).

If someone finds a real defect that would change a verdict, it goes into the paper's limitations
with its likely effect. It is not fixed by an amendment, unless the authors decide otherwise in
writing: a dated entry in `docs/DEVIATIONS.md` that says what changes and why.

## Why

Reviews R7-1 and R7-9 (2026-11-27): many review rounds and three amendments in three days. On
11-27 a second Claude session merged branches into `fp4` while a review was reading the
pre-merge tree. All sessions share one usage quota, and work stalled on it on 11-27 and 11-28. The
pipeline already reproduces end to end; the remaining risk is the paper, not the protocol.

## Working rules

- **One writer per branch.** The writer of `fp4` is the orchestrating session until the final PR.
  No other session merges into `fp4`.
- Reviewers and agents work on their own branch (or worktree) and name the commit SHA they read.
- **At most 3 parallel agents** during the write-up, because of the shared quota.
- The final analysis follows `results/README.md`, section "How to produce and commit the final
  analysis".

## Checklist for the A4 stop (done 2026-11-28)

1. Commit every seed folder that enters the analysis (seed 3 too, complete or not), in a clean checkout.
2. `make a2 RUN="$SEEDS"` with every committed seed folder (the analysis refuses any seed rule A2 has not
   scanned; A4 then decides whether seed 3 counts); commit `analysis/study/exclusions.json`.
3. `make eval RUN=<folder>` for each folder; commit each `eval/`.
4. `make analysis` primary, then again with `KEEP_A2=1` and `COMPARE_WITH=` the primary output
   (paths in `results/README.md`).
5. Commit `results/final-<date>/` as generated; check each stamped `scope.json` has `git.dirty: false`.
6. In `paper/fp4/`: `make numbers ANALYSIS=... ANALYSIS_KEEP=...`, then `make`.
7. Re-read every direction word in the paper ("fewer", "lowest", "within", "borderline", ...)
   against the final numbers, and the caveats listed in the notes of `bd show fp4-35k.1`. Report the
   seeds-1+2 interim look beside the final result (A4).
