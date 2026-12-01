# Team plan for FP4, FP5 and FP7 (proposal, 2026-11-27)

A proposal for the team to agree on (Discord, or the Wednesday meeting). Nothing here is
decided until the four of us say yes. Ticket: fp4-35k.16.

**Why now.** The paper and repo are due 2026-12-07 (FP4). In FP5 each of us presents a part.
In FP7 the course staff ask each of us about the project structure and "the scripts you've
written", and the grade is weighted by how that goes. The git history so far is almost all one
person. Each of us should own one paper section and one code area, and be able to explain that
code without help.

## Who owns what

| Member | Paper section (FP4) | Code area to own and explain (FP7) | FP5 part |
|---|---|---|---|
| Subhiksha Muthukrishnan | Introduction and Related work (start from FP2's related work, `paper/fp2/related_work.md`) | The five context policies: `harness/context_manager.py`, `harness/summarizer.py`, `harness/prompts/`, `harness/agent.py` | The problem and what L0–L4 do |
| Sai Karthikeyan Sura | Method: setup (tasks, budgets, conditions, seeds, compute) | Running the study: `harness/sweep.py`, `harness/episode.py`, `harness/tau2_adapter.py`, `harness/budgets.py`, `harness/preflight.py`, `slurm/` | How the experiment ran (Delta/DeltaAI, 129 tasks × 13 conditions × seeds) |
| Sidhartha Yadav Vadlakonda | Method: measures; Discussion and limitations (incl. the deviations and the annotation result) | Scoring: `harness/evaluation/` (`matching.py`, `provenance.py`, `measures.py`, `run_eval.py`) and `analysis/annotate/` | How an episode is scored, and the label check (κ) |
| Kushal Krishnappa | Results, abstract, final edit | Analysis: `analysis/study/` (`stats.py`, `hypotheses.py`, `secondary.py`, `figures.py`, `PREREG.md`), `Makefile`, `harness/reproduce.py` | Results and what they mean |

Swap rows freely, as long as each of us keeps one section and one area and nothing is left uncovered.

**How to get ready for FP7 in your area (about 3–4 hours).**
1. Read your files' part of `docs/ARCHITECTURE.md` (it is written as the walkthrough map) and
   its section 7, "The life of one episode".
2. Run your area's tests (`make setup` once, then `uv run pytest -q tests/test_<file>*.py`) and
   read one test per file to see what the code promises.
3. Follow one real episode through your code with the trace viewer (`harness/viewer.py`).
4. Make at least one real change in your area through a PR: a test, a docstring, a fix from
   `bd ready`. Small is fine. At the walkthrough, be honest about who wrote what.

**Annotation first.** Subhiksha and Sidhartha label the 150 leaves before reading
`harness/evaluation/provenance.py`, so their labels stay independent of the labeler's code.

## Annotation (the 150 gold values)

- **Package:** `analysis/annotate/packages/leaves-2026-11-27/` (start with its `README.md`).
  Blind sheets for Subhiksha (`leaves_sm.csv`) and Sidhartha (`leaves_syv.csv`), a spare for
  Sai (`leaves_sks.csv`, only if a third annotator is needed), `GUIDELINES.md` and 150 HTML
  packets. About 6 hours each.
- **Deadline: Sunday 2026-11-30, 23:59.** Work alone; don't compare answers before both sheets
  are in.
- **Not in this round:** the 40-failure error taxonomy (its codes F01–F11 are still a proposal)
  and the 20-episode simulator spot-check.
- **If κ comes out below 0.8** for a category, we do not hand-label the whole category. We report
  κ with its CI, put a caveat on the results that use the category (mainly H2), and add a
  sensitivity using your labels (DEVIATIONS D59, fixed before anyone labelled).

## Running κ when the sheets come back (Kushal)

1. Put the sheets in `analysis/annotate/labels/leaves/` as `leaves_sm.csv` and `leaves_syv.csv`
   and commit them as received (never edit them afterwards).
2. Check the withheld key is the one fixed on 2026-11-27. It is outside the repo at
   `~/ccb-annotation-key/leaves-2026-11-27/key.csv`:

   ```bash
   cd ~/ccb-annotation-key/leaves-2026-11-27 && \
     shasum -a 256 -c <repo>/analysis/annotate/labels/leaves/SHA256SUMS
   ```

   Every line must say OK. If the folder is lost, regenerate it (the command is
   deterministic) with `uv run python -m analysis.annotate leaves --out
   ~/ccb-annotation-key/leaves-2026-11-27` and run the check again (only `GUIDELINES.md` may
   differ, and only if it was edited after 2026-11-27).
3. Run κ:

   ```bash
   uv run python -m analysis.annotate kappa \
       --labels analysis/annotate/labels/leaves/leaves_sm.csv analysis/annotate/labels/leaves/leaves_syv.csv \
       --key ~/ccb-annotation-key/leaves-2026-11-27/key.csv --out analysis/annotate/labels/leaves
   ```

   It refuses a sheet with blanks or unknown values and names the rows; send those back.
   It writes `kappa.csv` (every κ with its 95% percentile bootstrap CI: 2,000 replicates of the
   150 items, seed 20261207; `n_boot_undefined` counts replicates where κ is undefined),
   `summary.json` and `adjudication.csv`. A flagged category (κ < 0.8 or undefined against the
   labeler) gets D59's caveat and sensitivity, not full hand-labelling; the command says so.
4. Commit `key.csv` (copied from `~/ccb-annotation-key/`), `kappa.csv`, `summary.json` and
   `adjudication.csv` to `analysis/annotate/labels/leaves/`.
5. Subhiksha and Sidhartha fill `adjudicated_*`, `adjudicator` and `rationale` in
   `adjudication.csv` together (about an hour); commit it. Rows where they agreed with each other
   but not with the labeler may keep `adjudicated_*` empty (their common label is used); rows
   where they disagree may not. Any `gold_defect` flag goes to the PREREG §11 rule 3 task-packet
   review.
6. Human labels and the labeler's error rates (re-weighted to the 1,058 high-information leaves by
   the sampling fractions in `manifest.json`):

   ```bash
   uv run python -m analysis.annotate kappa \
       --labels analysis/annotate/labels/leaves/leaves_sm.csv analysis/annotate/labels/leaves/leaves_syv.csv \
       --key analysis/annotate/labels/leaves/key.csv --out analysis/annotate/labels/leaves \
       --adjudicated analysis/annotate/labels/leaves/adjudication.csv
   ```

   It reads `adjudication.csv` (never rewrites it), refuses a disagreement left open, and writes
   `human_labels.csv` and `error_rates.csv` (and adds the rates to `summary.json`). Commit them.
7. The D59 sensitivity and the κ macros: add `HUMAN_LABELS=analysis/annotate/labels/leaves/human_labels.csv`
   to both `make analysis` runs (primary and keepA2). That writes `tables/T28_annotation_sensitivity`
   (H2 e_rec, e_dia, I/A9; §8 items 1, 2 and 4; the F3 stratum error rates, with the disagreeing
   sampled leaves dropped; no verdict) and fills the `\AnnotationKappa…`, `\AnnotationErrorRate…`
   and `\AnnotationSens…` macros of `numbers.tex` (all `\NA` without it).

## Dates

| Date | What |
|---|---|
| Thu 11-27 | Package sent; owners agreed |
| Sun 11-30 23:59 | Leaf sheets due |
| Mon 12-01 | κ run (the final confirmatory analysis also runs at 12:00 CST, PREREG A4) |
| Tue 12-02 | Adjudication done |
| Wed 12-03 | First draft of every section |
| Fri 12-05 | Full paper draft; everyone reads all of it |
| Sun 12-07 | FP4 submitted (repo + paper) |
| Before FP5 | One full presentation rehearsal, each person on their part |
