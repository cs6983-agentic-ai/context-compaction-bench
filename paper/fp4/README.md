# FP4 paper sources

LaTeX sources for the FP4 paper, *What Does Compaction Cost a Customer-Service Agent? Skipped
Writes, Indistinguishable Policies, and No Token Savings* (two-column, article class, natbib).

**Status: draft, interim.** All results are from seeds 1 and 2
(`results/interim-2026-11-27-seeds12/`, a look PREREG A4 discloses). The final confirmatory
analysis runs per PREREG A4 (2026-12-01 12:00 CST, or when seed 3 completes, whichever is first);
A4 requires the seeds-1+2 verdicts to be reported beside the final result.

## Build

```bash
cd paper/fp4
make            # latexmk -pdf main.tex -> main.pdf (pdflatex + bibtex)
make todo       # which placeholder macros numbers.tex still lacks
make clean
```

Needs `pdflatex`, `bibtex` and `latexmk` (TinyTeX works). The preamble uses only packages present
in a minimal TinyTeX (`times`, `natbib`, `booktabs`, `tabularx`, `xcolor`, `hyperref`, `geometry`);
newtx, microtype, titlesec and enumitem are avoided on purpose. `main.pdf` and the LaTeX
artefacts are git-ignored.

## Files

| File | What |
|---|---|
| `main.tex` | The paper. Every result number is a macro; no number is typed by hand. |
| `numbers.tex` | **Generated, do not edit.** Byte-identical copy of `<analysis out>/numbers.tex` from `make analysis` (primary, A2 applied). Current copy: `make analysis` on the seed-1 and seed-2 folders at commit 65c75b1 (clean; fp4-35k.31, 2026-11-28), whose `hypotheses.json` is byte-identical to `results/interim-2026-11-27-seeds12/analysis-primary/`; the interim folder's own `numbers.tex` predates most macros. |
| `numbers-keepA2.tex` | **Generated, do not edit.** Copy of the A2-kept sensitivity run (`make analysis ... KEEP_A2=1`); macros prefixed `KeepAtwo`, plus `\CompareAtwoVerdictsDiffer` / `\CompareAtwoVerdictChanges` from `COMPARE_WITH` (defined only by the variant run second). |
| `missing-macros.tex` | Red placeholders (`\providecommand`) for numbers the paper needs that `numbers.tex` does not define yet. Each prints the interim value from the 2026-11-27 project review or the interim figure CSVs. As soon as `make analysis` emits a macro with the same name, the real value wins. The list feeds ticket fp4-35k.31. |
| `todo.py` | `make todo`: lists placeholders and whether `numbers.tex` defines them now. |
| `references.bib` | Bibliography. Header says which entries come from FP2 and which were web-verified on 2026-11-27. |
| `figures/F8_*`, `F7_*`, `P4_*` | **Generated.** Copies of `make analysis` figures (F8 accuracy drop by domain, F7 tokens per success, P4 failure mix). |
| `figures/arch.html`, `arch.png` | Figure 1, edited from `paper/fp2/figure/arch2.html` (simulator and agent boxes updated for D42/D53). PNG rendered with headless Chrome at 2800x950. |

## Refreshing numbers and figures after the final analysis

```bash
make analysis RUN="results/<seed1> results/<seed2> [results/<seed3>]" ANALYSIS_OUT=results/<merged>/analysis
make analysis RUN="..." KEEP_A2=1 ANALYSIS_OUT=results/<merged>/analysis-keepA2 COMPARE_WITH=results/<merged>/analysis
cd paper/fp4
make numbers ANALYSIS=../../results/<merged>/analysis ANALYSIS_KEEP=../../results/<merged>/analysis-keepA2
make && make todo
```

Then read every sentence that interprets a number (direction words such as "fewer", "lowest",
"within", "borderline"): the prose was written against the interim values.

## What is interim or open

- Results section (`% interim: seeds 1–2; final analysis per PREREG A4`): every number.
- Placeholders in red (`make todo`): 14 after fp4-35k.31 (was 72): the compaction-regime numbers
  from the traces (`\FirstFireCall`, `\AirlineMask*`, `\*Overshoot*`,
  `\LZeroMedianTokensSinceVisible`; fp4-35k.7), the first-user-message differences
  (`\FirstUserMsgDiffers*`, need the sim files; fp4-35k.33) and `\AnnotationKappa` (not started).
  The L4 tool-call-text share (87%) is typed by hand with its source in a comment, like the D20
  counts beside it.
- `\TODO{...}` passages: final-vs-interim verdict sentence, annotation κ, author contributions, and
  the authors' part of the AI-use statement.
- Verbatim-style formatting of p-values: macros such as `\ETwoP` can expand to `<0.001`, so the text
  writes `$p$:~\ETwoP` rather than `$p=\ETwoP$`.
