# FP4 paper sources

LaTeX sources for the FP4 paper, *What Does Compaction Cost a Customer-Service Agent? Skipped
Writes, Indistinguishable Policies, and No Token Savings*, in the course's ACL template (`acl.sty`,
`acl_natbib.bst`). The main text must fit in 8 pages, not counting references and appendices.

**Status: draft, final numbers.** All results are from the final confirmatory analysis (PREREG A4),
seeds 1–3, run 2026-11-28 (`results/final-2026-11-28/`). The seeds-1+2 interim look
(`results/interim-2026-11-27-seeds12/`) is reported beside it, as A4 Change 2 requires (verdict
table, last column; `numbers-interim.tex`).

## Build

```bash
cd paper/fp4
make            # latexmk -pdf main.tex -> main.pdf (pdflatex + bibtex)
make clean
```

Needs `pdflatex`, `bibtex` and `latexmk` (TinyTeX works). The preamble is the course template's
(`\usepackage{acl}` plus its packages); do not change its formatting to save space. Local
workarounds in the preamble, each commented: `microtype` loads only if installed (the template wants
it, minimal TinyTeX lacks it; with it the paper comes out slightly shorter, so measure page counts without it); `\DoNotLoadEpstopdf`
(TinyTeX lacks `grfext`); `hyperref` is loaded without `[hidelinks]` (it clashes with `acl.sty`);
`acl.sty` already sets `\bibliographystyle{acl_natbib}`. `main.pdf` and the LaTeX artefacts are
git-ignored.

## Files

| File | What |
|---|---|
| `main.tex` | The paper. Every result number is a macro; no number is typed by hand. Appendices: A verbatim hypotheses, B measurement and design details, C serving, D all contrasts, E additional results (Figures 3–8), F example trajectory (airline task 15; hand-typed counts from its trace files), G full limitations. |
| `acl.sty`, `acl_natbib.bst` | Unmodified copies of the course template's ACL style files. |
| `numbers.tex` | **Generated, do not edit.** Byte-identical copy of `results/final-2026-11-28/analysis-primary/numbers.tex` (primary, A2 applied, seeds 1–3, code `a91ca57`). |
| `numbers-keepA2.tex` | **Generated, do not edit.** Copy of `results/final-2026-11-28/analysis-keepA2/numbers.tex` (`make analysis ... KEEP_A2=1`); macros prefixed `KeepAtwo`, plus `\CompareAtwoVerdictsDiffer` / `\CompareAtwoVerdictChanges` from `COMPARE_WITH` (defined only by the variant run second). |
| `numbers-interim.tex` | **Generated, do not edit.** `results/interim-2026-11-27-seeds12/analysis-primary/numbers.tex` with every macro renamed `\Interim<Name>` (`make numbers`, `ANALYSIS_INTERIM`). That file predates most macros; it has the verdicts, contrasts and preconditions. |
| `numbers-cap88.tex` | **Hand-copied, not generated.** Amendment A5 (airline, step cap 88, seeds 4–6) values from `results/2026-12-04-airline-cap88-qwen3.5-9b/cap-compare/cap_compare.md`; macros prefixed `Cap`. The header gives the `analysis.study.cap_compare` command. |
| `references.bib` | Bibliography. Header says which entries come from FP2 and which were web-verified on 2026-11-27. |
| `figures/F8_*.pdf`, `F7_*.pdf`, `P2_*.pdf`–`P6_*.pdf` (no P1) | **Generated.** Copies of `make analysis` figures from `results/final-2026-11-28/analysis-primary/figures/` (F8 accuracy drop by domain, F7 tokens per success, P2 cost map, P3 loss by kept fraction, P4 failure mix, P5 hypothesis scorecard, P6 H2 crossover). |
| `figures/arch.html`, `arch.png` | Figure 1, edited from the FP2 figure `paper/fp2/figure/arch2.html` (removed, still in git history), with the simulator and agent boxes updated for D42/D53. PNG rendered with headless Chrome at 2800x950. |

## Refreshing numbers and figures after the final analysis

```bash
make analysis RUN="results/<seed1> results/<seed2> [results/<seed3>]" ANALYSIS_OUT=results/<merged>/analysis
make analysis RUN="..." KEEP_A2=1 ANALYSIS_OUT=results/<merged>/analysis-keepA2 COMPARE_WITH=results/<merged>/analysis
cd paper/fp4
make numbers ANALYSIS=../../results/<merged>/analysis ANALYSIS_KEEP=../../results/<merged>/analysis-keepA2
make
```

Done on 2026-11-28 for `results/final-2026-11-28/` (fp4-35k.1); every direction word was re-read
against the final numbers.

## What is open

- `\AnnotationKappa` prints n/a until human labels exist.
- Hand-typed counts (not in `numbers.tex`), each with the command that regenerates it in a comment
  beside it: the L4 tool-call-text counts (`analysis.checks.count_fold`), the accuracy-vs-reward
  agreement and the interim episode count, 3,198 (`analysis.checks.agreement`), the later-write
  count (`analysis.checks.later_writes`) and the decision-timing shares
  (`analysis.checks.decision_timing`). `analysis/checks/README.md` lists which sentence each backs.
  All reproduced from the committed seed folders on 2026-11-28 (fp4-35k.48).
- Verbatim-style formatting of p-values: macros such as `\ETwoP` can expand to `<0.001`, so the text
  writes `$p$:~\ETwoP` rather than `$p=\ETwoP$`.
