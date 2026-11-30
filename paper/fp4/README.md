# FP4 paper sources

LaTeX sources for the FP4 paper, *What Does Compaction Cost a Customer-Service Agent? Skipped
Writes, Indistinguishable Policies, and No Token Savings* (two-column, article class, natbib).

**Status: draft, final numbers.** All results are from the final confirmatory analysis (PREREG A4),
seeds 1–3, run 2026-11-28 (`results/final-2026-11-28/`). The seeds-1+2 interim look
(`results/interim-2026-11-27-seeds12/`) is reported beside it, as A4 Change 2 requires (verdict
table, last column; `numbers-interim.tex`).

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
| `numbers.tex` | **Generated, do not edit.** Byte-identical copy of `results/final-2026-11-28/analysis-primary/numbers.tex` (primary, A2 applied, seeds 1–3, code `a91ca57`). |
| `numbers-keepA2.tex` | **Generated, do not edit.** Copy of `results/final-2026-11-28/analysis-keepA2/numbers.tex` (`make analysis ... KEEP_A2=1`); macros prefixed `KeepAtwo`, plus `\CompareAtwoVerdictsDiffer` / `\CompareAtwoVerdictChanges` from `COMPARE_WITH` (defined only by the variant run second). |
| `numbers-interim.tex` | **Generated, do not edit.** `results/interim-2026-11-27-seeds12/analysis-primary/numbers.tex` with every macro renamed `\Interim<Name>` (`make numbers`, `ANALYSIS_INTERIM`). That file predates most macros; it has the verdicts, contrasts and preconditions. |
| `missing-macros.tex` | Red placeholders (`\providecommand`) for numbers the paper needs that `numbers.tex` does not define yet. Each prints the interim value from the 2026-11-27 project review or the interim figure CSVs. As soon as `make analysis` emits a macro with the same name, the real value wins. The list feeds ticket fp4-35k.31. |
| `todo.py` | `make todo`: lists placeholders and whether `numbers.tex` defines them now. |
| `references.bib` | Bibliography. Header says which entries come from FP2 and which were web-verified on 2026-11-27. |
| `figures/F8_*`, `F7_*`, `P4_*` | **Generated.** Copies of `make analysis` figures (F8 accuracy drop by domain, F7 tokens per success, P4 failure mix). |
| `figures/arch.html`, `arch.png` | Figure 1, edited from the FP2 figure `paper/fp2/figure/arch2.html` (removed, still in git history), with the simulator and agent boxes updated for D42/D53. PNG rendered with headless Chrome at 2800x950. |

## Refreshing numbers and figures after the final analysis

```bash
make analysis RUN="results/<seed1> results/<seed2> [results/<seed3>]" ANALYSIS_OUT=results/<merged>/analysis
make analysis RUN="..." KEEP_A2=1 ANALYSIS_OUT=results/<merged>/analysis-keepA2 COMPARE_WITH=results/<merged>/analysis
cd paper/fp4
make numbers ANALYSIS=../../results/<merged>/analysis ANALYSIS_KEEP=../../results/<merged>/analysis-keepA2
make && make todo
```

Done on 2026-11-28 for `results/final-2026-11-28/` (fp4-35k.1); every direction word was re-read
against the final numbers.

## What is open

- Placeholders (`make todo`): only `\AnnotationKappa` (prints n/a until human labels exist).
- Hand-typed counts (not in `numbers.tex`), each with the command that regenerates it in a comment
  beside it: the L4 tool-call-text counts (`analysis.checks.count_fold`), the accuracy-vs-reward
  agreement and the interim episode count, 3,198 (`analysis.checks.agreement`), the later-write
  count (`analysis.checks.later_writes`) and the decision-timing shares
  (`analysis.checks.decision_timing`). `analysis/checks/README.md` lists which sentence each backs.
  All reproduced from the committed seed folders on 2026-11-28 (fp4-35k.48).
- `\TODO{...}` passages: author contributions and the authors' part of the AI-use statement.
- Verbatim-style formatting of p-values: macros such as `\ETwoP` can expand to `<0.001`, so the text
  writes `$p$:~\ETwoP` rather than `$p=\ETwoP$`.
