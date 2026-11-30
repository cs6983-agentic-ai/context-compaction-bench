# Build the FP4 paper. Needs a TeX distribution with pdflatex, bibtex and latexmk.
# numbers.tex, numbers-keepA2.tex and figures/{F8,F7,P4}*.{pdf,png} are copies of `make analysis`
# outputs (see README.md). numbers-interim.tex is the seeds-1+2 interim look's numbers.tex (PREREG A4
# Change 2) with every macro renamed \Interim<Name>. Refresh them with:
#   make numbers ANALYSIS=<analysis out dir> ANALYSIS_KEEP=<keepA2 out dir> [ANALYSIS_INTERIM=<dir>]
ANALYSIS ?=
ANALYSIS_KEEP ?=
ANALYSIS_INTERIM ?= ../../results/interim-2026-11-27-seeds12/analysis-primary
FIGS := F8_accuracy_drop_by_domain F7_tokens_per_success P4_failure_mix

main.pdf: main.tex references.bib numbers.tex numbers-keepA2.tex numbers-interim.tex missing-macros.tex $(wildcard figures/*)
	latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex

numbers:
	@test -n "$(ANALYSIS)" || { echo "usage: make numbers ANALYSIS=<dir> [ANALYSIS_KEEP=<dir>]" >&2; exit 2; }
	cp $(ANALYSIS)/numbers.tex numbers.tex
	$(if $(ANALYSIS_KEEP),cp $(ANALYSIS_KEEP)/numbers.tex numbers-keepA2.tex)
	sed 's/^\\newcommand{\\/\\newcommand{\\Interim/' $(ANALYSIS_INTERIM)/numbers.tex > numbers-interim.tex
	for f in $(FIGS); do cp $(ANALYSIS)/figures/$$f.pdf $(ANALYSIS)/figures/$$f.png figures/; done

# List the placeholder macros of missing-macros.tex and whether numbers.tex now defines them.
todo:
	@python3 todo.py

clean:
	latexmk -C main.tex

.PHONY: numbers todo clean
