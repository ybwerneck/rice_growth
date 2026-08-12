# In-house paper build.
# Auto-detects the main .tex; override with: make MAIN=yourfile.tex
MAIN ?= $(shell grep -lE '\\documentclass' *.tex 2>/dev/null | head -1)
BASE := $(basename $(MAIN))

.PHONY: pdf clean
pdf:
	./build.sh $(MAIN)

clean:
	rm -f *.aux *.log *.out *.toc *.bbl *.blg *.fls *.fdb_latexmk *.synctex.gz
