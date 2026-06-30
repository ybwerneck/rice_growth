#!/usr/bin/env bash
# Build the paper PDF in-house.
#
# Usage:
#   ./build.sh            # auto-detect the main .tex (the one with \documentclass)
#   ./build.sh main.tex   # build a specific file
#
# Uses latexmk if available, otherwise runs pdflatex (+ bibtex) the needed
# number of times to resolve refs/citations.
set -euo pipefail
cd "$(dirname "$0")"

MAIN="${1:-}"
if [ -z "$MAIN" ]; then
  MAIN="$(grep -lE '\\documentclass' ./*.tex 2>/dev/null | head -1 || true)"
fi
if [ -z "$MAIN" ] || [ ! -f "$MAIN" ]; then
  echo "No main .tex (with \\documentclass) found here."
  echo "Drop the paper source here, then re-run ./build.sh"
  exit 1
fi

BASE="${MAIN%.tex}"
echo "Building $MAIN ..."

if command -v latexmk >/dev/null 2>&1; then
  latexmk -pdf -interaction=nonstopmode -halt-on-error "$MAIN"
else
  pdflatex -interaction=nonstopmode -halt-on-error "$MAIN"
  # biblatex/biber (this paper) vs classic bibtex, auto-detected
  if [ -f "$BASE.bcf" ] && command -v biber >/dev/null 2>&1; then
    biber "$BASE" || true
  elif command -v bibtex >/dev/null 2>&1 && grep -q '\\citation' "$BASE.aux" 2>/dev/null; then
    bibtex "$BASE" || true
  fi
  pdflatex -interaction=nonstopmode -halt-on-error "$MAIN"
  pdflatex -interaction=nonstopmode -halt-on-error "$MAIN"
fi

echo "Done -> $BASE.pdf"
