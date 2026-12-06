#!/bin/sh
# Build docs/telepath.pdf from docs/telepath.md (the only source of the text).
# Needs pandoc and a TeX Live with xelatex.
cd "$(dirname "$0")"
python3 make_bibliography.py
pandoc telepath.md -o telepath.pdf \
  --shift-heading-level-by=-1 --lua-filter=pdf_filter.lua --number-sections \
  --pdf-engine=xelatex \
  -M date="System: 2019 to 2021. Write-up: December 2026." \
  -V documentclass=article -V fontsize=10pt -V geometry:margin=1in \
  -V mainfont="TeX Gyre Termes" -V monofont="DejaVu Sans Mono" -V monofontoptions="Scale=0.82" \
  -V colorlinks=true -V linkcolor=blue -V urlcolor=blue \
  -V header-includes='\usepackage{microtype}\usepackage{xurl}\setlength{\parskip}{3pt}'
