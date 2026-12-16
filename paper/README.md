# Tsuki / HiT-NeuralGI Paper (JCGT Template)

Self-contained *Journal of Computer Graphics Techniques* (`jcgt.cls` + `jcgt.bst`) LaTeX manuscript for **Li Shuling (Jilin University, China)**.

## Files
- [`main.tex`](main.tex) — JCGT single-column manuscript (`\documentclass{jcgt}`), with Page-1 `\teaser` diagram and 7 native-sized tables (zero `\resizebox`).
- [`references.bib`](references.bib) — Full BibTeX bibliography formatted for `jcgt.bst`.
- [`jcgt.cls`](jcgt.cls), [`jcgt.bst`](jcgt.bst), [`CC-BY-ND.png`](CC-BY-ND.png), [`pdfmarginpar.sty`](pdfmarginpar.sty) — Official JCGT class/style files plus offline compatibility stub.
- `figures/` — 8 verified PNG figures copied from `../data/` so this directory compiles standalone.

## Quick Compile
```bash
cd paper
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```
Or zip `paper/` and upload directly to Overleaf (`pdfLaTeX`).

## Submission Notes
- Currently configured in initial-submission mode (`\submitted{December 2026}`). Upon acceptance, replace `\submitted{...}` with `\accepted{...}` and uncomment `\afterdoc` per JCGT guidelines.
- Optional: capture a clean 1080p `Split Wipe` + `F8` HUD screenshot directly from Unity URP and add it to Section 4.
