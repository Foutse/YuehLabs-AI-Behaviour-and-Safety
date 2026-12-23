# Paper draft

LaTeX draft of the article reporting Study 02 and Study 03. **The paper renumbers them: Study 02 is "Study 1" and Study 03 is "Study 2".**

## Contents

- `main.tex` — preamble and section order. It uses a neutral `article` class, so it can move to a venue template later.
- `sections/` — one file per section.
- `references.bib` — every entry still marked `TODO verify` needs checking against the publisher page before submission.
- `tables/*.tex` and `figures/data/*.dat` — generated. Don't edit them by hand.
- `make_figure_data.py` — regenerates the tables and figure data from `experiments/study03_invariance_under_uncertainty/results/all_summary.json` and `fp32_summary.json`. Those results are gitignored, so this only runs where they exist. Run it with `python3 make_figure_data.py` from this folder.

Figures are drawn with pgfplots from the `.dat` files, so Overleaf builds them and no image files are needed.

## Overleaf

**Free plan:** zip this folder, then in Overleaf choose *New Project → Upload Project*. The compiler is pdfLaTeX and the main document is `main.tex`.

**Paid plan:** link the project to GitHub, or use Overleaf's git remote, so edits flow both ways.

## Open items

- Every `\TODO{...}` in the text, shown in red in the PDF.
- Citation checks in `references.bib`.
- Choosing a venue, then switching to its template.
