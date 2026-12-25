# IEEE manuscript

`ImageTrace_paper.pdf` is the built paper. It uses the official IEEEtran class
with the layout that the course guidelines require: letter paper, one column,
double spacing, 1-inch margins, 12-point text and 10-point captions, tables and
references. A comment at the top of `main.tex` explains how to switch back to
the usual two-column conference layout.

The source starts at `main.tex`, which includes the files in `sections/` and the
charts in `figures/`. To build it locally with TeX Live or MiKTeX, run this from
the `paper/` folder:

```shell
latexmk -pdf main.tex
```

To use Overleaf, upload `main.tex`, `sections/` and `figures/`, select `main.tex`
as the main document and compile with pdfLaTeX.

The numerical results come from `results/metrics/`. Rebuild the charts from those
files with `python experiments/make_paper_figures.py`, run from the repository root.
