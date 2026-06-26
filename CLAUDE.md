# CLAUDE.md

Notes for working in this repo. Add project-specific guidance here.

## Notebooks

The `.qmd` files in `notebooks/` are the source of truth; the `.ipynb` and
`.html` are generated outputs.

- Re-render with `uv run quarto render notebooks` from the repo root — this
  regenerates the `.ipynb` and `.html` (local) for every `.qmd` in the project.
- All rendered `.ipynb` are committed next to their `.qmd` so they preview on
  GitHub (a few may be imperfect until finalized); the `.html`, `*.quarto_ipynb`
  intermediates, and `*_files/` directories stay git-ignored.
