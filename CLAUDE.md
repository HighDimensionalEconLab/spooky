# CLAUDE.md

Notes for working in this repo. Add project-specific guidance here.

## Notebooks

The `.qmd` files in `notebooks/` are the source of truth; the `.ipynb` and
`.html` are generated outputs.

- Re-render with `uv run quarto render notebooks` from the repo root — this
  regenerates the `.ipynb` and `.html` (local) for every `.qmd` in the project.
- The four sequential notebooks
  (`asset_pricing_sequential[_annotated]`, `growth_sequential[_annotated]`) keep
  their rendered `.ipynb` committed next to the `.qmd`; all other generated
  `.ipynb`/`.html` are git-ignored.
