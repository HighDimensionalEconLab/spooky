# Notebooks

Notebooks are generated from Quarto `.qmd` source, which creates `.ipynb` on demand.

A quarto installation is not required to use the notebooks, just edit and author them.

## Regenerating Jupyter Notebooks

From the root of this repository run,

```bash
uv run quarto render notebooks
```

Or a single notebook:

```bash
uv run quarto render notebooks/asset_pricing_sequential.qmd
```

`uv run` prepends `.venv/bin` to `PATH`, so the system `quarto` discovers the
venv's `python3` kernel and executes against the pinned scientific stack. Each
render writes a gitignored `.ipynb` next to its `.qmd`; with `execute: cache:
true` the solve runs only once and is reused on re-render.
