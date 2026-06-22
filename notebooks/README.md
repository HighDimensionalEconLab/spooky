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


## Explore interactively

You can use the builtin VS Code Jupyter support, or run a JupyterLab server in the venv:

```bash
uv run jupyter lab
```

Open the built `.ipynb` and "Run All". The `sys.path` bootstrap at the top of
each notebook puts the repo root on `sys.path`, so `import
asset_pricing_sequential` resolves even though the execution cwd is
`notebooks/`.

## Notebook flavors

- **Driver / front-end** (`asset_pricing_sequential.qmd`,
  `growth_sequential.qmd`, `growth_recursive.qmd`, `mv_2020_discrete.qmd`,
  `mv_2020_continuous.qmd`): thin notebooks that import and call the top-level
  solver modules. `mv_2020_discrete.qmd` also covers the deterministic
  perfect-foresight baselines.
- **Annotated** (`asset_pricing_sequential_annotated.qmd`,
  `growth_sequential_annotated.qmd`, `growth_recursive_annotated.qmd`,
  `mv_2020_continuous_annotated.qmd`): self-contained, inlined versions exposition
  on the algorithm steps (placeholder skeletons for now).
