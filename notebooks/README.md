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
render writes a committed `.ipynb` next to its `.qmd` (so it previews on
GitHub, while the `.html` and render intermediates stay gitignored); with
`execute: cache: true` the solve runs only once and is reused on re-render. A
cold render (empty `notebooks/.jupyter_cache/`) re-executes every notebook and
takes **~5 minutes**; with the cache warm, re-rendering all notebooks takes
**~20 seconds**.

## Optional Dependencies

**ffmpeg** (notebook training videos) should be bundled via the `imageio-ffmpeg` dependency, so no
separate install is needed.

If you have issues, you can use a system build instead: `brew install ffmpeg`,
`apt install ffmpeg`, or [ffmpeg.org/download](https://ffmpeg.org/download.html).
