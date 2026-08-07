# Notebooks

The `.qmd` files are the source; the `.ipynb` next to them are generated and committed
so they preview on GitHub. Quarto is only needed to regenerate them, not to run them.

## Regenerating

From the root of this repository:

```bash
uv run quarto render notebooks                               # all
uv run quarto render notebooks/asset_pricing_sequential.qmd  # one
```

`uv run` prepends `.venv/bin` to `PATH`, so quarto discovers the venv's `python3` kernel.
Execution is cached (`execute: cache: true` in `_quarto.yml`), so each solve runs once and
is reused on re-render: a cold render takes **~5 minutes**, a warm one **~20 seconds**.
The cache keys on notebook code, so delete `notebooks/.jupyter_cache/` to force
re-execution after changing data the notebooks read.

## ffmpeg

The notebook training videos use ffmpeg, bundled via the `imageio-ffmpeg` dependency, so
no separate install is needed. If you hit problems, use a system build instead:
`brew install ffmpeg`, `apt install ffmpeg`, or [ffmpeg.org/download](https://ffmpeg.org/download.html).
