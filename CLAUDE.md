# CLAUDE.md

Notes for working in this repo.

## Running things

- Run Python with `uv run python` (scripts, one-liners, CLIs) so the pinned `.venv`
  is used and results stay reproducible. Equivalently, activate the venv and use
  `python` directly.
- Render notebooks with `uv run quarto render notebooks/<driver>.qmd`, or
  `uv run quarto render notebooks` for all of them.
- Manage dependencies with `uv add` / `uv sync` — never `pip` or bare `python3`.

## Layout

Each model is a `<driver>`. The repo follows these file patterns — any given one may
or may not exist for a particular driver:

- `<driver>.py` — core algorithm at the top level: a self-contained solver with a
  [jsonargparse](https://github.com/omni-us/jsonargparse) CLI. Shared helpers live in
  `utilities.py` and `growth_baseline.py`.
- `replication/<driver>.py` — ensemble driver that regenerates every result the paper
  needs into `.results/` (parquet dataframes + JSON). Run as a module:
  `uv run python -m replication.<driver>`.
- `replication/<driver>_figures.py` — builds the paper figures from `.results/`.
- `generate_all_results.sh` / `.ps1` — runs every driver (including the mv2020
  continuous deep-parameter robustness sweep), then every figure script, then
  `replication/collect_json.py` end to end (~10 min cold / ~7 min cache-warm on a
  fast desktop;
  `--float32` → `.results_float32/`). The collect step writes
  `.results/all_results.json` — the authoritative source for every number embedded in
  the paper: any number that appears in the paper must come from that file; add it to
  `collect_json.py` (selection and rounding happen there), never compute it downstream.
- `generate_extra_results.sh` — non-core experiments outside the paper/appendix: the
  `mv2020_rbc_discrete_tvc` variant (float64) and the benign-overparameterization
  sweep + table (float32; runs only when a JAX GPU backend is present, skipped
  otherwise).
- `notebooks/<driver>.qmd` — source for `notebooks/<driver>.ipynb`.
- `notebooks/<driver>_annotated.qmd` — self-contained, pedagogical version that inlines
  the model, hypothesis class, and optimizer next to the math.
- `notebooks/<driver>_deterministic.qmd` — companion notebook for the deterministic
  (perfect-foresight) baselines and their analytic checks.
- `notebooks/<driver>_minimal.py` — minimal, un-annotated Python version of the core
  solver (no engineering / CLI scaffolding).

The `<driver>` stem is identical across folders. The top-level [README](README.md)
lists the models; `generate_all_results.sh` is the source of truth for the
replication driver names.

## Notebooks

The `.qmd` files in `notebooks/` are the source of truth; the `.ipynb` and `.html`
are generated outputs.

- Re-render with `uv run quarto render notebooks` from the repo root — regenerates the
  `.ipynb` and `.html` (local) for every `.qmd`.
- All rendered `.ipynb` are committed next to their `.qmd` so they preview on GitHub;
  the `.html`, `*.quarto_ipynb` intermediates, and `*_files/` directories stay
  git-ignored.
