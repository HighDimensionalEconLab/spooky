# spooky

**Spooky Boundaries at a Distance: Inductive Bias and Dynamic Macroeconomic Models**

Machine-learning solvers for forward-looking economic models with inductive-bias /
transversality constraints, trained with the gram-form Levenberg–Marquardt optimizer from
[`nlls-gram`](https://pypi.org/project/nlls-gram/).

## Setup

1. **Install [uv](https://docs.astral.sh/uv/)** (manages Python + dependencies):

   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh                                  # macOS / Linux
   ```
   ```powershell
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"   # Windows
   ```

2. **Install dependencies** into a local `.venv`:

   ```bash
   uv sync
   ```
   Then prefix python calls with `uv run`, or activate the venv (`source .venv/bin/activate`).

3. **ffmpeg** (notebook training videos) — bundled via the `imageio-ffmpeg` dependency, so no
   separate install is needed. To use a system build instead: `brew install ffmpeg`,
   `apt install ffmpeg`, or [ffmpeg.org/download](https://ffmpeg.org/download.html).

4. **LaTeX** (optional) — figures use LaTeX text when a `latex` binary is on `PATH`, and fall
   back to matplotlib mathtext otherwise. For publication-quality figures install
   [TeX Live](https://www.tug.org/texlive/) or [MiKTeX](https://miktex.org/); on Linux install
   `texlive-latex-base texlive-latex-extra texlive-fonts-recommended cm-super dvipng`.

## Full replication

Regenerates all paper data and figures (float64 → `.results/`):

```bash
./generate_all_results.sh     # macOS / Linux
```
```powershell
./generate_all_results.ps1    # Windows (PowerShell)
```

Runs every solver then every figure script: ~15 min on a powerful desktop CPU such as a MacStudio. For float32 and other variations, see [`replication/README.md`](replication/README.md).

## Running individual experiments

Each model is a standalone solver module with a `jsonargparse` CLI:

- `asset_pricing_sequential.py` — sequence-space asset pricing (fundamental price, bubble, TVC diagnostic).
- `growth_sequential.py` — sequence-space optimal growth (incl. the butterfly multiple-steady-state variant).
- `growth_recursive.py` — recursive (state-space) optimal growth.
- `mv_red_2020_rbc.py` — Mendoza–Villalvazo (RED 2020) small open economy RBC, discrete shocks.
- `mv_red_2020_rbc_continuous.py` — continuous-state version of the same model.

```bash
uv run python asset_pricing_sequential.py                                   # defaults
uv run python growth_sequential.py --use_float64 false --seed 1             # flags map to function args
uv run python asset_pricing_sequential.py --opt_set '{"optimizer": "adam", "max_epochs": 100}'  # nested settings via inline JSON

uv run python asset_pricing_sequential.py --print_config > config.yaml      # dump a JSON/YAML config...
uv run python asset_pricing_sequential.py --config config.yaml --seed 2     # ...then reuse / override it
```

For interactive exploration — plots, diagnostics, and inline training videos — use the driver
notebooks under [`notebooks/`](notebooks/README.md).

The discrete MV (RED 2020) RBC run compares against a MATLAB FiPIT reference solution
committed at `mv_red_2020_reference/mv2020_rbc_reference.npz`. The RED MATLAB source is
**not** redistributed here; to regenerate the reference (needs MATLAB + internet) see
[`mv_red_2020_reference/README.md`](mv_red_2020_reference/README.md).

## License

MIT
