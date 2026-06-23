# Spooky Boundaries at a Distance: Inductive Bias and Dynamic Macroeconomic Models

Machine-learning solvers for forward-looking economic models with inductive-bias /
transversality constraints.

## Setup

1. **Install [uv](https://docs.astral.sh/uv/)** — it manages Python + dependencies:

   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh                                  # macOS / Linux
   ```
   ```powershell
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"   # Windows
   ```

2. **(Optional) Install dependencies** into a local `.venv`:

   If you execute any scripts with `uv run python` or `uv run jupyter`, the correct dependencies are installed automatically. Alternatively, run:

   ```bash
   uv sync
   ```

   Then activate the venv (`source .venv/bin/activate`) and use `python` directly, or prefix python calls with `uv run`.

3. **(Optional) Additional Dependencies**
   - **LaTeX** — figures use LaTeX text when a `latex` binary is on `PATH`, and fall
   back to matplotlib mathtext otherwise. For publication-quality figures install
   [TeX Live](https://www.tug.org/texlive/) or [MiKTeX](https://miktex.org/); on Linux install
   `texlive-latex-base texlive-latex-extra texlive-fonts-recommended cm-super dvipng`.
   - **ffmpeg** (notebook training videos) — bundled via the `imageio-ffmpeg` dependency, so no
   separate install is needed. To use a system build instead: `brew install ffmpeg`,
   `apt install ffmpeg`, or [ffmpeg.org/download](https://ffmpeg.org/download.html).

## Full replication

Regenerates all paper data and figures (float64 → `.results/`):

```bash
./generate_all_results.sh     # macOS / Linux
```
```powershell
./generate_all_results.ps1    # Windows (PowerShell)
```

Runs every solver then every figure script: ~15 min on a powerful desktop CPU such as a Mac Studio. For float32 and other variations, see [`replication/README.md`](replication/README.md).

(Optional) To regenerate the MATLAB reference solution for the discrete Mendoza–Villalvazo (RED 2020) model, see [`mv_red_2020_reference/README.md`](mv_red_2020_reference/README.md).

## Running individual experiments

Each model is a standalone solver module with a `jsonargparse` CLI:

- `asset_pricing_sequential.py` — sequence-space asset pricing (fundamental price, bubble, TVC diagnostic).
- `growth_sequential.py` — sequence-space optimal growth (incl. the butterfly multiple-steady-state variant).
- `growth_recursive.py` — recursive (state-space) optimal growth.
- `mv_red_2020_rbc.py` — Mendoza–Villalvazo (RED 2020) small open economy RBC, discrete shocks.
- `mv_red_2020_rbc_continuous.py` — continuous-state version of the same model.

```bash
uv run python asset_pricing_sequential.py                                   # defaults
uv run python growth_sequential.py --use_float64 false --seed=1             # flags map to function args
uv run python asset_pricing_sequential.py --opt_set '{"optimizer": "adam", "max_epochs": 100}'  # nested settings via inline JSON

uv run python asset_pricing_sequential.py --print_config > config.yaml      # dump a JSON/YAML config...
uv run python asset_pricing_sequential.py --config config.yaml --seed=2     # ...then reuse / override it
```

Alternatively, if a virtual environment with the correct dependencies is activated (e.g., `source .venv/bin/activate` or through
the VS Code Select Interpreter command), you can run the solvers directly with `python` instead of `uv run python`.


## Notebooks

The notebooks can be used by either:
- The builtin [VS Code Jupyter support](https://marketplace.visualstudio.com/items?itemName=ms-toolsai.jupyter) extension.  Just ensure you have built the environment (e.g., `uv sync`) and then choose the `.venv` Python kernel; or
- Or run a JupyterLab server in the venv with `uv run jupyter lab` or activate the venv and run `jupyter lab` directly.

There are two variations on the notebooks:
- **Driver / front-end** (`asset_pricing_sequential.qmd`,
  `growth_sequential.qmd`, `growth_recursive.qmd`, `mv_2020_discrete.qmd`,
  `mv_2020_continuous.qmd`): thin notebooks that import and call the top-level
  solver modules. `mv_2020_discrete.qmd` also covers the deterministic
  perfect-foresight baselines.
- **Annotated** (`asset_pricing_sequential_annotated.qmd`,
  `growth_sequential_annotated.qmd`, `growth_recursive_annotated.qmd`,
  `mv_2020_continuous_annotated.qmd`): self-contained, inlined versions with
  exposition on the algorithm steps.

## Optimization
The default optimizer is the classic NLLS algorithm [Levenberg–Marquardt](https://en.wikipedia.org/wiki/Levenberg–Marquardt_algorithm), which mixes [Gauss–Newton](https://en.wikipedia.org/wiki/Gauss–Newton_algorithm) with gradient descent. Since the underdetermined system is typically fat rather than tall, the optimal algorithm solves the dual form using gram matrices. See the package [`nlls-gram`](https://pypi.org/project/nlls-gram/) for details.

The expository notebooks implement this directly, but all drivers also support `lbfgs` and `adam`. These need more steps than the gram-LM default (and, for `adam`, a relaxed `train_loss_threshold`); the following solve `asset_pricing_sequential` end to end in ~1 s each (accepted, lower-precision solutions):

```bash
# L-BFGS — reaches the default 1e-12 tolerance
uv run python asset_pricing_sequential.py \
  --opt_set '{"optimizer": "lbfgs", "max_epochs": 500, "train_steps_per_epoch": 10}'

# Adam — exponential-decay learning rate, relaxed 1e-8 tolerance
uv run python asset_pricing_sequential.py \
  --opt_set '{"optimizer": "adam", "lr": 0.01, "max_epochs": 2000, "train_steps_per_epoch": 20, "train_loss_threshold": 1e-8, "decay_rate": 0.97, "decay_steps": 400}'
```

## License

[MIT](https://opensource.org/license/mit)
