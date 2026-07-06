# Spooky Boundaries at a Distance: Inductive Bias and Dynamic Macroeconomic Models

Machine-learning solvers for forward-looking economic models with inductive-bias /
transversality constraints.

## Models

Each model has a self-contained core solver at the top level, with a
[jsonargparse](https://github.com/omni-us/jsonargparse) CLI:

- `asset_pricing_sequential` — sequence-space asset pricing (fundamental price, bubble, TVC diagnostic).
- `growth_sequential` — sequence-space optimal growth (incl. the butterfly multiple-steady-state variant).
- `growth_recursive` — recursive (state-space) optimal growth.
- `mv_red_2020_rbc` — Mendoza–Villalvazo (RED 2020) small open economy RBC, discrete shocks.
- `mv_red_2020_rbc_continuous` — continuous-state version of the same model.

Around each `<driver>` the repo follows these file patterns (present where applicable):

- `replication/<driver>.py` — ensemble driver; regenerates the paper's data into `.results/` (parquet + JSON).
- `replication/<driver>_figures.py` — builds the paper figures from `.results/`.
- `notebooks/<driver>..ipynb` — driver notebook that calls the core solver, which can be used for interactive analysis and debugging.
- `notebooks/<driver>_annotated.ipynb` — self-contained, pedagogical version with the algorithm inlined next to the math.
- `notebooks/<driver>_deterministic.ipynb` — companion notebook for the deterministic (perfect-foresight) baselines and their analytic checks.
- `notebooks/<driver>_minimal.py` — minimal, un-annotated Python scripts.

`generate_all_results.sh` runs every replication driver then every figure script (see [Full replication](#full-replication)).

## Setup

1. **Install [uv](https://docs.astral.sh/uv/)** to manage Python + dependencies.  On macOS/Linux run:

   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```
   And on Windows PowerShell run:
   ```powershell
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```

2. **(Optional) Install dependencies** into a local `.venv`:

   If you execute any scripts with `uv run python` or `uv run jupyter`, the correct dependencies are installed automatically.

   Alternatively, run `uv sync` to install the pinned dependencies, then activate the venv (`source .venv/bin/activate`) to use `python` directly.

3. **(Optional) LaTeX:** The replication figures use LaTeX with matplotlib.  To install, use a distribution such as [TeX Live](https://www.tug.org/texlive/) or [MiKTeX](https://miktex.org/); on Linux install
   `texlive-latex-base texlive-latex-extra texlive-fonts-recommended cm-super dvipng`.

## Full replication

With a pre-existing LaTeX installation, only the [uv](https://docs.astral.sh/uv/) installation is needed. Regenerate all paper data and figures (float64 → `.results/`) on macOS / Linux with:

```bash
./generate_all_results.sh
```
Or on Windows PowerShell with:
```powershell
./generate_all_results.ps1
```

This runs every solver then every figure script: **~15 minutes total** on a powerful desktop CPU such as a Mac Studio — roughly **2,000** individual model solves in all. For Float32 and other variations, see [`replication/README.md`](replication/README.md).

(Optional) To regenerate the MATLAB reference solution for the discrete Mendoza–Villalvazo (RED 2020) model, see [`mv_red_2020_reference/README.md`](mv_red_2020_reference/README.md).  Pre-solved reference policies are included in this distribution, so this is not required for replication.

## Running individual experiments

Each core solver (see [Models](#models)) has a [jsonargparse](https://github.com/omni-us/jsonargparse) CLI. Some example arguments:

```bash
# defaults
uv run python asset_pricing_sequential.py

# Change seed and use Float32 (stopping criteria live in stop_set)
uv run python growth_sequential.py --use_float64=false --seed=1 --stop_set.train_loss_threshold=1e-7

# nested settings via inline JSON (opt_set = optimizer, stop_set = stopping criteria)
uv run python asset_pricing_sequential.py --opt_set='{"optimizer": "gram-lm", "geodesic_acceleration": false}'

# dump config to a yaml file
uv run python asset_pricing_sequential.py --print_config > config.yaml

# Reuse a config file, and override some arguments
uv run python asset_pricing_sequential.py --config=config.yaml --seed=2
```

Alternatively, if a virtual environment with the correct dependencies is activated (e.g., `source .venv/bin/activate` or through
the VS Code Select Interpreter command), you can run the solvers directly with `python` instead of `uv run python`.


## Notebooks

The notebooks can be used by either:
- The built-in [VS Code Jupyter support](https://marketplace.visualstudio.com/items?itemName=ms-toolsai.jupyter) extension.  Just ensure you have built the environment (e.g., `uv sync`) and then choose the `.venv` Python kernel; or
- Or run a JupyterLab server in the venv with `uv run jupyter lab` or activate the venv and run `jupyter lab` directly.

Variations per `<driver>` (in `notebooks/`, present where applicable):
- **Driver** `<driver>..ipynb` — thin notebook that imports and calls the top-level solver module.
- **Annotated** `<driver>_annotated..ipynb` — self-contained version with the algorithm inlined and exposition on each step.
- **Deterministic** `<driver>_deterministic..ipynb` — companion for the perfect-foresight baselines with their analytic verification (consumption smoothing, annuity formula).

## Optimization
The default optimizer is the classic NLLS algorithm [Levenberg–Marquardt](https://en.wikipedia.org/wiki/Levenberg–Marquardt_algorithm), which mixes [Gauss–Newton](https://en.wikipedia.org/wiki/Gauss–Newton_algorithm) with gradient descent. Since the underdetermined system is typically fat rather than tall, the ideal algorithm solves the dual form using gram matrices. See the package [`nlls-gram`](https://pypi.org/project/nlls-gram/) for details.

The annotated notebooks implement this directly, but all drivers have additional support for `lbfgs` and `adam`.

For example, all optimizers reach the same default `1e-12` tolerance on `asset_pricing_sequential` — `lbfgs` needs more steps than the gram-LM default, and `adam` needs far more:

```bash
uv run python asset_pricing_sequential.py \
  --opt_set='{"optimizer": "lbfgs"}' \
  --stop_set='{"max_epochs": 500, "train_steps_per_epoch": 10}'

uv run python asset_pricing_sequential.py \
  --opt_set='{"optimizer": "adam", "lr": 0.01, "decay_rate": 0.9, "decay_steps": 2000}' \
  --stop_set='{"max_epochs": 4000, "train_steps_per_epoch": 50, "max_train_time": 600}'
```

**NOTES ON OPTIMIZER CHOICE**:
- `lm`: By using the NLLS structure, Levenberg-Marquardt is both the fastest and most robust for this class of problems, with little tuning required.  The `geodesic` option can give a significant speedup for some problems, but will sometimes lead to divergence.
- `lbfgs` tends to be fast and require limited tuning when it works.
  - However, it is sometimes less robust since it does not use the NLLS structure of the residuals, and it can get stuck above the interpolation threshold and fail to converge.  This is unlike LM which tends to converge to the zero-residual solution for underdetermined problems.
  - The `lbfgs` optimizer requires a line search to be stable - which makes calling the optimizer more verbose, but it is a good choice for many problems.
- `adam` can sometimes be fast when perfectly tuned, but is almost always the least robust and slowest solver for this class of problems.
  - Unlike the others, `adam` typically requires a tuning process of choosing the `lr` parameter and the decay schedule
  - With `adam` and other `sgd` tuning is often required to gain any convergence at all, and is not simply a question of small increases in performance.  However, once well tuned `adam` can sometimes provide good generalization performance (although it is sometimes more likely to overfit if it is run without any early stopping).

## License

[MIT](https://opensource.org/license/mit)
