# Spooky Boundaries at a Distance: Inductive Bias and Dynamic Macroeconomic Models

Machine-learning solvers for forward-looking economic models with inductive-bias /
transversality constraints.

## Models

Each model has a self-contained core solver at the top level, with a
[jsonargparse](https://github.com/omni-us/jsonargparse) CLI:

- `asset_pricing_sequential` — sequence-space asset pricing (fundamental price, bubble, TVC diagnostic).
- `growth_sequential` — sequence-space optimal growth (incl. the butterfly multiple-steady-state variant).
- `growth_recursive` — recursive (state-space) optimal growth.
- `mv2020_rbc_discrete` — Mendoza–Villalvazo (RED 2020) small open economy RBC, discrete shocks.
- `mv2020_rbc_continuous` — continuous-state version of the same model.

Alongside each `<driver>`, where applicable: `replication/<driver>.py` (ensemble driver,
data into `.results/`), `replication/<driver>_figures.py` (paper figures),
`notebooks/<driver>.ipynb` (calls the core solver, for interactive analysis),
`notebooks/<driver>_annotated.ipynb` (algorithm inlined next to the math), and
`notebooks/<driver>_minimal.py`.

## Setup

Install [uv](https://docs.astral.sh/uv/):

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh                                     # macOS / Linux
```
```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"  # Windows
```

`uv run` installs the pinned dependencies on first use. The figures typeset text with
LaTeX, so a distribution such as [TeX Live](https://www.tug.org/texlive/) or
[MiKTeX](https://miktex.org/) is also needed (on Linux: `texlive-latex-base
texlive-latex-extra texlive-fonts-recommended cm-super dvipng`).

## Full replication

```bash
./generate_all_results.sh     # macOS / Linux
```
```powershell
./generate_all_results.ps1    # Windows
```

Regenerates every paper number and figure (float64 → `.results/`) — roughly **2,000**
model solves, taking **~10 minutes** on a cold JAX compilation cache and **~7 minutes**
warm, on a desktop CPU such as a Mac Studio. For float32 and single-model runs, see
[`replication/README.md`](replication/README.md).

The last step writes `.results/all_results.json` — the **authoritative source for every
number embedded in the paper**.

The pre-solved MATLAB reference policies for `mv2020_rbc_discrete` ship with the repo,
so replication never needs MATLAB; see
[`mv2020_rbc_reference/README.md`](mv2020_rbc_reference/README.md) to regenerate them.

## Running individual experiments

Each core solver has a [jsonargparse](https://github.com/omni-us/jsonargparse) CLI:

```bash
# defaults
uv run python asset_pricing_sequential.py

# change seed and precision (stopping criteria live in stop_set)
uv run python growth_sequential.py --use_float64=false --seed=1 --stop_set.train_loss_threshold=1e-7

# nested settings via inline JSON (opt_set = optimizer, stop_set = stopping criteria)
uv run python asset_pricing_sequential.py --opt_set='{"geodesic_acceleration": false}'

# dump a config, then reuse it with overrides
uv run python asset_pricing_sequential.py --print_config > config.yaml
uv run python asset_pricing_sequential.py --config=config.yaml --seed=2
```

With the venv activated (`source .venv/bin/activate`, or VS Code's Select Interpreter),
`python` works in place of `uv run python`.

## Notebooks

Open them with the [VS Code Jupyter extension](https://marketplace.visualstudio.com/items?itemName=ms-toolsai.jupyter)
using the `.venv` kernel, or run `uv run jupyter lab`. To regenerate them from their
Quarto sources, see [`notebooks/README.md`](notebooks/README.md).

## Optimization

The optimizer is [Levenberg–Marquardt](https://en.wikipedia.org/wiki/Levenberg–Marquardt_algorithm)
in gram (dual) form, since these underdetermined systems are fat rather than tall — see
[`nlls-gram`](https://pypi.org/project/nlls-gram/). It needs little tuning and tends to
converge to the zero-residual solution. `growth_sequential_optax.py` is a standalone
[optax](https://github.com/google-deepmind/optax) variant (L-BFGS or Adam) for comparison
with first-order scalar-loss optimizers.

## License

[MIT](https://opensource.org/license/mit)
