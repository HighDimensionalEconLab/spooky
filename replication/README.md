# Replication package

Regenerates the data and figures for the asset-pricing-sequential, growth-sequential,
growth-recursive, and mv2020 open-economy RBC (discrete + continuous time) sections of
the transversality paper (JAX/flax + Levenberg–Marquardt). Run everything from the repo
root.

## Generate everything

```bash
./generate_all_results.sh            # float64 -> .results/
./generate_all_results.sh --float32  # float32 -> .results_float32/
```

Runs every solver then every figure script. Includes the recursive butterfly-basin
grid (~30 min); everything else is a few minutes.

## Run individual pieces

```bash
# one model: data, then figures (default float64 -> .results/)
uv run python -m replication.growth_sequential --use_float64 true
uv run python -m replication.growth_sequential_figures --output_dir .results

# float32 instead -> .results_float32/
uv run python -m replication.asset_pricing_sequential --use_float64 false

# quick smoke test (few seeds)
uv run python -m replication.asset_pricing_sequential --use_float64 true --n_seeds 5

# mv2020 open-economy RBC: stochastic k,b test-trajectory ensemble (b<0) + 3 deterministic bond ICs
uv run python -m replication.mv2020_discrete --use_float64 true
uv run python -m replication.mv2020_discrete_figures --output_dir .results

# old lbfgs/float32 baseline (asset pricing + growth sequential) -> results_old/
uv run python -m replication.growth_sequential_old --case old
```

Models: `asset_pricing_sequential`, `growth_sequential`, `growth_recursive`,
`mv2020_discrete`, `mv2020_continuous`. To run a subset of experiments, comment out
`go(...)` blocks in a driver.

## Layout

- `replication/<model>.py` — gram-LM driver (`--use_float64`); `<model>_old.py` is the
  lbfgs/float32 baseline (asset pricing + growth sequential only).
- `replication/<model>_figures.py` — figures (`--output_dir`).
- `replication/utilities.py` — shared ensemble / IO / plotting helpers.

Output dirs are git-ignored: `.results/` (float64), `.results_float32/`, `results_old/`.
