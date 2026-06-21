# Replication package

Regenerates the data behind the asset-pricing-sequential figures of the
transversality paper using the JAX/flax + Levenberg–Marquardt solver in the root
`asset_pricing_sequential.py`. The matplotlib figure scripts (a later step) read
the parquet/JSON files written here.

## Cases

Each case runs every experiment as a seed ensemble and writes to its own
(git-ignored) directory. All cases use the upstream `4×128 tanh/softplus`
architecture, so the comparison isolates the optimizer and precision.

| case | optimizer | precision | stopping tol. | output dir |
|---|---|---|---|---|
| `float64` | gram-lm | float64 | 1e-12 | `.results/` |
| `float32` | gram-lm | float32 | 1e-7 | `.results_float32/` |
| `old` | lbfgs | float32 | 1e-7 | `results_old/` (direct upstream replication) |

## Run (from the repo root, as a module so the root solver imports cleanly)

```bash
uv run python -m replication.asset_pricing_sequential --case float64   # -> .results/
uv run python -m replication.asset_pricing_sequential --case float32   # -> .results_float32/
uv run python -m replication.asset_pricing_sequential --case old       # -> results_old/

# quick smoke test (few seeds):
uv run python -m replication.asset_pricing_sequential --case float64 --n_seeds 5
```

`--n_seeds` defaults to 100 (the paper's ensemble size); a full case is ~4–6 min.
To run a subset, comment out the `go(...)` blocks you don't want in
`replication/asset_pricing_sequential.py` — each experiment is its own block.

## Experiments

| name | g | c | grid | test_T | rescaling |
|---|---|---|---|---|---|
| `g0` | -0.1 | 0.01 | 0..29 | 49 | none |
| `g0_grid_1` | -0.1 | 0.01 | sparse `[0,1,2,4,6,8,12,16,20,24,29]` | 49 | none |
| `g0_grid_2` | -0.1 | 0.01 | sparse `[0,1,4,8,12,16,20,24,29]` | 49 | none |
| `g0_t_max_9` | -0.1 | 0.01 | 0..9 | 17 | none |
| `g0_t_max_14` | -0.1 | 0.01 | 0..14 | 23 | none |
| `g_positive` | 0.02 | 0.0 | 0..29 | 49 | exponential |
| `g_positive_linear_scaling` | 0.02 | 0.0 | 0..29 | 49 | linear |

## Outputs (per experiment, in the case's directory)

```
asset_pricing_sequential_<exp>_results.parquet   # one row per seed: all scalar results
asset_pricing_sequential_<exp>_test_df.parquet   # per-seed test-grid paths (t, p_t, p_f, ...), seed column
asset_pricing_sequential_<exp>_train_df.parquet  # per-seed training-point frames
asset_pricing_sequential_<exp>.json              # summary stats + stopping criteria (paper numbers)
```

## Figures + paper summary

After a case is generated, render the figures (matplotlib styled to match the
paper) and the combined summary JSON from its output dir:

```bash
uv run python -m replication.asset_pricing_sequential_figures --output_dir .results
```

Produces, in that dir:

```
asset_pricing_sequential_g0.pdf                       # prices + relative error, single run (zoom inset)
asset_pricing_sequential_g0_grids.pdf                 # sparse-grid comparison (single runs + ensembles)
asset_pricing_sequential_g0_t_max_9.pdf               # short horizon + bubble decomposition
asset_pricing_sequential_g0_t_max_14.pdf              # short horizon
asset_pricing_sequential_g_positive.pdf               # growth case, ensemble fans (zoom inset)
asset_pricing_sequential_g_histogram.pdf              # learned growth g_hat distribution
asset_pricing_sequential_g_positive_linear_scaling.pdf
asset_pricing_sequential_summary.json                 # every experiment's scalars combined (paper numbers)
```

Figures use `seed == 0` for single-run panels and all seeds for the
`groupby("t").quantile([0.1, 0.5, 0.9])` fan charts; the JSON's `q10`/`q90` give
the ensemble "chain width".
