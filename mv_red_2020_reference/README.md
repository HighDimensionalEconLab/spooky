# MATLAB FiPIT Reference

Reference solutions for the `mv_red_2020` example, computed with the
Mendoza–Villalvazo (RED 2020) FiPIT MATLAB code. The discrete RBC solve
(`mv_red_2020_rbc.py`) compares its trained policy against these on the visited
states.

- `param_sets/` — the committed exports (`grids.npz`, `values.npz`,
  `metadata.json`); the source of truth used for comparison, loadable with plain
  `numpy` (no MATLAB).
- `original_matlab_code/` — the original MATLAB FiPIT sources and `.mat`
  solutions.
- `export.py` — converts a MATLAB `.mat` solution into a `param_sets/<name>/`
  export.

## Regenerating a parameter set (full replication)

This is a one-time step that needs MATLAB; `scipy` (a project dependency) reads
the `.mat`.

```bash
# 1. produce the .mat with MATLAB FiPIT
uv run python mv_red_2020_reference/original_matlab_code/FiPIT/run_fipit_cli.py \
  --p-kappa 1.1 --n-bond-grid 120 --n-capital-grid 60 \
  --output-dir mv_red_2020_reference/param_sets/test_set/raw \
  --save-file solFiPIt_RBC_test_set.mat --no-plots

# 2. export it into the .npz layout
uv run python -m mv_red_2020_reference.export \
  mv_red_2020_reference/param_sets/test_set/raw/solFiPIt_RBC_test_set.mat \
  test_set --root mv_red_2020_reference/param_sets
```
