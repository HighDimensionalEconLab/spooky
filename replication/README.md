# Replication package

Ensemble drivers and figure scripts that regenerate the paper's data and figures for the
asset-pricing-sequential, growth-sequential, growth-recursive, and mv2020 open-economy RBC
(discrete + continuous) models (JAX/flax + gram-form Levenberg–Marquardt).

**Setup and full instructions: see the top-level [README](../README.md).**

## Files

- `<model>.py` — gram-LM ensemble driver (`--use_float64`); writes data to the output dir.
- `<model>_figures.py` — figures + summary JSON (`--output_dir`).
- `collect_json.py` — collects every number embedded in the paper into
  `all_results.json` (`--output_dir`); runs last.
- `utilities.py` — shared ensemble / IO / plotting helpers.

Models: `asset_pricing_sequential`, `growth_sequential`, `growth_recursive`,
`mv2020_rbc_discrete`, `mv2020_rbc_continuous`.

## Generate everything

```bash
./generate_all_results.sh            # macOS / Linux: float64 -> .results/
./generate_all_results.sh --float32  # float32 -> .results_float32/
```
```powershell
./generate_all_results.ps1           # Windows: float64 -> .results/
./generate_all_results.ps1 -Float32  # float32 -> .results_float32/
```

The final step runs `collect_json.py`, which writes `.results/all_results.json` — the
**authoritative source for every number embedded in the paper**. Selection and rounding
to copy/paste significant digits happen there and only there; never recompute or
re-round a paper number downstream.

## Run one model

```bash
uv run python -m replication.growth_sequential --use_float64 true     # data -> .results/
uv run python -m replication.growth_sequential_figures --output_dir .results
```

Output dirs are git-ignored: `.results/` (float64) and `.results_float32/`.
