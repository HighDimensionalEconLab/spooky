# Replication package

Ensemble drivers and figure scripts that regenerate the paper's data and figures for the
asset-pricing-sequential, growth-sequential, growth-recursive, and mv2020 open-economy RBC
(discrete + continuous) models (JAX/flax + gram-form Levenberg–Marquardt).

**Setup and full instructions: see the top-level [README](../README.md).**

## Files

- `<model>.py` — gram-LM ensemble driver (`--use_float64`); writes data to the output dir.
- `<model>_figures.py` — figures + summary JSON (`--output_dir`).
- `mv2020_rbc_continuous_deep_parameters_robustness.py` / `..._figures.py` — the
  ten-calibration robustness sweep for the continuous model (same CLI pattern);
  writes the `mv2020_rbc_continuous_robust_<name>_*` bundles, the summary JSON,
  and the LaTeX table `mv2020_rbc_continuous_robustness_table.tex`.
- `mv2020_rbc_discrete_tvc.py` and
  `mv2020_rbc_continuous_benign_overparameterization.py` / `..._figures.py` —
  non-core extras (not in the paper or `all_results.json`), orchestrated by
  `../generate_extra_results.sh`; the benign sweep is float32 and GPU-sized.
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
**authoritative source for every number embedded in the paper** (the successor of the
paper's `tex_parameter_map.csv`). Selection and rounding to copy/paste form happen
there and only there; never recompute or re-round a paper number downstream, and keep
it selective — only values the paper text actually cites (add a number here when the
paper needs it). Cross-seed statistics are medians (key suffix `_median`); error
magnitudes below 0.001 are LaTeX math-mode strings like `1.11 \times 10^{-4}` — the
`sci()` helper is the single place that format is decided.

Values are copy/pasted into the paper manually. Each pasted value in the LaTeX source
is annotated with a no-op comment macro giving its JSON path, so any number in the
paper can be traced back to this file and verified:

```latex
\newcommand{\jsonpath}[1]{}  % no-op marker: JSON path of the adjacent number
... a total of 49921\jsonpath{asset_pricing_sequential/architecture/total_params}
parameters ...
```

## Run one model

```bash
uv run python -m replication.growth_sequential --use_float64 true     # data -> .results/
uv run python -m replication.growth_sequential_figures --output_dir .results
```

Output dirs are git-ignored: `.results/` (float64) and `.results_float32/`.
