# Production figures

Scripts that turn the solvers in the repo root into the paper figures. Each writes
to `.results/<name>/` (git-ignored). Run from the repo root.

## Self-contained figures (one solve, plot locally)

```bash
# Mendoza-Villalvazo RED-2020 RBC (continuous AR(1) + quadrature)
uv run python figures/mv_red_2020_rbc_continuous_figures.py            # add --movie for the MP4
uv run python figures/mv_red_2020_rbc_figures.py                       # discrete-shock variant
uv run python figures/mv_red_2020_rbc_deterministic_figures.py         # deterministic bond ICs

# Deterministic recursive RBC growth: trajectories (k/c/MPK vs baseline), policy k'(k), movie
uv run python figures/growth_recursive_figures.py --k_0=0.4                         # standard g=0
uv run python figures/growth_recursive_figures.py --k_0=0.5 --g=0.02               # TFP growth
uv run python figures/growth_recursive_figures.py --k_0=0.5 --a=0.5 --b_1=3.0 --b_2=2.5  # butterfly
uv run python figures/growth_recursive_figures.py --redraw_ic                       # range/collocation

# Deterministic sequence-space RBC growth: fixed t-grid Euler fit, baseline overlay, movie
uv run python figures/growth_sequential_figures.py                                  # standard g=0
uv run python figures/growth_sequential_figures.py --train_t_values=0,1,2,4,6,8,12,16,20,24,29
uv run python figures/growth_sequential_figures.py --k_0=0.5 --g=0.02
uv run python figures/growth_sequential_figures.py --k_0=0.5 --a=0.5 --b_1=3.0 --b_2=2.5  # butterfly
uv run python figures/growth_sequential_figures.py --movie
uv run python figures/growth_sequential_figures.py --optimizer=adam

# Deterministic sequence-space asset pricing: fixed t-grid pricing-equation fit, fundamental overlay, movie
uv run python figures/asset_pricing_sequential_figures.py
uv run python figures/asset_pricing_sequential_figures.py --train_t_values=0,1,2,4,6,8,12,16,20,24,29
uv run python figures/asset_pricing_sequential_figures.py --g=0.02 --c=0.0
uv run python figures/asset_pricing_sequential_figures.py --movie
uv run python figures/asset_pricing_sequential_figures.py --optimizer=adam
```
