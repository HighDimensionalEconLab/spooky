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

## Butterfly basin figure (parallelized via a wandb GRID sweep)

The "probability of a false positive (wrong steady-state basin) vs `k_0`" figure
needs many independent solves (50 `k_0` x 50 seeds = 2500), so it is produced as a
wandb **grid** sweep (`growth_butterfly_grid`) filled by parallel agents, then read
back through the wandb API. The solver only ever uses its own residuals (Euler + TVC)
to accept (5 retries, no abstaining); ground truth (the true basin) is computed
offline and never seen by the solver.

1. **Create the sweep** (registers it on wandb's server; starts nothing):
   ```bash
   uv run --group sweep wandb sweep figures/growth_butterfly_grid.yaml
   # -> Creating sweep with ID: <id>     (note entity/project/<id>)
   ```

2. **Fill the grid with agents** -- the grid is finite, so each agent exits when it
   is exhausted. Run them wherever there are CPUs:
   ```bash
   # locally (one or several workers)
   uv run --group sweep wandb agent <entity>/spooky/<id>

   # on a cluster (Alliance / Fir): rsync the repo to scratch, build the shared venv
   # once (sweeps/build_cluster_venv.sh), then submit an array of CPU agents
   # (sweeps/wandb_sweep_agent.sbatch). ~30 one-hour CPU agents clear 2500 runs in
   # ~15 min. See sweeps/cluster_hpo.md / sweeps/README.md for the exact recipe.
   ```

3. **Generate the figure** from the filled sweep:
   ```bash
   uv run --group sweep python figures/growth_recursive_butterfly_basin_figure.py \
       --sweep <entity>/spooky/<id>
   # -> .results/growth_recursive_butterfly_basin/basin_fp.{png,csv}
   ```

The per-point worker is `figures/growth_recursive_butterfly_point.py` (one `(k_0, seed)`
solve + basin classification, driven by `wandb_sweep_wrapper.py` with `num_seeds=1`).
The hyperparameters fixed in `growth_butterfly_grid.yaml` are the basin-robust config
from the HPO (see `sweeps/cluster_hpo_growth_recursive.md`).
