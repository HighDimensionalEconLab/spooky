# Butterfly basin ensemble (multi-seed `k_0` grid)

The "probability of a false positive (wrong steady-state basin) vs `k_0`" figure needs
many independent solves (50 `k_0` × 50 seeds = 2500), so it is produced as a wandb
**grid** sweep filled by parallel CPU agents, then read back through the wandb API. The
solver only ever uses its own residuals (Euler + TVC) to accept (5 retries, no
abstaining); ground truth (the true basin) is computed offline and never seen by the
solver.

This directory is self-contained:

- `growth_butterfly_grid.yaml` — production grid (50 `k_0` × 50 seeds, TVC row IN the loss).
- `growth_butterfly_grid_no_tvc.yaml` — identical but with NO TVC row (Euler-only); isolates
  the transversality inductive bias's effect on basin selection.
- `growth_recursive_butterfly_point.py` — per-point worker: one `(k_0, seed)` solve +
  basin classification (driven by `sweeps/wandb_sweep_wrapper.py` with `num_seeds=1`).
- `growth_recursive_butterfly_basin_figure.py` — reads the filled sweep back and plots the
  three-way outcome decomposition.

## Run recipe

Run from the repo root.

1. **Create the sweep** (registers it on wandb's server; starts nothing):
   ```bash
   uv run --group sweep wandb sweep sweeps/butterfly_ensemble/growth_butterfly_grid.yaml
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
   # ~15 min. See sweeps/README.md for the exact recipe.
   ```

3. **Generate the figure** from the filled sweep:
   ```bash
   uv run --group sweep python sweeps/butterfly_ensemble/growth_recursive_butterfly_basin_figure.py \
       --sweep <entity>/spooky/<id>
   # -> .results/growth_recursive_butterfly_basin/basin_fp.{png,csv}
   ```

The hyperparameters fixed in `growth_butterfly_grid.yaml` are the basin-robust config
from the HPO below.

## Basin-robustness sweep (`false_positive_rate`, random) — `y9rpt5ly`

The butterfly has two stable steady states split by the unstable kink `k_thr=1.953`;
from a given `k_0` only one basin is correct. The solver may only use its own residuals
(Euler + TVC) to accept (with retries). A **false positive** is a residual-accepted run
that settles in the WRONG basin — measured offline over a `k_0` grid by rolling the
trained policy to a steady state (ground truth the solver never sees). 44 trials, random
search over the transversality + regularization knobs.

**In the basin interiors the false-positive rate is ~0** (54-sample default check: 0/54).
The false positives concentrate **near the kink**, and the sweep maps the knobs:

| knob | marginal mean false-positive rate |
|---|---|
| `num_attempts` | 1 → 0.071, 3 → 0.114, 5 → 0.127 (acceptance 0.75 → 0.83) |
| `tvc_penalty` | <1 → 0.125, 1–5 → 0.103, **>5 → 0.090** |
| `train_T` | **30 → 0.085**, 50 → 0.085, 70 → 0.106, 90 → 0.152 |
| `mlp_depth` | 3 → 0.123, **4 → 0.092** |
| `mlp_width` | **16 → 0.094**, 32 → 0.118, 64 → 0.110 |
| `test_euler_mean_abs_threshold` | 1e-4 → 0.122, 3e-5 → 0.107, 1e-5 → 0.097 |

### Findings

1. **Retries trade abstention for false positives, not for correctness.** More
   `num_attempts` raises acceptance (fewer non-converged runs) but *raises* the
   false-positive rate, because each retry is another chance to slip a wrong-basin
   solution past the imperfect residual gate. Low `num_attempts` "wins" on FP only by
   abstaining on the hard near-kink points — which is not a real solution.
2. **Near-kink false positives are largely irreducible by acceptance tightening.**
   Tightening `test_euler_mean_abs_threshold` (1e-4 → 1e-5) barely moves the FP rate and
   *lowers* acceptance: the wrong-basin paths are genuinely Euler-consistent (valid paths
   to the *other* stable SS), so the residuals cannot distinguish them. Both stable SS
   are bounded, so the TVC acceptance bar cannot separate them either.
3. **The training-time TVC penalty and a small/short/deep net are the real levers**:
   higher `tvc_penalty`, `train_T=30`, width 16, depth 4 reduce FP genuinely (not via
   abstention).

### Committed (5-retry, no-abstaining) recommendation

`num_attempts=5, tvc_penalty≈2–8, train_T=30, train_tvc_T≈200–250, mlp_width=16,
mlp_depth=4` (≤5 s on Fir). At full commitment this leaves a residual **~8–13%
false-positive rate at the worst near-kink `k_0`**, ~0 elsewhere — the honest, partly
irreducible cost of basin selection from residuals alone. (Speed-HPO context for the
recursive solver lives in `sweeps/cluster_hpo_growth_recursive.md`.)

## Production figure

The basin figure is produced as its own PRODUCTION wandb grid sweep
`growth_butterfly_grid` (`sweeps/butterfly_ensemble/growth_butterfly_grid.yaml`, 50 `k_0` ×
50 seeds, 5 retries, fixed at the basin-robust config above), filled by ~30 parallel CPU
agents (~30 min) and read back via the wandb API by
`sweeps/butterfly_ensemble/growth_recursive_butterfly_basin_figure.py` (raw runs cached to
a local CSV; see the run recipe above). It plots the three-way outcome decomposition
P(correct) / P(false positive) / P(failed) vs `k_0` as stacked bars (they sum to 1 in
each `k_0` slice), with `k_thr` marked — the false-positive slice swells to ~1 in a
sharp band just above the kink `k_thr=1.953` (correct basin is high, the policy picks
low) and is ~0 in both basin interiors.

### Does the transversality bias help basin selection? No.

Two production sweeps, identical except for the TVC row in the training loss
(`num_train_tvc_trajectories` 1 vs 0), 2500 runs each:

| | sweep id | mean P(false positive) | mean P(failed) | mean P(correct) | max P(FP) |
|---|---|---|---|---|---|
| WITH TVC | `odu8z3sx` | 0.043 | 0.009 | 0.948 | 0.96 |
| NO TVC (Euler-only) | `nulnja65` | 0.036 | 0.005 | 0.959 | 0.98 |

The two are essentially identical (Euler-only marginally cleaner). The transversality
penalty does **not** help basin selection here -- the near-kink wrong-basin pick is
intrinsic to the Euler dynamics + the homothetic init, not something the TVC bias
fixes. Combined with the ~15x speedup, that is why Euler-only is the default
(`num_train_tvc_trajectories=0`); the TVC is still monitored on validation/test.
