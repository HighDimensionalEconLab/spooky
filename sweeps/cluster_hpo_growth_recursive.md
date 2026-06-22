# Cluster HPO — deterministic recursive RBC (`growth_recursive.py`), Fir, 2026-06-18

Four wandb sweeps on **Fir** (CPU, float64), project `highdimensionaleconlab/spooky`,
10 agents each (`--account=def-jlperla --cpus-per-task=2 --mem=8G`, `OMP_NUM_THREADS=2`).
Note Fir CPU cores are ~4x slower than the dev laptop for this tiny float64 workload, so
the absolute `train_time` here (~3.5–5 s) shows as ~0.9–1.3 s locally.

## Speed sweeps (`train_time_success`, bayes) — three variants

Minimize the median (11 seeds) per-attempt `train_time` conditional on acceptance.
Precision pinned (`val_loss_threshold=1e-9`); acceptance gates ONLY on the solver's own
residuals (`test_euler_mean_abs < 1e-4` AND transversality `< 1e-6`) — never on the
baseline-referenced policy error.

| sweep | id | best `train_time_success` | best config (width/depth, init_damping, train_T, tvc_T, steps, tvc_penalty) |
|---|---|---|---|
| g=0 (Mode A, k_0=0.4)      | `tijtrnes` | 3.36 s | 8/2, 1.9e-7, 40, 200, 16, 1.59 |
| g=0.02 (Mode A, k_0=0.5)   | `ehto2q69` | 3.39 s | 32/2, 8.2e-7, 30, 250, 16, 9.21 |
| butterfly (Mode A, k_0=1.0)| `32lrd3pt` | 3.86 s | 32/3, 1.37e-5, 40, 200, 24, 1.89 |

Gains over the script defaults (16/3, ~3.5–3.9 s) are marginal (~4%), and the fastest
configs prefer tiny/shallow nets (8/2, 32/2). **Defaults kept** (16/3 is the safe,
robust choice that also handles the butterfly). Sweeps stopped after harvesting.

The multi-seed butterfly basin-robustness sweep, the production basin figure, and the
WITH/NO-TVC comparison now live in `sweeps/butterfly_ensemble/README.md`.
