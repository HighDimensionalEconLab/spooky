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

## Butterfly basin-robustness sweep (`false_positive_rate`, random) — `y9rpt5ly`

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
irreducible cost of basin selection from residuals alone.

### Production figure

The basin figure is produced as its own PRODUCTION wandb grid sweep
`growth_butterfly_grid` (`figures/growth_butterfly_grid.yaml`, 50 `k_0` × 50 seeds, 5
retries, fixed at the basin-robust config above), filled by parallel CPU agents and
read back via the wandb API by `figures/growth_recursive_butterfly_basin_figure.py`
(see `figures/README.md`). It plots the three-way outcome decomposition
P(correct) / P(false positive) / P(failed) vs `k_0`, with `k_thr` marked — the
false-positive curve spikes near the kink and falls to ~0 in the basin interiors.
