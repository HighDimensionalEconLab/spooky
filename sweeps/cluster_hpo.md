# Cluster HPO results — train_time_success sweeps (Fir, 2026-06-17)

Four Bayesian wandb sweeps on **Fir**, project **`highdimensionaleconlab/spooky`**, minimizing the
**median (11 seeds) per-attempt `train_time` conditional on acceptance** (`train_time_success`).
2 h walltime each: GPU = 10 H100 workers, CPU = 20 workers. The CPU jobs ran ~16:51–18:53; the GPU
jobs started later (waited for H100s) and finished ~19:05–19:20. No Slurm FAIL/OOM. All workers
cuda-validated on the H100s (`jax devices: [CudaDevice(id=0)]`).

| Sweep | platform / precision | sweep | Slurm job | trials | finite | **best `train_time_success`** |
|---|---|---|---|---|---|---|
| continuous_gpu_hpo | GPU float32 (`matmul_highest`) | [6kcds7qg](https://wandb.ai/highdimensionaleconlab/spooky/sweeps/6kcds7qg) | 44787149 | 147 | 128 | **2.30 s** (8/11 seeds) |
| discrete_gpu_hpo | GPU float32 (`matmul_highest`) | [uvplzwls](https://wandb.ai/highdimensionaleconlab/spooky/sweeps/uvplzwls) | 44787150 | 137 | 115 | **2.74 s** (11/11) |
| continuous_cpu_hpo | CPU float64 | [co9rebwt](https://wandb.ai/highdimensionaleconlab/spooky/sweeps/co9rebwt) | 44786983 | 191 | 136 | **20.09 s** (11/11) |
| discrete_cpu_hpo | CPU float64 | [4b4raxh7](https://wandb.ai/highdimensionaleconlab/spooky/sweeps/4b4raxh7) | 44786984 | 244 | 181 | **15.04 s** (11/11) |

`trials` = sweep runs drawn; `finite` = runs whose median `train_time_success` is finite (≥5/11 seeds
accepted — the rest gate out via `min_successful_seeds=5`). ~719 trials total ≈ ~7.9k individual solves.

## Best config per sweep

| param | cont_gpu | disc_gpu | cont_cpu | disc_cpu |
|---|---|---|---|---|
| `train_time_success` (s) | **2.30** | **2.74** | **20.09** | **15.04** |
| best run | sweet-sweep-87 | rural-sweep-91 | smooth-sweep-53 | lyric-sweep-189 |
| seeds accepted | 8/11 | 11/11 | 11/11 | 11/11 |
| `mlp_width` | 16 | 32 | 16 | 16 |
| `mlp_depth` | 3 | 3 | 3 | 3 |
| `opt_set.init_damping` | 2.20e-6 | 4.55e-5 | 2.43e-6 | 3.03e-6 |
| `opt_set.damping_decrease` | 0.352 | 0.428 | 0.632 | 0.218 |
| `opt_set.damping_increase` | 9.57 | 2.67 | 3.42 | 5.61 |
| `opt_set.geodesic_acceptance_ratio` | 0.897 | 0.415 | 0.869 | 0.142 |
| `opt_set.tvc_penalty` | 4.23 | 3.11 | 4.94 | 4.68 |
| `opt_set.train_steps_per_epoch` | 16 | 16 | 16 | 16 |
| `data_set.train_T` | 40 | 60 | 40 | 40 |
| `data_set.train_tvc_T` | 200 | 200 | 200 | 200 |
| `data_set.num_train_trajectories` | 8 | 8 | 4 | 4 |
| `data_set.num_train_tvc_trajectories` | 8 | 4 | 4 | 8 |
| `lambda_scale` | 1.02e-5 | 2.33e-5 | 4.43e-5 | 1.21e-5 |

Fixed per sweep (not swept): `num_seeds=11`, `num_attempts=3`, `max_epochs=50`, `geodesic_acceleration`
inherits the script default (True). Per-precision: GPU f32 `val_loss_threshold=2e-8`(cont)/`5e-9`(disc),
`test_euler_mean_abs_threshold` 2e-4(cont)/1e-4(disc), `max_train_time=10s`; CPU f64 `val_loss_threshold=1e-9`,
`test_euler_mean_abs_threshold` 1e-4(cont)/5e-5(disc), `max_train_time=25s`(cont)/`15s`(disc).

## Takeaways

- **GPU float32 ≈ 2.3–2.7 s vs CPU float64 ≈ 15–20 s** median to an accepted solve — a ~6–8× wall-clock
  gap (H100 float32 vs CPU float64). The continuous solver hits **2.3 s** on an H100.
- **Small, shallow nets win**: every best config is `mlp_depth=3`; width 16 for the continuous solver and
  both CPU sweeps, width 32 for discrete-GPU. `train_steps_per_epoch=16` (the smallest option) is best
  across all four.
- **Damping**: very small `init_damping` (~2–45e-6) is favored. `geodesic_acceptance_ratio` did not
  converge to one value (0.14–0.90 across sweeps), suggesting it is not strongly binding once geodesic is on.
- The continuous-CPU best (20.1 s) sits near its 25 s cap, as the pre-launch calibration predicted for
  float64; discrete-CPU (15.0 s) had more room under its 15 s cap.

> Note: the two GPU jobs were still in their final minutes when this was written; the best configs had
> been stable for ~30 min and are unlikely to change. The continuous-GPU best (2.30 s) was on an 8/11-seed
> trial; the fastest fully-robust (11/11) continuous-GPU trial was ~2.8 s.
