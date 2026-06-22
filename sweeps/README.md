# Sweeps — wandb HPO

All wandb sweeps for this repo log to the **`spooky`** project. Every sweep yaml sets
`project: spooky`; keep that consistent when adding new configs.

## Configs

Four Bayes sweeps minimize the **median (over 11 seeds) per-attempt `train_time` conditional
on acceptance** (`train_time_success`) — the config that reaches an accepted solution fastest:

| Config | model | platform | precision | width |
|---|---|---|---|---|
| `continuous_gpu_hpo.yaml` | `mv_red_2020_rbc_continuous.py` | GPU | float32 + `matmul_highest` | {16,32,64} |
| `continuous_cpu_hpo.yaml` | `mv_red_2020_rbc_continuous.py` | CPU | float64 | {16,32} |
| `discrete_gpu_hpo.yaml`   | `mv_red_2020_rbc.py`            | GPU | float32 + `matmul_highest` | {16,32,64} |
| `discrete_cpu_hpo.yaml`   | `mv_red_2020_rbc.py`            | CPU | float64 | {16,32} |

They sweep `mlp_width`, `mlp_depth`, the LM knobs (`init_damping`, `damping_decrease`,
`damping_increase`, `geodesic_acceptance_ratio`), `tvc_penalty`, `train_steps_per_epoch`,
`lambda_scale`, and the data sizes. Precision is fixed per platform with matching
`val_loss_threshold` / `test_euler_mean_abs_threshold`; `geodesic_acceleration` inherits the
script default (`True`); `num_attempts: 3`; per-attempt `max_train_time` 10 s (GPU) / 15 s (CPU).

`continuous_width_sweep.yaml` is a separate grid over width/steps (objective `test_euler_mean_abs`).

Each config points `program:` at the multi-seed wrapper `sweeps/wandb_sweep_wrapper.py`
(paths are relative to the repo root, where `wandb agent` is launched), which runs the solver over 11 replicable seeds
and logs the median seed's results under plain keys plus the best seed's under `best_`. The HPO
objective is the plain `train_time_success` key; `min_successful_seeds: 5` NaN-gates configs that
fewer than 5/11 seeds solve, so Bayes skips them.

## Cluster venv
`build_cluster_venv.sh [cpu|gpu]` builds a persistent venv from the Alliance wheelhouse
(`--no-index`). `cpu` (default) builds `.venv-cpu` (jax on CPU, no cuda); `gpu` adds
`module load cuda/cudnn` plus the jax cuda12 plugin wheels and builds `.venv-gpu` (runs on a
GPU node, falls back to CPU elsewhere). Only `nlls-gram` is outside the wheelhouse — it is
installed last with `--no-deps`. Build once on a login node:

    sweeps/build_cluster_venv.sh cpu   # -> .venv-cpu
    sweeps/build_cluster_venv.sh gpu   # -> .venv-gpu

The sweeps use **`.venv-gpu`**: at runtime the sbatch loads `python/3.12 cuda/12.9
cudnn/9.13.1.26` before activating it.

## Launching on Fir
1. `rsync` the repo to `/scratch/$USER/spooky/` and build the venv (above).
2. `wandb sweep sweeps/<config>.yaml` ×4 → capture each `entity/spooky/<id>`; write them to
   `sweep_ids.json` (`{ "continuous_gpu_hpo": "entity/spooky/<id>", ... }`).
3. Submit one `wandb agent` per array task with `sweeps/wandb_sweep_agent.sbatch`
   (GPU: `--gpus-per-node=<type>:1 --array=1-10`; CPU: `--array=1-20`; both `--time=2:00:00`,
   unbounded — omit `AGENT_COUNT`). See the `clusters` skill `workflows/wandb-sweep.md`.

## Monitoring
`monitor_top5.py` reads `sweep_ids.json` and prints the top-5 solves per sweep every 5 minutes
(also appended to `logs/monitor.log`). Run locally (auth via `~/.netrc`):

    uv run --group sweep python sweeps/monitor_top5.py        # 5-min loop
    uv run --group sweep python sweeps/monitor_top5.py --once # single pass
