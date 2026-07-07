# Sweeps — wandb HPO

All wandb sweeps for this repo log to the **`spooky`** project. Every sweep yaml sets
`project: spooky`; keep that consistent when adding new configs.

`example_width_depth.yaml` is a worked example: a grid over the policy-network
width/depth for the discrete mv2020 RBC solver, scored by the median-seed
`test_euler_mean_abs` over 5 seeds via `wandb_sweep_wrapper.py`. Its header shows how
to smoke-test one grid point locally with `--sweep_settings.wandb_mode=disabled`
(no wandb credentials needed).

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

## Launching on Digitial Alliance Clusters
1. `rsync` the repo to `/scratch/$USER/spooky/` and build the venv (above).
2. `wandb sweep sweeps/<config>.yaml` per config → capture each `entity/spooky/<id>`; write
   them to `sweep_ids.json` (`{ "example_width_depth": "entity/spooky/<id>", ... }`).
3. Submit one `wandb agent` per array task with `sweeps/wandb_sweep_agent.sbatch`
   (GPU: `--gpus-per-node=<type>:1 --array=1-10`; CPU: `--array=1-20`; both `--time=2:00:00`,
   unbounded — omit `AGENT_COUNT`). See the `clusters` skill `workflows/wandb-sweep.md`.

## Monitoring
`monitor_top5.py` reads `sweep_ids.json` and prints the top-5 solves per sweep every 5 minutes
(also appended to `logs/monitor.log`). Run locally (auth via `~/.netrc`):

    uv run --group sweep python sweeps/monitor_top5.py        # 5-min loop
    uv run --group sweep python sweeps/monitor_top5.py --once # single pass
