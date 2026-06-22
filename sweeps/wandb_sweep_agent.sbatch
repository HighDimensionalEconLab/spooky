#!/bin/bash
#SBATCH --job-name=wandb_sweep
#SBATCH --output=sweeps/logs/sweep_%A_%a.out
# One wandb-agent worker per array task. Resources + --array come from the sbatch CLI
# flags (see sweeps/README.md); behaviour comes from env vars passed via --export:
#   PROJECT_DIR   absolute path to the synced repo (where the venv + the sweep yaml live)
#   SWEEP_ID      entity/spooky/<sweep_id> returned by `wandb sweep`
#   VENV          optional: venv dir to activate (default .venv-gpu; pass VENV=.venv-cpu
#                 for a CPU-only build so one sbatch serves both CPU and GPU nodes).
#   WANDB_MODE    online (default) on internet-enabled compute nodes (Fir verified)
#   AGENT_COUNT   optional: runs this worker pulls before exiting. Unset -> unbounded
#                 (runs until the walltime kills the job; ends TIMEOUT, which is expected).
# cuda/cudnn are loaded for the default .venv-gpu's jax cuda12 plugin; harmless on a
# CPU-only job (jax just falls back to cpu).
set -euo pipefail
cd "${PROJECT_DIR}"
module load python/3.12 cuda/12.9 cudnn/9.13.1.26
source "${VENV:-.venv-gpu}/bin/activate"
export WANDB_MODE="${WANDB_MODE:-online}"
echo "host=$(hostname) array_task=${SLURM_ARRAY_TASK_ID:-NA} sweep=${SWEEP_ID} count=${AGENT_COUNT:-unlimited} mode=${WANDB_MODE}"
nvidia-smi || true
python -c "import jax; print('jax devices:', jax.devices())" || true
if [ -n "${AGENT_COUNT:-}" ]; then
  wandb agent --count "${AGENT_COUNT}" "${SWEEP_ID}"
else
  wandb agent "${SWEEP_ID}"
fi
