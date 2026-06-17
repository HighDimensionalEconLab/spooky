#!/bin/bash
# One-time, login-node build of a persistent Alliance-wheelhouse venv for the
# wandb sweeps. Consolidates the CPU and GPU builds into one mode-parameterized
# script (run it again to rebuild; it removes the target venv first).
#
#   Usage: sweeps/build_cluster_venv.sh [cpu|gpu]    (run from anywhere in the repo)
#     cpu (default): module load python;            venv .venv-cluster
#     gpu:           + module load cuda/cudnn;       venv .venv-gpu  (+ jax cuda12 plugin/pjrt)
#
# jax/flax/etc. come from the wheelhouse (--no-index); wandb + nlls-gram from PyPI
# (Fir login/compute nodes have internet). The cuda/cudnn module versions are Fir's
# (2026-06) — adjust per cluster. On a login node `jax.devices()` shows cpu even for
# the gpu venv (no GPU there); confirm the H100 with a separate `srun` device check.
set -euo pipefail
MODE="${1:-cpu}"
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"   # repo root (this file lives in sweeps/)

WHEELS="jax jaxlib flax jsonargparse numpy pandas"
case "$MODE" in
  cpu) module load python/3.12;                           VENV=.venv-cluster ;;
  gpu) module load python/3.12 cuda/12.9 cudnn/9.13.1.26; VENV=.venv-gpu
       WHEELS="$WHEELS jax_cuda12_plugin jax_cuda12_pjrt" ;;
  *)   echo "usage: build_cluster_venv.sh [cpu|gpu]" >&2; exit 1 ;;
esac

echo "=== building ${VENV} (${MODE}) ==="
rm -rf "$VENV"
python -m venv "$VENV"
source "$VENV/bin/activate"
pip install --no-index --upgrade pip >/dev/null
pip install --no-index $WHEELS
pip install wandb 'nlls-gram>=0.2.0'   # PyPI: not in the wheelhouse
python -c "import jax, flax, wandb, jsonargparse, nlls_gram; print('venv ok | jax', jax.__version__, '| wandb', wandb.__version__)"
echo "BUILD_DONE (${VENV})"
