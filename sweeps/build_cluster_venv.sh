#!/bin/bash
# One-time, login-node build of a persistent Alliance-wheelhouse venv for the
# wandb sweeps. A single venv serves both CPU and GPU nodes: the jax cuda12
# plugin is always installed, so jax runs on an H100 when the node has one and
# falls back to CPU otherwise. One shared env lets concurrent CPU and GPU jobs
# reuse it. Re-run to rebuild (it removes the venv first).
#
#   Usage: sweeps/build_cluster_venv.sh        (run from anywhere in the repo)
#
# jax/flax/etc., wandb, and the cuda plugin come from the wheelhouse (--no-index);
# only nlls-gram comes from PyPI (Fir login/compute nodes have internet). The cuda/cudnn
# module versions are Fir's (2026-06) -- adjust per cluster. At runtime always
# `module load python/3.12 cuda/12.9 cudnn/9.13.1.26` before sourcing the venv
# (harmless on a CPU node); on a login node jax.devices() shows cpu (no GPU
# there), so confirm the H100 with a separate `srun` device check.
set -euo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"   # repo root (this file lives in sweeps/)
VENV=.venv-cluster

module load python/3.12 cuda/12.9 cudnn/9.13.1.26
WHEELS="jax jaxlib flax jsonargparse numpy pandas wandb jax_cuda12_plugin jax_cuda12_pjrt"

echo "=== building ${VENV} ==="
rm -rf "$VENV"
python -m venv "$VENV"
source "$VENV/bin/activate"
pip install --no-index --upgrade pip >/dev/null
pip install --no-index $WHEELS
pip install 'nlls-gram>=0.3.2'   # PyPI: the only dep not in the wheelhouse
python -c "import jax, flax, wandb, jsonargparse, nlls_gram; print('venv ok | jax', jax.__version__, '| wandb', wandb.__version__, '| devices', jax.devices())"
echo "BUILD_DONE (${VENV})"
