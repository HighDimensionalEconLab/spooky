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
# only nlls-gram and its lineax/equinox deps come from PyPI (Fir login/compute nodes have
# internet). The cuda/cudnn
# module versions are Fir's (2026-06) -- adjust per cluster. At runtime always
# `module load python/3.12 cuda/12.9 cudnn/9.13.1.26` before sourcing the venv
# (harmless on a CPU node); on a login node jax.devices() shows cpu (no GPU
# there), so confirm the H100 with a separate `srun` device check.
set -euo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"   # repo root (this file lives in sweeps/)
VENV=.venv-cluster

module load python/3.12 cuda/12.9 cudnn/9.13.1.26
WHEELS="jax jaxlib flax jsonargparse numpy pandas wandb optax jax_cuda12_plugin jax_cuda12_pjrt"

echo "=== building ${VENV} ==="
rm -rf "$VENV"
python -m venv "$VENV"
source "$VENV/bin/activate"
pip install --no-index --upgrade pip >/dev/null
pip install --no-index $WHEELS
# nlls-gram >=0.5.0 and its lineax/equinox runtime deps come from PyPI; install them
# --no-deps so pip does not re-resolve the wheelhouse jax/jaxlib (which are not on PyPI).
# Their shared jaxtyping/wadler-lindig deps come from the wheelhouse (--no-index).
pip install --no-index jaxtyping wadler-lindig
pip install --no-deps 'nlls-gram>=0.5.0' lineax equinox
python -c "import jax, flax, wandb, jsonargparse, optax, nlls_gram; print('venv ok | jax', jax.__version__, '| optax', optax.__version__, '| wandb', wandb.__version__, '| devices', jax.devices())"
echo "BUILD_DONE (${VENV})"
