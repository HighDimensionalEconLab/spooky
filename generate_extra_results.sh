#!/usr/bin/env bash
# Generate the extra (non-core) results: experiments NOT in the main paper or
# appendix (those regenerate via generate_all_results.sh).
#   ./generate_extra_results.sh
#
# Contents:
#   - mv2020_rbc_discrete_tvc (float64 -> .results/): the discrete model with the
#     terminal no-Ponzi row active in training.
#   - benign-overparameterization sweep + table (float32 -> .results_float32/):
#     GPU-sized (the float64 CPU path takes hours at the large widths), so it runs
#     only when a JAX GPU backend is present and is skipped loudly otherwise.
#
# Mixing the two precisions in one invocation is safe: every step is its own
# python process (the x64 flag is set once per process), and the persistent
# compile cache in .jax_cache/ keys entries by program hash, so float32 and
# float64 entries coexist.
set -euo pipefail
cd "$(dirname "$0")"

# Activate the project venv and call its `python` directly.  Defaults to local .venv
# compatible with uv.  Can override the venv for environments such as a cluster
VENV="${VENV:-.venv}"
if [[ ! -f "$VENV/bin/activate" ]]; then
    echo "no venv at $VENV (create it with 'uv sync' locally, or build_cluster_venv.sh on a cluster)" >&2
    exit 1
fi
# shellcheck disable=SC1090
source "$VENV/bin/activate"

start=$SECONDS
echo "==> start: $(date)"

echo "==> mv2020_rbc_discrete_tvc -> .results/"
python -m replication.mv2020_rbc_discrete_tvc --use_float64 true

# The sweep itself needs a GPU; the table only needs the sweep's parquets, so a
# CPU machine with synced .results_float32/ bundles still regenerates the table
# (and errors loudly on a partial matrix).
if python -c "import jax; jax.devices('gpu')" >/dev/null 2>&1; then
    echo "==> benign overparameterization sweep (GPU, float32) -> .results_float32/"
    python -m replication.mv2020_rbc_continuous_benign_overparameterization
    python -m replication.mv2020_rbc_continuous_benign_overparameterization_figures --output_dir .results_float32
elif compgen -G ".results_float32/mv2020_rbc_continuous_benign_w*_results.parquet" > /dev/null; then
    echo "==> no JAX GPU backend: benign table from cached sweep parquets -> .results_float32/"
    python -m replication.mv2020_rbc_continuous_benign_overparameterization_figures --output_dir .results_float32
else
    echo "==> no JAX GPU backend and no cached sweep output: SKIPPING benign overparameterization"
    echo "    (run this script on a GPU machine to generate it)"
fi

elapsed=$((SECONDS - start))
echo "==> end: $(date)"
echo "==> done  (elapsed ${elapsed}s = $((elapsed / 60))m $((elapsed % 60))s)"
