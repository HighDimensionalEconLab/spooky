#!/usr/bin/env bash
# Generate the full replication output (data + figures) end to end.
#   ./generate_all_results.sh            # float64 -> .results/
#   ./generate_all_results.sh --float32  # float32 -> .results_float32/
# Includes the single-seed butterfly basin grids (g=0 and g=0.02).
set -euo pipefail
cd "$(dirname "$0")"

use_float64=true
output_dir=.results
if [[ "${1:-}" == "--float32" ]]; then
    use_float64=false
    output_dir=.results_float32
fi

# Activate the project venv and call its `python` directly (no uv on the cluster).
# Override VENV for a different env -- on an Alliance cluster run, first
# `module load gcc arrow/24.0.0 python/3.12` (the arrow module ships pyarrow for parquet
# and MUST load before the venv activates), then invoke with VENV=.venv-cpu.
VENV="${VENV:-.venv}"
if [[ ! -f "$VENV/bin/activate" ]]; then
    echo "no venv at $VENV (create it with 'uv sync' locally, or build_cluster_venv.sh on a cluster)" >&2
    exit 1
fi
# shellcheck disable=SC1090
source "$VENV/bin/activate"

start=$SECONDS
echo "==> start: $(date)"

echo "==> data -> $output_dir/"
python -m replication.asset_pricing_sequential --use_float64 "$use_float64"
python -m replication.growth_sequential --use_float64 "$use_float64"
python -m replication.growth_recursive --use_float64 "$use_float64"
python -m replication.mv2020_discrete --use_float64 "$use_float64"
python -m replication.mv2020_continuous --use_float64 "$use_float64"

echo "==> figures -> $output_dir/"
python -m replication.asset_pricing_sequential_figures --output_dir "$output_dir"
python -m replication.growth_sequential_figures --output_dir "$output_dir"
python -m replication.growth_recursive_figures --output_dir "$output_dir"
python -m replication.mv2020_discrete_figures --output_dir "$output_dir"
python -m replication.mv2020_continuous_figures --output_dir "$output_dir"

elapsed=$((SECONDS - start))
echo "==> end: $(date)"
echo "==> done -> $output_dir/  (elapsed ${elapsed}s = $((elapsed / 60))m $((elapsed % 60))s)"
