#!/usr/bin/env bash
# Regenerate the MV (RED 2020) RBC MATLAB reference solution.
#
# Downloads the Mendoza-Villalvazo (RED 2020) FiPIT replication package
# which is git-ignored and fetched on demand.
# Solves the RBC (non-binding collateral constraint) case in MATLAB, and rebuilds
# the committed mv2020_rbc_reference/mv2020_rbc_reference.npz.
#
# Requires MATLAB and internet. macOS / Linux. Run:
#   bash mv2020_rbc_reference/regenerate_reference.sh
set -euo pipefail
cd "$(dirname "$0")/.."  # repo root

URL="https://red-files-public.s3.amazonaws.com/codes/19/19-424/ReplicationFiles.zip"
REF="mv2020_rbc_reference"
WORK="$REF/original_matlab_code"  # git-ignored download/build dir

MATLAB_BIN="${MATLAB_BIN:-}"
if [[ -z "$MATLAB_BIN" ]]; then
    if [[ -x /Applications/MATLAB_R2026a.app/bin/matlab ]]; then
        MATLAB_BIN=/Applications/MATLAB_R2026a.app/bin/matlab
    else
        MATLAB_BIN=matlab
    fi
fi

# 1. Download + unzip (cached: skip the download if the zip is already present).
mkdir -p "$WORK"
ZIP="$WORK/ReplicationFiles.zip"
[[ -f "$ZIP" ]] || curl -fL -o "$ZIP" "$URL"
unzip -o -q "$ZIP" -d "$WORK"

# 2. Locate the FiPIT solver script. The current journal zip (19-424) ships
# per-table directories, each with a dedicated RBC solver (mainFiPIt_RBC_2.m);
# the baseline calibration is Table2a2bCol1. Older zips shipped a single
# mainFiPItNew.m, accepted as a fallback.
MAIN=$(find "$WORK" -path '*Table2a2bCol1*' -name mainFiPIt_RBC_2.m -print -quit)
[[ -n "$MAIN" ]] || MAIN=$(find "$WORK" -name mainFiPItNew.m -print -quit)
[[ -n "$MAIN" ]] || { echo "no FiPIt RBC solver script found under $WORK" >&2; exit 1; }
FIPIT_DIR=$(cd "$(dirname "$MAIN")" && pwd)  # absolute, for MATLAB cd
echo "==> FiPIT dir: $FIPIT_DIR"

# 3. Patch the downloaded script (transient copy, never committed) for the RBC case:
#    a portable MFiles path (the original derives it from pwd with Windows
#    backslashes and crashes on macOS/Linux) and pKappa = 1.1 (non-binding).
uv run python - "$MAIN" <<'PY'
import re
import sys

path = sys.argv[1]
src = open(path, encoding="latin-1").read()
src, n_path = re.subn(
    r"tMyDir\s*=\s*pwd;.*?addpath\(tMFilesPath\);",
    "addpath(fullfile(fileparts(mfilename('fullpath')), '..', 'MFiles'));",
    src,
    count=1,
    flags=re.DOTALL,
)
src, n_kappa = re.subn(r"pKappa\s*=\s*[-0-9.]+\s*;", "pKappa = 1.1;", src, count=1)
if not (n_path and n_kappa):
    sys.exit(f"patch failed (path={n_path}, pKappa={n_kappa}); upstream file changed?")
open(path, "w", encoding="latin-1").write(src)
print("patched", path)
PY

# 4. Solve headless. The original script ends by saving the whole workspace to
#    solFiPIt_RBC.mat in its own directory.
MAIN_NAME=$(basename "$MAIN")
"$MATLAB_BIN" -batch \
    "cd('$FIPIT_DIR'); set(groot,'defaultFigureVisible','off'); run('$MAIN_NAME');"

# 5. Extract the committed reference .npz from the fresh .mat.
uv run python -m mv2020_rbc_reference.export \
    "$FIPIT_DIR/solFiPIt_RBC.mat" "$REF/mv2020_rbc_reference.npz"
echo "==> wrote $REF/mv2020_rbc_reference.npz"
