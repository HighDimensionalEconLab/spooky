#!/usr/bin/env bash
# Regenerate the MV (RED 2020) RBC MATLAB reference solution.
#
# Downloads the Mendoza-Villalvazo (RED 2020) FiPIT replication package -- which we
# are NOT licensed to redistribute, so it is git-ignored and fetched on demand --
# solves the RBC (non-binding collateral constraint) case in MATLAB, and rebuilds
# the committed mv_red_2020_reference/mv2020_rbc_reference.npz.
#
# Requires MATLAB and internet. macOS / Linux. Run from anywhere:
#   bash mv_red_2020_reference/regenerate_reference.sh
set -euo pipefail
cd "$(dirname "$0")/.."  # repo root

URL="https://red-files-public.s3.amazonaws.com/codes/19/19-424/ReplicationFiles.zip"
REF="mv_red_2020_reference"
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

# 2. Locate the FiPIT solver dir (the one holding mainFiPItNew.m).
MAIN=$(find "$WORK" -name mainFiPItNew.m -print -quit)
[[ -n "$MAIN" ]] || { echo "mainFiPItNew.m not found under $WORK" >&2; exit 1; }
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
"$MATLAB_BIN" -batch \
    "cd('$FIPIT_DIR'); set(groot,'defaultFigureVisible','off'); run('mainFiPItNew.m');"

# 5. Extract the committed reference .npz from the fresh .mat.
uv run python -m mv_red_2020_reference.export \
    "$FIPIT_DIR/solFiPIt_RBC.mat" "$REF/mv2020_rbc_reference.npz"
echo "==> wrote $REF/mv2020_rbc_reference.npz"
