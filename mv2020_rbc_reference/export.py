"""Extract the MATLAB FiPIT `.mat` solution into the small reference `.npz`.

Pulls only the arrays the Python comparison in `mv2020_rbc_discrete.py` actually
uses, reordered into the repo's Python shock order `(A_idx, R_idx, p_idx)`:

    k_grid, b_grid                         state grids
    prod_grid, intrate_gross_grid, price_grid   exo shock grids
    q, lambda_grid                         policy arrays, shape (n_shock, n_k, n_b)

The shocks are reordered from the MV2020 MATLAB order `(R_idx, p_idx, A_idx)` to
ours, and `lambda_grid` is derived from consumption and labor (it is not stored
directly in the `.mat`).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.io import loadmat

# Shock-state permutation from our ordering (A_idx, R_idx, p_idx; p innermost)
# to the MV2020 MATLAB ordering (R_idx, p_idx, A_idx; A innermost).
OURS_TO_MV2020 = np.array([0, 2, 4, 6, 1, 3, 5, 7], dtype=np.int64)


def extract_reference(mat_file: str | Path, out_file: str | Path) -> Path:
    mat = loadmat(Path(mat_file).expanduser(), squeeze_me=False, struct_as_record=False)

    def vec(name):
        return np.asarray(mat[name], dtype=np.float64).reshape(-1)

    def scalar(name):
        return float(np.asarray(mat[name]).reshape(-1)[0])

    def policy(name):
        # raw MATLAB array is (n_b, n_k, n_shock); reorder shocks and move to
        # Python order (n_shock, n_k, n_b).
        arr = np.asarray(mat[name], dtype=np.float64)
        return arr[:, :, OURS_TO_MV2020].transpose(2, 1, 0).copy()

    c_grid, labor = policy("mC"), policy("mL")
    utility_margin = c_grid - labor ** scalar("pOmega") / scalar("pOmega")
    lambda_grid = utility_margin ** (-scalar("pSigma")) / (1.0 + scalar("pTaxCons"))

    out_path = Path(out_file).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        k_grid=vec("vCapitalGrid"),
        b_grid=vec("vBondGrid"),
        prod_grid=vec("vProdGrid")[OURS_TO_MV2020],
        intrate_gross_grid=(vec("vIntRateGrid") + 1.0)[OURS_TO_MV2020],
        price_grid=vec("vPriceGrid")[OURS_TO_MV2020],
        q=policy("mPriceK"),
        lambda_grid=lambda_grid,
    )
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mat_file", type=Path)
    parser.add_argument("out_file", type=Path)
    args = parser.parse_args()
    print(extract_reference(args.mat_file, args.out_file))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
