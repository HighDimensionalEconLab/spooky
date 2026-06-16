"""Export MATLAB FiPIT `.mat` solutions into a portable NumPy `.npz` layout."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.io import loadmat

# Shock-state permutation from our ordering (A_idx, R_idx, p_idx; p innermost)
# to the MV2020 MATLAB ordering (R_idx, p_idx, A_idx; A innermost).
OURS_TO_MV2020 = np.array([0, 2, 4, 6, 1, 3, 5, 7], dtype=np.int64)
MV2020_TO_OURS = np.argsort(OURS_TO_MV2020).astype(np.int64)
REPO_ROOT = Path(__file__).resolve().parents[1]

RAW_TO_CANONICAL = {
    "mBondPrime": "b_next",
    "mCapitalPrime": "k_next_grid",
    "mPriceK": "q",
    "mC": "c_grid",
    "mL": "L",
    "mMuHat": "mu_over_lambda_grid",
    "mMu": "mu",
    "mV": "imported_input",
    "mGDP": "gdp_grid",
    "mInv": "investment_grid",
    "mNX": "nx_grid",
    "mNX_GDP": "nx_gdp_grid",
    "mB_GDP": "b_gdp_grid",
    "mLev": "leverage_grid",
    "mErgDist": "ergodic_mass",
}

PARAMETER_NAMES = (
    "pSigma",
    "pOmega",
    "pBeta",
    "pAdjC",
    "pPhi",
    "pDelta",
    "pAlpha",
    "pEta",
    "pGamma",
    "pTaxCons",
    "nProd",
    "pDebtLimit",
    "pBondMinSS",
    "pKappa",
    "nBondGrid",
    "nBondMin",
    "nBondMax",
    "nCapitalGrid",
    "nCapitalMin",
    "nCapitalMax",
    "nTol",
    "nTolInner",
    "nTolDist",
    "nIterTol",
    "nIter",
    "nTimeSeconds",
    "nMeanEEbond",
    "nMeanEEcapital",
)


def _scalar(mat: dict[str, Any], name: str) -> float | int | None:
    if name not in mat:
        return None
    value = np.asarray(mat[name]).squeeze()
    if value.size != 1:
        return None
    number = value.item()
    if isinstance(number, np.integer):
        return int(number)
    if isinstance(number, np.floating):
        return float(number)
    return number


def _vector(mat: dict[str, Any], name: str) -> np.ndarray:
    if name not in mat:
        raise KeyError(f"Missing required MATLAB variable {name!r}")
    return np.asarray(mat[name], dtype=np.float64).reshape(-1)


def _matrix(mat: dict[str, Any], name: str) -> np.ndarray:
    if name not in mat:
        raise KeyError(f"Missing required MATLAB variable {name!r}")
    return np.asarray(mat[name], dtype=np.float64)


def _portable_source_path(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def _policy_array_to_python_order(
    mat: dict[str, Any],
    raw_name: str,
    *,
    n_b: int,
    n_k: int,
    n_s: int,
) -> np.ndarray:
    arr = _matrix(mat, raw_name)
    expected_shape = (n_b, n_k, n_s)
    if arr.shape != expected_shape:
        raise ValueError(
            f"{raw_name} has shape {arr.shape}, expected MATLAB order "
            f"{expected_shape} = (n_b, n_k, n_shock)"
        )
    return arr[:, :, OURS_TO_MV2020].transpose(2, 1, 0).copy()


def _derive_lambda_grid(
    values: dict[str, np.ndarray], parameters: dict[str, Any]
) -> np.ndarray:
    missing = [name for name in ("c_grid", "L") if name not in values]
    if missing:
        raise KeyError(f"Cannot derive lambda_grid without exported values: {missing}")
    p_omega = float(parameters["pOmega"])
    p_sigma = float(parameters["pSigma"])
    p_tax_cons = float(parameters["pTaxCons"])
    utility_margin = values["c_grid"] - values["L"] ** p_omega / p_omega
    return utility_margin ** (-p_sigma) / (1.0 + p_tax_cons)


def export_reference_solution(
    mat_file: str | Path,
    parameter_set: str,
    root: str | Path = "mv_red_2020_reference/param_sets",
) -> Path:
    """Export a MATLAB FiPIT solution to `root / parameter_set`.

    The output arrays use Python state order `(s_idx, k_index, b_index)`, where
    `s_idx` follows the repo convention `(A_idx, R_idx, p_idx)`.
    """
    mat_path = Path(mat_file).expanduser().resolve()
    out_dir = Path(root).expanduser().resolve() / parameter_set
    out_dir.mkdir(parents=True, exist_ok=True)

    mat = loadmat(mat_path, squeeze_me=False, struct_as_record=False)
    b_grid = _vector(mat, "vBondGrid")
    k_grid = _vector(mat, "vCapitalGrid")
    n_b = b_grid.size
    n_k = k_grid.size
    m_tran_mv = _matrix(mat, "mTran")
    if m_tran_mv.ndim != 2 or m_tran_mv.shape[0] != m_tran_mv.shape[1]:
        raise ValueError(f"mTran must be square, got shape {m_tran_mv.shape}")
    n_s = int(m_tran_mv.shape[0])
    if n_s != len(OURS_TO_MV2020):
        raise ValueError(f"Expected 8 MV2020 shock states, got {n_s}")

    parameters = {
        name: value
        for name in PARAMETER_NAMES
        if (value := _scalar(mat, name)) is not None
    }
    values = {
        canonical: _policy_array_to_python_order(
            mat,
            raw,
            n_b=n_b,
            n_k=n_k,
            n_s=n_s,
        )
        for raw, canonical in RAW_TO_CANONICAL.items()
        if raw in mat
    }
    values["lambda_grid"] = _derive_lambda_grid(values, parameters)

    canonical_variables = list(values.keys())
    np.savez_compressed(out_dir / "values.npz", **values)

    v_int_rate_net_mv = _vector(mat, "vIntRateGrid")
    grids = {
        "k_grid": k_grid,
        "b_grid": b_grid,
        "mTran_matlab_order": m_tran_mv,
        "mTran_python_order": m_tran_mv[OURS_TO_MV2020][:, OURS_TO_MV2020],
        "ours_to_mv2020": OURS_TO_MV2020,
        "mv2020_to_ours": MV2020_TO_OURS,
        "vProdGrid_matlab_order": _vector(mat, "vProdGrid"),
        "vIntRateGrid_net_matlab_order": v_int_rate_net_mv,
        "vIntRateGrid_gross_matlab_order": v_int_rate_net_mv + 1.0,
        "vPriceGrid_matlab_order": _vector(mat, "vPriceGrid"),
    }
    grids["vProdGrid_python_order"] = grids["vProdGrid_matlab_order"][OURS_TO_MV2020]
    grids["vIntRateGrid_net_python_order"] = grids["vIntRateGrid_net_matlab_order"][
        OURS_TO_MV2020
    ]
    grids["vIntRateGrid_gross_python_order"] = grids["vIntRateGrid_gross_matlab_order"][
        OURS_TO_MV2020
    ]
    grids["vPriceGrid_python_order"] = grids["vPriceGrid_matlab_order"][OURS_TO_MV2020]
    np.savez_compressed(out_dir / "grids.npz", **grids)

    metadata = {
        "parameter_set": parameter_set,
        "source_mat_file": _portable_source_path(mat_path),
        "array_order": {
            "matlab": "(b_index, k_index, shock_mv2020)",
            "python": "(shock_python, k_index, b_index)",
        },
        "shock_order": {
            "matlab_mv2020": "(R_idx, p_idx, A_idx), A_idx innermost",
            "python": "(A_idx, R_idx, p_idx), p_idx innermost",
            "ours_to_mv2020": OURS_TO_MV2020.tolist(),
            "mv2020_to_ours": MV2020_TO_OURS.tolist(),
        },
        "grid_shape": {
            "n_shock": n_s,
            "n_k": n_k,
            "n_b": n_b,
        },
        "canonical_variables": canonical_variables,
        "raw_to_canonical": RAW_TO_CANONICAL,
        "derived_variables": {
            "k_next": "k / pAdjC * (q - 1 + pAdjC)",
            "c": "MATLAB simulation resource constraint using interpolated q, b_next, L, imported_input",
            "gdp": "nProd * prod_shock * k^pGamma * L^pAlpha * imported_input^pEta - price_shock * imported_input",
            "investment": "k_next - (1 - pDelta) * k + pAdjC / 2 * (k_next - k)^2 / k",
            "nx": "-b + b_next / (1 + R_net) + R_net * pPhi * (wage * L + price_shock * imported_input)",
            "nx_gdp": "nx / gdp",
            "b_gdp": "b / gdp",
            "leverage": "(b_next / (1 + R_net) - pPhi * (1 + R_net) * (wage * L + price_shock * imported_input)) / (q * k_next)",
            "lambda": "(c - L^pOmega / pOmega)^(-pSigma) / (1 + pTaxCons)",
            "mu_over_lambda": "mu / lambda",
        },
        "parameters": parameters,
        "units": {
            "vIntRateGrid_net": "MATLAB saved net rate",
            "vIntRateGrid_gross": "net rate plus 1",
        },
    }
    with (out_dir / "metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, sort_keys=True)

    return out_dir


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mat_file", type=Path)
    parser.add_argument("parameter_set")
    parser.add_argument(
        "--root", type=Path, default=Path("mv_red_2020_reference/param_sets")
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    out_dir = export_reference_solution(args.mat_file, args.parameter_set, args.root)
    print(out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
