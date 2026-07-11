# Median summary table for the benign-overparameterization matrix: one row per
# (width, depth) experiment found in output_dir (missing experiments are skipped, so
# a partially run matrix still tabulates). Run as a module after the matrix:
# `uv run python -m replication.mv2020_rbc_continuous_benign_overparameterization_figures`

from __future__ import annotations

import json
import pathlib

import jsonargparse
import pandas as pd

WIDTHS = [16, 32, 64, 128, 256]
DEPTHS = [3, 4]


def figures(output_dir: str = ".results"):
    out = pathlib.Path(output_dir)
    rows = []
    for width in WIDTHS:
        for depth in DEPTHS:
            stem = f"mv2020_rbc_continuous_benign_w{width}_d{depth}"
            results_path = out / f"{stem}_results.parquet"
            if not results_path.exists():
                continue
            df = pd.read_parquet(results_path)
            hp = json.loads((out / f"{stem}_hyperparameters.json").read_text())
            # Euler rows in the training residual: bond + capital at every simulated state.
            n_rows = (
                2 * hp["data_set"]["num_train_trajectories"] * hp["data_set"]["train_T"]
            )
            rows.append(
                dict(
                    width=width,
                    depth=depth,
                    total_params=int(df["total_params"].iloc[0]),
                    params_per_row=float(df["total_params"].iloc[0]) / n_rows,
                    frac_accepted=float(df["solution_accepted"].mean()),
                    train_time=float(df["train_time"].median()),
                    attempt=float(df["attempt"].median()),
                    test_euler_mean_abs=float(df["test_euler_mean_abs"].median()),
                    log_b_tvc=float(df["log_b_tvc"].median()),
                    log_k_tvc=float(df["log_k_tvc"].median()),
                )
            )
    table = pd.DataFrame(rows)
    print("== benign overparameterization (medians over seeds) ==")
    print(table.to_string(index=False, float_format="%.3g"))
    csv_path = out / "mv2020_rbc_continuous_benign_overparameterization_table.csv"
    table.to_csv(csv_path, index=False)
    print(f"\nwrote {csv_path}")


if __name__ == "__main__":
    jsonargparse.CLI(figures)
