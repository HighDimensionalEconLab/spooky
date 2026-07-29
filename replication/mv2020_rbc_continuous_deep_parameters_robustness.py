"""Deep-parameter robustness sweep for the MV continuous model.

The editor's core revision demand: solve the Mendoza-Villalvazo model across ~10
ex-ante reasonable parameter sets with the same method and hyperparameters, no
per-set tuning. The ten calibrations and the opt-in boundary probe are defined
in CALIBRATIONS below. Every run uses the shipping configuration (k_0 = 630,
b_0 = -100, float64, 128 test trajectories, TVC as confirmation only); only the
structural parameters listed per set change.

Run as a module: `uv run python -m replication.mv2020_rbc_continuous_deep_parameters_robustness`
Outputs per set: the standard parquet/JSON bundle under
`.results/mv2020_rbc_continuous_robust_<name>_*`, plus a final summary
(printed and saved as mv2020_rbc_continuous_robustness_summary.json). The
sanity figures and the results table (markdown + LaTeX) are built separately by
`replication.mv2020_rbc_continuous_deep_parameters_robustness_figures`.
"""

from __future__ import annotations

import json
import pathlib

import jsonargparse
import pandas as pd

import mv2020_rbc_continuous
from replication.utilities import enable_compilation_cache, ensemble, save_experiment

enable_compilation_cache()

BASE_VOLS = dict(sigma_A=0.0134, sigma_R=0.0194, sigma_p=0.0345)

# The ten calibrations. Patient/impatient move the ergodic location along the
# beta*R_bar = 1 manifold; the vol, persistence, and adjustment-cost sets move the
# spread; risk aversion shifts the bond distribution via precautionary savings;
# compound_stress stacks the stressors at once.
# Each entry: name -> structural-parameter overrides relative to the MV 2020 baseline.
CALIBRATIONS = {
    "baseline": {},
    "patient": dict(beta=0.94, R_bar=1.0 / 0.94),
    "impatient": dict(beta=0.90, R_bar=1.0 / 0.90),
    "high_vol": {k: 1.5 * v for k, v in BASE_VOLS.items()},
    "low_vol": {k: 0.5 * v for k, v in BASE_VOLS.items()},
    "persistent": dict(rho_A=0.75, rho_R=0.75, rho_p=0.85),
    "high_risk_aversion": dict(sigma=3.0),
    "low_risk_aversion": dict(sigma=1.5),
    "cheap_investment": dict(a=1.5),
    "compound_stress": dict(
        sigma=3.0, a=1.5, rho_p=0.85, **{k: 1.5 * v for k, v in BASE_VOLS.items()}
    ),
}

# Opt-in boundary probe (NOT one of the ten): breaks beta * R_bar = 1, the annuity
# structure the identity init relies on. Reported separately if run.
BETA_R_PROBE = {"beta_r_probe": dict(R_bar=1.075)}


def run(
    use_float64: bool = True,
    n_seeds: int = 1,
    verbose: bool = False,
    include_beta_r_probe: bool = False,
):
    output_dir = ".results" if use_float64 else ".results_float32"
    common = dict(
        use_float64=use_float64,
        verbose=verbose,
        b_0=-100.0,  # shipping debtor IC; k_0 = 630 is the solver default
        data_set=dict(num_test_trajectories=128),
    )
    stoch_stop = dict(train_loss_threshold=2e-9) if use_float64 else {}

    calibrations = dict(CALIBRATIONS)
    if include_beta_r_probe:
        calibrations.update(BETA_R_PROBE)

    summary = []
    for name, overrides in calibrations.items():
        print(f"robust_{name}: {n_seeds} seed(s), overrides={overrides or 'none'}")
        results_df, frames, hyperparameters = ensemble(
            mv2020_rbc_continuous.mv2020_rbc_continuous,
            n_seeds,
            options={**common, **overrides, "stop_set": stoch_stop},
        )
        save_experiment(
            f"robust_{name}",
            results_df,
            frames,
            output_dir,
            dict(use_float64=use_float64, n_seeds=n_seeds, overrides=overrides),
            prefix="mv2020_rbc_continuous",
            hyperparameters=hyperparameters,
        )
        for _, r in results_df.iterrows():
            summary.append(
                dict(
                    calibration=name,
                    seed=int(r["seed"]),
                    attempt=int(r["attempt"]),
                    accepted=bool(r["solution_accepted"]),
                    test_euler_mean_abs=float(r["test_euler_mean_abs"]),
                    log_b_tvc=float(r["log_b_tvc"]),
                    log_k_tvc=float(r["log_k_tvc"]),
                )
            )

    table = pd.DataFrame(summary)
    print("\n== deep-parameter robustness summary ==")
    print(table.to_string(index=False, float_format="%.3g"))
    out = pathlib.Path(output_dir) / "mv2020_rbc_continuous_robustness_summary.json"
    out.write_text(json.dumps(summary, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    jsonargparse.CLI(run)
