from __future__ import annotations

import jsonargparse
import numpy as np
import pandas as pd

import growth_recursive
from replication.utilities import enable_compilation_cache, ensemble, save_experiment

enable_compilation_cache()

BUTTERFLY_K0_GRID = np.linspace(0.4, 4.2, 50)


def run(
    use_float64: bool = True,
    n_seeds: int = 100,
    verbose: bool = False,
):
    output_dir = ".results" if use_float64 else ".results_float32"
    common = dict(
        beta=0.9,
        alpha=1.0 / 3.0,
        delta=0.1,
        sigma=1.0,
        z_0=1.0,
        mlp_width=16,
        mlp_depth=3,
        hidden_activation="silu",
        use_float64=use_float64,
        verbose=verbose,
        measure_compilation=False,
    )
    meta = dict(use_float64=use_float64, n_seeds=n_seeds)

    def go(name, **experiment):
        print(f"{name}: {n_seeds} seeds -> {output_dir}/")
        results_df, frames = ensemble(
            growth_recursive.growth_recursive,
            n_seeds,
            options={**common, **experiment},
        )
        save_experiment(
            name, results_df, frames, output_dir, meta, prefix="growth_recursive"
        )

    std_opt = dict(
        val_loss_threshold=1e-9 if use_float64 else 3e-8,
        test_euler_mean_abs_threshold=1e-4 if use_float64 else 2e-4,
        max_epochs=100,
        max_train_time=30.0,
    )
    go("g0", k_0=0.4, g=0.0, opt_set=std_opt)  # capital -> steady state
    go("g_positive", k_0=0.4, g=0.02, opt_set=std_opt)  # balanced growth path

    # Butterfly basin outcome (correct / false-positive / failed) over the k_0 grid.
    def butterfly_grid(name, g, seeds, num_attempts):
        bf_data = dict(
            train_T=30, train_tvc_T=200, num_train_tvc_trajectories=1, settle_T=400
        )
        bf_opt = dict(
            num_attempts=num_attempts,
            tvc_penalty=4.0,
            max_train_time=5.0,
            max_epochs=100,
            val_loss_threshold=1e-9 if use_float64 else 3e-8,
            val_tvc_threshold=1e-6,
            test_euler_mean_abs_threshold=3e-5 if use_float64 else 2e-4,
            transversality_residual_threshold=1e-6,
        )
        rows = []
        trajs = []
        for k0 in BUTTERFLY_K0_GRID:
            results_df, frames = ensemble(
                growth_recursive.growth_recursive,
                seeds,
                options={
                    **common,
                    "mlp_depth": 4,
                    "a": 0.5,
                    "b_1": 3.0,
                    "b_2": 2.5,
                    "k_0": float(k0),
                    "g": g,
                    "data_set": bf_data,
                    "opt_set": bf_opt,
                },
            )
            rows.append(results_df)
            if seeds == 1:  # keep the single trajectory per IC for the bifurcation plot
                trajs.append(
                    frames["test_df"].assign(
                        k_0=float(k0),
                        basin_correct=bool(results_df["basin_correct"].iloc[0]),
                    )
                )
            print(
                f"{name} k_0={k0:.3f}: P(correct)={results_df['basin_correct'].mean():.2f}"
            )
        frames_out = {"test_df": pd.concat(trajs, ignore_index=True)} if trajs else {}
        save_experiment(
            name,
            pd.concat(rows, ignore_index=True),
            frames_out,
            output_dir,
            dict(use_float64=use_float64, n_seeds=seeds),
            prefix="growth_recursive",
        )

    # one seed per initial condition, retried until it converges
    butterfly_grid("butterfly_g0", g=0.0, seeds=1, num_attempts=10)
    butterfly_grid("butterfly_g_positive", g=0.02, seeds=1, num_attempts=10)


if __name__ == "__main__":
    jsonargparse.CLI(run)
