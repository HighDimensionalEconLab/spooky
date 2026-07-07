from __future__ import annotations

import jsonargparse
import numpy as np
import pandas as pd

import growth_sequential
from replication.utilities import enable_compilation_cache, ensemble, save_experiment

enable_compilation_cache()

# Same k_0 range as the recursive package; density is set per experiment below.
BUTTERFLY_K0_MIN, BUTTERFLY_K0_MAX = 0.4, 4.2


def run(use_float64: bool = True, n_seeds: int = 100, verbose: bool = False):
    output_dir = ".results" if use_float64 else ".results_float32"
    train_loss_threshold = 1e-12 if use_float64 else 1e-7
    mlp = dict(
        mlp_depth=4,
        mlp_width=128,
        hidden_activation="tanh",
        last_activation="softplus",
        hidden_bias=True,
        last_bias=True,
    )
    common = dict(
        beta=0.9,
        k_0=0.4,
        z_0=1.0,
        alpha=1.0 / 3.0,
        delta=0.1,
        sigma=1.0,
        use_float64=use_float64,
        verbose=verbose,
        measure_compilation=False,
        stop_set=dict(
            train_loss_threshold=train_loss_threshold,
            max_epochs=200,
            max_train_time=60.0,
        ),
    )
    meta = dict(
        use_float64=use_float64,
        train_loss_threshold=train_loss_threshold,
        n_seeds=n_seeds,
    )

    def go(name, output_rescaling="none", **experiment):
        print(f"{name}: {n_seeds} seeds -> {output_dir}/")
        results_df, frames, hyperparameters = ensemble(
            growth_sequential.growth_sequential,
            n_seeds,
            options={
                **common,
                **experiment,
                "hc_set": {**mlp, "output_rescaling": output_rescaling},
            },
        )
        save_experiment(
            name,
            results_df,
            frames,
            output_dir,
            meta,
            prefix="growth_sequential",
            hyperparameters=hyperparameters,
        )

    # g = 0 (capital settles at the steady state), dense training grid
    go(
        "g0",
        g=0.0,
        output_rescaling="none",
        data_set=dict(train_t_min=0, train_t_max=29, test_T=50),
    )

    # sparse training grids
    go(
        "g0_grid_1",
        g=0.0,
        output_rescaling="none",
        data_set=dict(
            train_t_min=0,
            train_t_max=0,
            train_t_extra_points=[0, 1, 2, 4, 6, 8, 12, 16, 20, 24, 29],
            test_T=50,
        ),
    )
    go(
        "g0_grid_2",
        g=0.0,
        output_rescaling="none",
        data_set=dict(
            train_t_min=0,
            train_t_max=0,
            train_t_extra_points=[0, 1, 4, 8, 12, 16, 20, 24, 29],
            test_T=50,
        ),
    )

    # short training horizons (extrapolation stress)
    go(
        "g0_t_max_9",
        g=0.0,
        output_rescaling="none",
        data_set=dict(train_t_min=0, train_t_max=9, test_T=20),
    )
    go(
        "g0_t_max_14",
        g=0.0,
        output_rescaling="none",
        data_set=dict(train_t_min=0, train_t_max=14, test_T=25),
    )

    # capital starting far below the steady state (large transition)
    go(
        "g0_small_k_0",
        k_0=0.01,
        g=0.0,
        output_rescaling="none",
        data_set=dict(train_t_min=0, train_t_max=29, test_T=50),
    )

    # g = 0.02 (balanced growth path), learnable rescaling
    go(
        "g_positive",
        g=0.02,
        output_rescaling="exponential",
        data_set=dict(train_t_min=0, train_t_max=29, test_T=50),
    )
    go(
        "g_positive_linear_scaling",
        g=0.02,
        output_rescaling="linear",
        data_set=dict(train_t_min=0, train_t_max=29, test_T=50),
    )

    # Butterfly basin outcome (correct / false-positive / failed) over the k_0 grid.
    def butterfly_grid(name, g, output_rescaling, seeds, num_attempts, n_points):
        grid = np.linspace(BUTTERFLY_K0_MIN, BUTTERFLY_K0_MAX, n_points)
        bf_data = dict(
            train_t_min=0, train_t_max=29, test_T=50, test_tvc_T=200, settle_T=50
        )
        bf_stop = dict(
            num_attempts=num_attempts,
            max_epochs=200,
            max_train_time=5.0,
            train_loss_threshold=train_loss_threshold,
        )
        rows = []
        trajs = []
        bf_hyperparameters = None
        for k0 in grid:
            results_df, frames, hyperparameters = ensemble(
                growth_sequential.growth_sequential,
                seeds,
                options={
                    **common,
                    "a": 0.5,
                    "b_1": 3.0,
                    "b_2": 2.5,
                    "k_0": float(k0),
                    "g": g,
                    "hc_set": {**mlp, "output_rescaling": output_rescaling},
                    "data_set": bf_data,
                    "stop_set": bf_stop,
                },
            )
            rows.append(results_df)
            if bf_hyperparameters is None:  # identical across ICs (up to k_0)
                bf_hyperparameters = hyperparameters
            if seeds == 1:  # keep the single trajectory per IC for the basin plot
                trajs.append(
                    frames["test_df"].assign(
                        k_0=float(k0),
                        basin_correct=bool(results_df["basin_correct"].iloc[0]),
                        false_positive=bool(results_df["false_positive"].iloc[0]),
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
            prefix="growth_sequential",
            hyperparameters=bf_hyperparameters,
        )

    # one seed per initial condition; dense g=0 grid (retried until it converges),
    # coarser g>0 grid with few attempts (the exponential-rescaling runs are the
    # expensive ones; near-kink ICs that miss are reported as non-converged rather
    # than retried indefinitely).
    butterfly_grid(
        "butterfly_g0",
        g=0.0,
        output_rescaling="none",
        seeds=1,
        num_attempts=10,
        n_points=200,
    )
    butterfly_grid(
        "butterfly_g_positive",
        g=0.02,
        output_rescaling="exponential",
        seeds=1,
        num_attempts=2,
        n_points=50,
    )


if __name__ == "__main__":
    jsonargparse.CLI(run)
