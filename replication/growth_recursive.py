from __future__ import annotations

import jsonargparse
import numpy as np
import pandas as pd

import growth_recursive
from replication.utilities import enable_compilation_cache, ensemble, save_experiment

enable_compilation_cache()

# Same butterfly k_0 range as the sequential package (spans both basins, crosses the kink).
BUTTERFLY_K0_MIN, BUTTERFLY_K0_MAX = 0.4, 4.2


def run(
    use_float64: bool = True,
    n_seeds: int = 100,
    butterfly: bool = True,  # recursive butterfly basin grids (g0 dense + g_positive)
    verbose: bool = False,
):
    output_dir = ".results" if use_float64 else ".results_float32"
    common = dict(
        beta=0.9,
        alpha=1.0 / 3.0,
        delta=0.1,
        sigma=1.0,
        z_0=1.0,
        hc_set=dict(mlp_width=16, mlp_depth=3, hidden_activation="silu"),
        use_float64=use_float64,
        verbose=verbose,
        measure_compilation=False,
    )
    meta = dict(use_float64=use_float64, n_seeds=n_seeds)

    def go(name, **experiment):
        print(f"{name}: {n_seeds} seeds -> {output_dir}/")
        results_df, frames, hyperparameters = ensemble(
            growth_recursive.growth_recursive,
            n_seeds,
            options={**common, **experiment},
        )
        save_experiment(
            name,
            results_df,
            frames,
            output_dir,
            meta,
            prefix="growth_recursive",
            hyperparameters=hyperparameters,
        )

    std_stop = dict(
        train_loss_threshold=1e-9 if use_float64 else 3e-8,
        max_epochs=100,
        max_train_time=30.0,
    )
    go("g0", k_0=0.4, g=0.0, stop_set=std_stop)  # capital -> steady state
    go("g_positive", k_0=0.4, g=0.02, stop_set=std_stop)  # balanced growth path

    # Generalization: train on two ICs bracketing the steady state (one below, one above), then
    # test on six -- the two training ICs, two interpolation points between them, and two
    # extrapolation points just outside the training range. Each test IC is scored against its
    # own shooting baseline, so the figure can contrast interpolation vs extrapolation error.
    gen_test_k0 = [0.3, 0.4, 1.2, 2.8, 3.6, 4.0]
    gen_test_cat = ["outside", "train", "between", "between", "train", "outside"]
    print(f"generalization: {n_seeds} seeds -> {output_dir}/")
    gen_results, gen_frames, gen_hyperparameters = ensemble(
        growth_recursive.growth_recursive,
        n_seeds,
        options={
            **common,
            "k_0": [0.4, 3.6],  # one below the steady state, one above
            "test_k_0": gen_test_k0,
            "g": 0.0,
            "stop_set": std_stop,
        },
    )
    gen_td = gen_frames["test_df"]  # tag each test trajectory with its IC and category
    gen_td["k_0"] = gen_td["trajectory"].map(dict(enumerate(gen_test_k0)))
    gen_td["category"] = gen_td["trajectory"].map(dict(enumerate(gen_test_cat)))
    gen_frames["test_df"] = gen_td
    save_experiment(
        "generalization",
        gen_results,
        gen_frames,
        output_dir,
        meta,
        prefix="growth_recursive",
        hyperparameters=gen_hyperparameters,
    )

    # Butterfly basin outcome (correct / false-positive / failed) over the k_0 grid.
    # Euler-only training (no transversality trajectory): the softplus(0) flat init at k_0
    # starts each IC on the correct side of the kink, which selects the basin on its own.
    def butterfly_grid(name, g, seeds, num_attempts, n_points):
        grid = np.linspace(BUTTERFLY_K0_MIN, BUTTERFLY_K0_MAX, n_points)
        bf_stop = dict(
            num_attempts=num_attempts,
            max_epochs=80,
            max_train_time=3.0,
            train_loss_threshold=1e-9 if use_float64 else 3e-8,
        )
        rows, trajs = [], []
        bf_hyperparameters = None
        for k0 in grid:
            results_df, frames, hyperparameters = ensemble(
                growth_recursive.growth_recursive,
                seeds,
                options={
                    **common,
                    "a": 0.5,
                    "b_1": 3.0,
                    "b_2": 2.5,
                    "k_0": float(k0),
                    "g": g,
                    "hc_set": dict(mlp_width=16, mlp_depth=4, hidden_activation="silu"),
                    "data_set": dict(settle_T=400),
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
            prefix="growth_recursive",
            hyperparameters=bf_hyperparameters,
        )

    # One seed per initial condition; grids crossing the kink (retried until they converge --
    # these solve fast or not at all, ~0.9s/point). On by default; disable with --butterfly false.
    # The g=0 grid is dense (200 pts); the positive-growth grid matches the sequential package's
    # 50 points, to check whether the flat-init basin selection holds along a balanced-growth path.
    if butterfly:
        butterfly_grid("butterfly_g0", g=0.0, seeds=1, num_attempts=10, n_points=200)
        butterfly_grid(
            "butterfly_g_positive", g=0.02, seeds=1, num_attempts=10, n_points=50
        )


if __name__ == "__main__":
    jsonargparse.CLI(run)
