from __future__ import annotations

import jsonargparse

import growth_sequential
from replication.utilities import enable_compilation_cache, ensemble, save_experiment

enable_compilation_cache()


def run(use_float64: bool = True, n_seeds: int = 100, verbose: bool = False):
    output_dir = ".results" if use_float64 else ".results_float32"
    train_loss_threshold = 1e-12 if use_float64 else 1e-7
    common = dict(
        beta=0.9,
        k_0=0.4,
        z_0=1.0,
        alpha=1.0 / 3.0,
        delta=0.1,
        sigma=1.0,
        mlp_depth=4,
        mlp_width=128,
        hidden_activation="tanh",
        last_activation="softplus",
        hidden_bias=True,
        last_bias=True,
        use_float64=use_float64,
        verbose=verbose,
        measure_compilation=False,
        opt_set=dict(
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

    def go(name, **experiment):
        print(f"{name}: {n_seeds} seeds -> {output_dir}/")
        results_df, frames = ensemble(
            growth_sequential.growth_sequential,
            n_seeds,
            options={**common, **experiment},
        )
        save_experiment(
            name, results_df, frames, output_dir, meta, prefix="growth_sequential"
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


if __name__ == "__main__":
    jsonargparse.CLI(run)
