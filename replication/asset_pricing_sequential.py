from __future__ import annotations

import jsonargparse

import asset_pricing_sequential
from replication.utilities import enable_compilation_cache, ensemble, save_experiment

enable_compilation_cache()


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
        y_0=0.08,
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
            asset_pricing_sequential.asset_pricing_sequential,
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
            prefix="asset_pricing_sequential",
            hyperparameters=hyperparameters,
        )

    # g = -0.1 (price reaches a steady state), dense training grid
    go(
        "g0",
        g=-0.1,
        c=0.01,
        output_rescaling="none",
        data_set=dict(train_t_min=0, train_t_max=29, test_T=49),
    )

    # sparse training grids
    go(
        "g0_grid_1",
        g=-0.1,
        c=0.01,
        output_rescaling="none",
        data_set=dict(
            train_t_min=0,
            train_t_max=0,
            train_t_extra_points=[0, 1, 2, 4, 6, 8, 12, 16, 20, 24, 29],
            test_T=49,
        ),
    )
    go(
        "g0_grid_2",
        g=-0.1,
        c=0.01,
        output_rescaling="none",
        data_set=dict(
            train_t_min=0,
            train_t_max=0,
            train_t_extra_points=[0, 1, 4, 8, 12, 16, 20, 24, 29],
            test_T=49,
        ),
    )

    # short training horizons (extrapolation stress)
    go(
        "g0_t_max_9",
        g=-0.1,
        c=0.01,
        output_rescaling="none",
        data_set=dict(train_t_min=0, train_t_max=9, test_T=17),
    )
    go(
        "g0_t_max_14",
        g=-0.1,
        c=0.01,
        output_rescaling="none",
        data_set=dict(train_t_min=0, train_t_max=14, test_T=23),
    )

    # g = 0.02 (price grows), learnable rescaling
    go(
        "g_positive",
        g=0.02,
        c=0.0,
        output_rescaling="exponential",
        data_set=dict(train_t_min=0, train_t_max=29, test_T=49),
    )
    go(
        "g_positive_linear_scaling",
        g=0.02,
        c=0.0,
        output_rescaling="linear",
        data_set=dict(train_t_min=0, train_t_max=29, test_T=49),
    )


if __name__ == "__main__":
    jsonargparse.CLI(run)
