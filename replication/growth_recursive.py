from __future__ import annotations

import jsonargparse

import growth_recursive
from replication.utilities import enable_compilation_cache, ensemble, save_experiment

enable_compilation_cache()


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

    std_stop = dict(
        val_loss_threshold=1e-9 if use_float64 else 3e-8,
        test_euler_mean_abs_threshold=1e-4 if use_float64 else 2e-4,
        max_epochs=100,
        max_train_time=30.0,
    )
    go("g0", k_0=0.4, g=0.0, stop_set=std_stop)  # capital -> steady state
    go("g_positive", k_0=0.4, g=0.02, stop_set=std_stop)  # balanced growth path


if __name__ == "__main__":
    jsonargparse.CLI(run)
