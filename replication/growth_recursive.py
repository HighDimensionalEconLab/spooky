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
        hc_set=dict(mlp_width=32, mlp_depth=3, hidden_activation="silu"),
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


if __name__ == "__main__":
    jsonargparse.CLI(run)
