# Benign-overparameterization matrix for the MV continuous model: the same solver
# configuration across a width x depth grid of the policy net, 11 seeds each, with
# no per-experiment tuning (only max_epochs/num_attempts raised globally so every
# size gets a fighting chance). Standalone -- not part of generate_all_results.sh or
# all_results.json. Run as a module:
# `uv run python -m replication.mv2020_rbc_continuous_benign_overparameterization`
# Each experiment writes the standard parquet/JSON bundle under
# `.results/mv2020_rbc_continuous_benign_w<width>_d<depth>_*`; the companion
# `..._figures` module prints the median summary table.

from __future__ import annotations

import jsonargparse

import mv2020_rbc_continuous
from replication.utilities import enable_compilation_cache, ensemble, save_experiment

enable_compilation_cache()


def run(
    use_float64: bool = True,
    n_seeds: int = 11,
    verbose: bool = False,
    widths: list[int] = [16, 32, 64, 128, 256],
    depths: list[int] = [3, 4],
):
    output_dir = ".results" if use_float64 else ".results_float32"
    common = dict(
        use_float64=use_float64,
        verbose=verbose,
        data_set=dict(num_test_trajectories=128),
    )
    # Float64 affords the tighter early-stop polish bar used by the main replication
    # driver; float32 keeps the solver default.
    stop_set = dict(
        max_epochs=100,
        num_attempts=5,
        **(dict(train_loss_threshold=2e-9) if use_float64 else {}),
    )
    for width in widths:
        for depth in depths:
            name = f"benign_w{width}_d{depth}"
            print(f"{name}: {n_seeds} seed(s) -> {output_dir}/")
            results_df, frames, hyperparameters = ensemble(
                mv2020_rbc_continuous.mv2020_rbc_continuous,
                n_seeds,
                options={
                    **common,
                    "hc_set": dict(mlp_width=width, mlp_depth=depth),
                    "stop_set": stop_set,
                },
            )
            save_experiment(
                name,
                results_df,
                frames,
                output_dir,
                dict(
                    use_float64=use_float64,
                    n_seeds=n_seeds,
                    width=width,
                    depth=depth,
                ),
                prefix="mv2020_rbc_continuous",
                hyperparameters=hyperparameters,
            )


if __name__ == "__main__":
    jsonargparse.CLI(run)
