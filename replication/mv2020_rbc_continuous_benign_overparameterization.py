# Benign-overparameterization matrix for the MV continuous model: the same solver
# configuration across a width x depth grid of the policy net, 11 seeds each, with
# no per-experiment tuning (only max_epochs/num_attempts raised globally so every
# size gets a fighting chance). float32 only, sized for a GPU run -- the float64
# CPU path takes hours at the large widths -- so results land in .results_float32/.
# Not part of generate_all_results.sh or all_results.json; generate_extra_results.sh
# runs it when a GPU backend is present. Run directly as a module:
# `python -m replication.mv2020_rbc_continuous_benign_overparameterization`
# Each experiment writes the standard parquet/JSON bundle under
# `.results_float32/mv2020_rbc_continuous_benign_w<width>_d<depth>_*`; the companion
# `..._figures` module prints the median summary table and writes the LaTeX table.

from __future__ import annotations

import jsonargparse

import mv2020_rbc_continuous
from replication.utilities import enable_compilation_cache, ensemble, save_experiment

enable_compilation_cache()


def run(
    n_seeds: int = 11,
    verbose: bool = False,
    widths: list[int] = [16, 32, 64, 128, 256],
    depths: list[int] = [3, 4],
):
    output_dir = ".results_float32"
    common = dict(
        use_float64=False,
        verbose=verbose,
        data_set=dict(num_test_trajectories=128),
    )
    stop_set = dict(max_epochs=100, num_attempts=5)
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
                dict(use_float64=False, n_seeds=n_seeds, width=width, depth=depth),
                prefix="mv2020_rbc_continuous",
                hyperparameters=hyperparameters,
            )


if __name__ == "__main__":
    jsonargparse.CLI(run)
