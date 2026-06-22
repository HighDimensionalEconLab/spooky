from __future__ import annotations

import jsonargparse

import mv_red_2020_rbc_continuous
from replication.utilities import enable_compilation_cache, ensemble, save_experiment

enable_compilation_cache()


def run(use_float64: bool = True, verbose: bool = False):
    output_dir = ".results" if use_float64 else ".results_float32"
    common = dict(
        use_float64=use_float64,
        verbose=verbose,
        measure_compilation=False,
        data_set=dict(num_test_trajectories=128),  # ensemble of stochastic paths
    )
    meta = dict(use_float64=use_float64)

    def go(name, **experiment):
        print(f"{name}: -> {output_dir}/")
        results_df, frames = ensemble(
            mv_red_2020_rbc_continuous.mv_red_2020_rbc_continuous,
            1,
            options={**common, **experiment},
        )
        save_experiment(
            name, results_df, frames, output_dir, meta, prefix="mv2020_continuous"
        )

    # ensemble of stochastic test trajectories from a debtor IC (b < 0)
    go("stochastic", b_0=-120.0)


if __name__ == "__main__":
    jsonargparse.CLI(run)
