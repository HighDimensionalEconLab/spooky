from __future__ import annotations

import jsonargparse

import mv2020_rbc_discrete_tvc
from replication.utilities import enable_compilation_cache, ensemble, save_experiment

enable_compilation_cache()


def run(use_float64: bool = True, verbose: bool = False):
    output_dir = ".results" if use_float64 else ".results_float32"
    common = dict(
        use_float64=use_float64,
        verbose=verbose,
        data_set=dict(num_test_trajectories=1),  # deterministic: one path per IC
    )
    meta = dict(use_float64=use_float64)

    def go(name, **experiment):
        print(f"{name}: -> {output_dir}/")
        results_df, frames, hyperparameters = ensemble(
            mv2020_rbc_discrete_tvc.mv2020_rbc_discrete_tvc,
            1,
            options={**common, **experiment},
        )
        save_experiment(
            name,
            results_df,
            frames,
            output_dir,
            meta,
            prefix="mv2020_rbc_discrete_tvc",
            hyperparameters=hyperparameters,
        )

    # Same experiment grid as replication.mv2020_rbc_discrete, with the terminal
    # no-Ponzi row active in training: a stochastic ensemble from the debtor IC and
    # the perfect-foresight transitions from the three bond ICs.
    go(
        "stochastic",
        b_0=-120.0,
        deterministic=False,
        data_set=dict(num_test_trajectories=128),
    )
    go("det_creditor", b_0=400.0, deterministic=True)
    go("det_neutral", b_0=0.0, deterministic=True)
    go("det_debtor", b_0=-120.0, deterministic=True)


if __name__ == "__main__":
    jsonargparse.CLI(run)
