from __future__ import annotations

import jsonargparse

import mv2020_rbc_continuous
from replication.utilities import enable_compilation_cache, ensemble, save_experiment

enable_compilation_cache()


def run(use_float64: bool = True, n_seeds: int = 1, verbose: bool = False):
    output_dir = ".results" if use_float64 else ".results_float32"
    common = dict(
        use_float64=use_float64,
        verbose=verbose,
        data_set=dict(num_test_trajectories=128),  # ensemble of stochastic paths
    )
    meta = dict(use_float64=use_float64, n_seeds=n_seeds)
    # Float64 affords a tighter early-stop polish bar than the solver default 2e-8.
    # float32 keeps the default -- not because it cannot reach 2e-9 (a GPU run
    # settles at 8.8e-10, under it) but because the margin is thin enough that
    # pinning the tighter bar would leave the float32 epoch count at the mercy
    # of arithmetic noise. The discrete model is the one that genuinely cannot:
    # it lands at 1.5e-10 against a 2e-11 float64 bar.
    stoch_stop = dict(train_loss_threshold=2e-9) if use_float64 else {}

    def go(name, **experiment):
        print(f"{name}: {n_seeds} seeds -> {output_dir}/")
        results_df, frames, hyperparameters = ensemble(
            mv2020_rbc_continuous.mv2020_rbc_continuous,
            n_seeds,
            options={**common, **experiment},
        )
        save_experiment(
            name,
            results_df,
            frames,
            output_dir,
            meta,
            prefix="mv2020_rbc_continuous",
            hyperparameters=hyperparameters,
        )

    # ensembles of stochastic test trajectories from three bond ICs (debtor /
    # neutral / creditor), matching the JME-response sweep at k_0 = 630
    go("stochastic", b_0=-100.0, stop_set=stoch_stop)
    go("stochastic_neutral", b_0=0.0, stop_set=stoch_stop)
    go("stochastic_creditor", b_0=100.0, stop_set=stoch_stop)


if __name__ == "__main__":
    jsonargparse.CLI(run)
