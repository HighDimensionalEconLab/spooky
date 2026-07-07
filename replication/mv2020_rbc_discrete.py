from __future__ import annotations

import jsonargparse

import mv2020_rbc_discrete
from replication.utilities import enable_compilation_cache, ensemble, save_experiment

enable_compilation_cache()


def run(use_float64: bool = True, verbose: bool = False):
    output_dir = ".results" if use_float64 else ".results_float32"
    common = dict(
        use_float64=use_float64,
        verbose=verbose,
        measure_compilation=False,
        data_set=dict(num_test_trajectories=1),  # deterministic: one path per IC
    )
    meta = dict(use_float64=use_float64)
    # Float64 affords tighter early-stop polish bars than the solver default 1e-9 (the
    # Euler-only solves converge in a few cheap epochs); float32 validation MSE cannot
    # reach these floors, so the float32 path keeps the defaults.
    det_stop = dict(val_euler_mse_threshold=1e-14) if use_float64 else {}
    stoch_stop = dict(val_euler_mse_threshold=1e-10) if use_float64 else {}

    def go(name, **experiment):
        print(f"{name}: -> {output_dir}/")
        results_df, frames, hyperparameters = ensemble(
            mv2020_rbc_discrete.mv2020_rbc_discrete, 1, options={**common, **experiment}
        )
        save_experiment(
            name,
            results_df,
            frames,
            output_dir,
            meta,
            prefix="mv2020_rbc_discrete",
            hyperparameters=hyperparameters,
        )

    # ensemble of stochastic test trajectories from a debtor IC (b < 0); test_df
    # carries the MATLAB reference policy for the relative-error panes
    go(
        "stochastic",
        b_0=-120.0,
        deterministic=False,
        data_set=dict(num_test_trajectories=128),
        stop_set=stoch_stop,
    )

    # perfect-foresight transitions from three bond ICs
    go("det_creditor", b_0=400.0, deterministic=True, stop_set=det_stop)
    go("det_neutral", b_0=0.0, deterministic=True, stop_set=det_stop)
    go("det_debtor", b_0=-120.0, deterministic=True, stop_set=det_stop)


if __name__ == "__main__":
    jsonargparse.CLI(run)
