import sys
from pathlib import Path

import jax.numpy as jnp
import jsonargparse
import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))  # import the root-level solver module

from growth_recursive import (  # noqa: E402
    DataSettings,
    OptimizerSettings,
    Params,
    StoppingCriteria,
    growth_recursive,
    simulate,
)

# Per-point worker for the PRODUCTION butterfly basin sweep `growth_butterfly_grid`.
# Each call solves one (k_0, seed) with residual-only acceptance + retries, then
# classifies where the trained policy actually settles (low/high basin) by rolling it
# forward to a steady state -- ground truth the solver never sees. The correct basin
# is low if k_0 < k_thr else high. Returns the three mutually-exclusive outcomes
# (correct / false_positive / failed) for one run. Driven by wandb_sweep_wrapper.py
# with num_seeds=1 (median = the single run); a wandb GRID sweep fans k_0 x seed out
# over cluster agents, and sweeps/butterfly_ensemble/growth_recursive_butterfly_basin_figure.py reads
# the runs back to plot P(.) vs k_0. Nothing is optimized -- every grid point is data.


# Roll the trained policy forward settle_T steps from (z=1, k_0) and classify which
# stable steady state it settles to ("diverge" if it does not settle near either).
def classify_destination(model, k_0, p, k_low, k_high, settle_T):
    _, final = simulate(jnp.array([[1.0, k_0]]), settle_T, model, p)
    final_k = float(final[0, 1])
    if not np.isfinite(final_k):
        return "diverge", final_k
    d_low, d_high = abs(final_k - k_low), abs(final_k - k_high)
    nearest_k = k_low if d_low < d_high else k_high
    nearest = "low" if d_low < d_high else "high"
    if abs(final_k - nearest_k) / nearest_k > 0.1:
        return "diverge", final_k  # never settled near a steady state
    return nearest, final_k


def butterfly_point(
    k_0: float = 1.0,
    seed: int = 0,
    a: float = 0.5,
    b_1: float = 3.0,
    b_2: float = 2.5,
    alpha: float = 1.0 / 3.0,
    beta: float = 0.9,
    delta: float = 0.1,
    settle_T: int = 400,
    mlp_width: int = 16,
    mlp_depth: int = 4,
    use_float64: bool = True,
    data_set: DataSettings = DataSettings(),
    opt_set: OptimizerSettings = OptimizerSettings(
        init_damping=2.2e-6,
        damping_decrease=0.352,
        damping_increase=9.57,
        geodesic_acceleration=True,
        geodesic_acceptance_ratio=0.897,
    ),
    stop_set: StoppingCriteria = StoppingCriteria(),
    tvc_penalty: float = 4.23,
):
    k_thr = (b_2 / (b_1 - 1.0)) ** (1.0 / alpha)
    gw = 1.0 / beta - (1.0 - delta)
    k_low = (gw / (alpha * a)) ** (1.0 / (alpha - 1.0))
    k_high = (gw / (alpha * a * b_1)) ** (1.0 / (alpha - 1.0))
    p = Params(
        alpha=jnp.asarray(alpha),
        beta=jnp.asarray(beta),
        delta=jnp.asarray(delta),
        g=jnp.asarray(0.0),
        sigma=jnp.asarray(1.0),
        a=jnp.asarray(a),
        b1=jnp.asarray(b_1),
        b2=jnp.asarray(b_2),
        k_thr=jnp.asarray(k_thr),
    )

    res, extras = growth_recursive(
        k_0=k_0,
        a=a,
        b_1=b_1,
        b_2=b_2,
        alpha=alpha,
        beta=beta,
        delta=delta,
        seed=seed,
        mlp_width=mlp_width,
        mlp_depth=mlp_depth,
        use_float64=use_float64,
        data_set=data_set,
        opt_set=opt_set,
        stop_set=stop_set,
        tvc_penalty=tvc_penalty,
        verbose=False,
    )
    accepted = bool(res["solution_accepted"])
    dest, final_k = classify_destination(
        extras["model"], k_0, p, k_low, k_high, settle_T
    )
    correct_basin = "low" if k_0 < k_thr else "high"
    went_right = dest == correct_basin
    return {
        "k_0": float(k_0),
        "seed": int(seed),
        "k_thr": k_thr,
        "k_ss_low": k_low,
        "k_ss_high": k_high,
        # The three mutually-exclusive outcomes (sum to 1 per run).
        "correct": int(accepted and went_right),
        "false_positive": int(accepted and not went_right),
        "failed": int(not accepted),
        "accepted": int(accepted),
        "final_k": float(final_k),
        "euler_mean_abs": float(res["test_euler_mean_abs"]),
        "transversality_residual": float(res["transversality_residual"]),
        "train_time": float(res["train_time"]),
        "attempt": int(res["attempt"]),
    }


if __name__ == "__main__":
    print(jsonargparse.CLI(butterfly_point))
