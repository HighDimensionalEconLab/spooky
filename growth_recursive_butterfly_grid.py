import jax.numpy as jnp
import jsonargparse
import numpy as np
import pandas as pd

from growth_recursive import (
    DataSettings,
    OptimizerSettings,
    Params,
    growth_recursive,
    simulate,
)

# Bespoke butterfly basin-robustness evaluator for HPO. The butterfly production has
# two stable steady states (low/high) split by the unstable kink k_thr; from a given
# k_0 the optimal saddle path goes to LOW if k_0 < k_thr else HIGH. The deep-learning
# solve only ever gets to USE the Euler + transversality residuals to declare a
# solution accepted (we pretend we do not know the true policy), with up to
# num_attempts reseeded retries. The danger is a FALSE POSITIVE: a run whose
# residuals clear the acceptance bars but whose policy actually settles to the WRONG
# steady state.
#
# This script measures that false-positive rate directly. It sweeps a grid of k_0
# spanning both basins (dropping a band around the kink, where even the true basin is
# delicate), calls growth_recursive at each, and for every run records (a) whether it
# was accepted on residuals alone and (b) where its trained policy actually goes,
# found by rolling the policy forward to a steady state -- ground truth we compute
# offline but the solver never sees. An accepted run that lands in the wrong basin
# (or fails to settle) is a false positive.
#
# The HPO objective is false_positive_rate (minimize), gated on a minimum acceptance
# coverage so a config cannot win by simply never accepting; median train time is
# reported so the speed (~<= 2 s/accepted solve) can be held as a side constraint.


# Roll the trained policy forward settle_T steps from (z=1, k_0) and classify which
# stable steady state it settles to (or "diverge" if it does not settle near either).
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


def butterfly_basin_grid(
    seed: int = 0,
    a: float = 0.5,
    b_1: float = 3.0,
    b_2: float = 2.5,
    alpha: float = 1.0 / 3.0,
    beta: float = 0.9,
    delta: float = 0.1,
    # k_0 grid spanning both basins; threshold_band drops the |k_0 - k_thr| < band
    # neighborhood of the kink where the basin is genuinely delicate.
    k0_min: float = 0.5,
    k0_max: float = 4.0,
    n_grid: int = 10,
    threshold_band: float = 0.15,
    settle_T: int = 400,
    # Below this acceptance coverage the config is useless (it "wins" on FP rate only
    # by never accepting), so its false_positive_rate is reported as NaN and the HPO
    # wrapper gates it out via min_successful_seeds.
    min_accept_rate: float = 0.6,
    mlp_width: int = 16,
    mlp_depth: int = 3,
    use_float64: bool = True,
    data_set: DataSettings = DataSettings(),
    opt_set: OptimizerSettings = OptimizerSettings(),
    verbose: bool = True,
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

    grid = [
        float(k)
        for k in np.linspace(k0_min, k0_max, n_grid)
        if abs(k - k_thr) > threshold_band
    ]
    rows = []
    n_acc = n_acc_correct = n_acc_wrong = 0
    accept_times = []
    for i, k0 in enumerate(grid):
        res, extras = growth_recursive(
            k_0=k0,
            a=a,
            b_1=b_1,
            b_2=b_2,
            alpha=alpha,
            beta=beta,
            delta=delta,
            seed=seed * 1000 + i,  # decorrelate the per-k_0 model inits within a grid
            mlp_width=mlp_width,
            mlp_depth=mlp_depth,
            use_float64=use_float64,
            data_set=data_set,
            opt_set=opt_set,
            verbose=False,
        )
        accepted = bool(res["solution_accepted"])
        dest, final_k = classify_destination(
            extras["model"], k0, p, k_low, k_high, settle_T
        )
        correct_basin = "low" if k0 < k_thr else "high"
        went_right = dest == correct_basin
        if accepted:
            n_acc += 1
            accept_times.append(res["train_time"])
            if went_right:
                n_acc_correct += 1
            else:
                n_acc_wrong += 1
        rows.append(
            {
                "k_0": k0,
                "correct_basin": correct_basin,
                "destination": dest,
                "final_k": final_k,
                "accepted": accepted,
                "went_right": went_right,
                "false_positive": accepted and not went_right,
                "policy_error": res["test_abs_relative_policy_error"],
                "euler_mean_abs": res["test_euler_mean_abs"],
                "transversality_residual": res["transversality_residual"],
                "attempt": res["attempt"],
                "train_time": res["train_time"],
            }
        )

    n = len(grid)
    accept_rate = n_acc / n
    fp_rate = n_acc_wrong / n_acc if n_acc > 0 else float("nan")
    # Gate out low-coverage configs so the sweep cannot win by never accepting.
    reported_fp = fp_rate if accept_rate >= min_accept_rate else float("nan")
    results = {
        "false_positive_rate": reported_fp,
        "raw_false_positive_rate": fp_rate,
        "accept_rate": accept_rate,
        "correct_rate": n_acc_correct / n,
        "n_grid": n,
        "n_accepted": n_acc,
        "n_acc_correct": n_acc_correct,
        "n_acc_wrong": n_acc_wrong,
        "k_thr": k_thr,
        "k_ss_low": k_low,
        "k_ss_high": k_high,
        "median_train_time": float(np.median(accept_times))
        if accept_times
        else float("nan"),
        "max_train_time_obs": float(np.max(accept_times))
        if accept_times
        else float("nan"),
        "seed": seed,
    }
    df = pd.DataFrame(rows)
    if verbose:
        print(df.to_string(index=False))
        print("\nSummary:")
        for k, v in results.items():
            print(f"  {k}: {v}")
    return results, {"grid_rows": df}


if __name__ == "__main__":
    jsonargparse.CLI(butterfly_basin_grid)
