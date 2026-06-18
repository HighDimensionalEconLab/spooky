import argparse
import sys
from pathlib import Path

import jax.numpy as jnp
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # import the root-level solver modules

from common import save_results_json  # noqa: E402

from growth_recursive import (  # noqa: E402
    DataSettings,
    OptimizerSettings,
    Params,
    growth_recursive,
)
from growth_recursive_butterfly_grid import classify_destination  # noqa: E402

NAME = "growth_recursive_butterfly_basin"


# Probability of a false positive (residual-accepted but settles in the WRONG
# steady-state basin) as a function of the initial capital k_0. For each k_0 on a
# dense grid we run the solver over `seeds` independent reseeds, and record whether
# each run (a) is accepted on its own Euler + transversality residuals and (b) lands
# in the correct basin (low if k_0 < k_thr else high), found by rolling the trained
# policy forward to a steady state. The curve should spike near the unstable kink
# k_thr (where the basin is genuinely delicate) and fall to ~0 in the basin interiors.
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--n_grid", type=int, default=40)
    parser.add_argument("--k0_min", type=float, default=0.4)
    parser.add_argument("--k0_max", type=float, default=4.2)
    parser.add_argument("--settle_T", type=int, default=400)
    parser.add_argument("--a", type=float, default=0.5)
    parser.add_argument("--b_1", type=float, default=3.0)
    parser.add_argument("--b_2", type=float, default=2.5)
    parser.add_argument("--alpha", type=float, default=1.0 / 3.0)
    parser.add_argument("--beta", type=float, default=0.9)
    parser.add_argument("--delta", type=float, default=0.1)
    # Config knobs (defaults = the basin-robust regime from the Fir HPO). 5 retries:
    # the method commits to a solution rather than abstaining, so a failure to
    # converge is reported as such (not hidden as an abstention).
    parser.add_argument("--num_attempts", type=int, default=5)
    parser.add_argument("--tvc_penalty", type=float, default=8.0)
    parser.add_argument("--test_euler_mean_abs_threshold", type=float, default=3e-5)
    parser.add_argument("--train_T", type=int, default=30)
    parser.add_argument("--train_tvc_T", type=int, default=250)
    parser.add_argument("--mlp_width", type=int, default=16)
    parser.add_argument("--mlp_depth", type=int, default=4)
    parser.add_argument("--max_train_time", type=float, default=5.0)
    args = parser.parse_args()

    k_thr = (args.b_2 / (args.b_1 - 1.0)) ** (1.0 / args.alpha)
    gw = 1.0 / args.beta - (1.0 - args.delta)
    k_low = (gw / (args.alpha * args.a)) ** (1.0 / (args.alpha - 1.0))
    k_high = (gw / (args.alpha * args.a * args.b_1)) ** (1.0 / (args.alpha - 1.0))
    p = Params(
        alpha=jnp.asarray(args.alpha),
        beta=jnp.asarray(args.beta),
        delta=jnp.asarray(args.delta),
        g=jnp.asarray(0.0),
        sigma=jnp.asarray(1.0),
        a=jnp.asarray(args.a),
        b1=jnp.asarray(args.b_1),
        b2=jnp.asarray(args.b_2),
        k_thr=jnp.asarray(k_thr),
    )

    data_set = DataSettings(train_T=args.train_T, train_tvc_T=args.train_tvc_T)
    opt_set = OptimizerSettings(
        num_attempts=args.num_attempts,
        tvc_penalty=args.tvc_penalty,
        test_euler_mean_abs_threshold=args.test_euler_mean_abs_threshold,
        max_train_time=args.max_train_time,
    )

    grid = np.linspace(args.k0_min, args.k0_max, args.n_grid)
    p_fp = np.zeros(args.n_grid)  # P(accepted AND wrong basin)
    p_accept = np.zeros(args.n_grid)
    p_correct = np.zeros(args.n_grid)  # P(accepted AND correct basin)
    for i, k0 in enumerate(grid):
        n_acc = n_fp = n_correct = 0
        for s in range(args.seeds):
            res, extras = growth_recursive(
                k_0=float(k0),
                a=args.a,
                b_1=args.b_1,
                b_2=args.b_2,
                alpha=args.alpha,
                beta=args.beta,
                delta=args.delta,
                seed=s,
                mlp_width=args.mlp_width,
                mlp_depth=args.mlp_depth,
                use_float64=True,
                data_set=data_set,
                opt_set=opt_set,
                verbose=False,
            )
            if not res["solution_accepted"]:
                continue
            n_acc += 1
            dest, _ = classify_destination(
                extras["model"], float(k0), p, k_low, k_high, args.settle_T
            )
            correct = "low" if k0 < k_thr else "high"
            if dest == correct:
                n_correct += 1
            else:
                n_fp += 1
        p_fp[i] = n_fp / args.seeds
        p_accept[i] = n_acc / args.seeds
        p_correct[i] = n_correct / args.seeds
        # P(failed/no-convergence after all retries) = not accepted. The three
        # outcomes (correct, false positive, failed) partition every run, so a config
        # cannot hide a hard k_0 as an "abstention" -- it shows up here.
        print(
            f"k_0={k0:.3f} P(correct)={p_correct[i]:.2f} P(FP)={p_fp[i]:.2f} "
            f"P(failed)={1.0 - p_accept[i]:.2f}"
        )

    p_fail = 1.0 - p_accept
    out_dir = ROOT / ".results" / NAME
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savetxt(
        out_dir / "basin_fp.csv",
        np.column_stack([grid, p_fp, p_fail, p_correct, p_accept]),
        delimiter=",",
        header="k_0,p_false_positive,p_failed,p_correct,p_accept",
        comments="",
    )
    save_results_json(
        {
            "k_thr": k_thr,
            "k_ss_low": k_low,
            "k_ss_high": k_high,
            "seeds": args.seeds,
            "config": vars(args),
        },
        out_dir,
    )

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(grid, p_fp, "o-", color="C3", label="P(false positive: wrong basin)")
    ax.plot(grid, p_fail, "s-", color="C1", label="P(failed: no convergence)")
    ax.plot(grid, p_correct, "^-", color="C2", alpha=0.7, label="P(correct basin)")
    ax.axvline(k_thr, color="k", linestyle=":", label=f"kink k_thr={k_thr:.3f}")
    ax.axvline(k_low, color="C2", linestyle=":", alpha=0.4)
    ax.axvline(k_high, color="C2", linestyle=":", alpha=0.4)
    ax.set_xlabel("k_0")
    ax.set_ylabel("probability")
    ax.set_ylim(-0.02, 1.02)
    ax.legend(fontsize=8)
    ax.set_title(
        f"butterfly basin outcomes vs k_0 "
        f"({args.seeds} seeds, {args.num_attempts} retries)"
    )
    fig.tight_layout()
    fig.savefig(out_dir / "basin_fp.png", dpi=120)
    plt.close(fig)
    print(f"\nsaved {out_dir / 'basin_fp.png'}")


if __name__ == "__main__":
    main()
