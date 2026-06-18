import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # import the root-level solver modules

from common import draw_paths, make_movie, save_results_json  # noqa: E402

from growth_recursive import DataSettings, growth_recursive  # noqa: E402

NAME = "growth_recursive"


# The deterministic recursive RBC figures: capital, consumption, and MPK time
# series with the trained policy's test rollout overlaid on the baseline reference
# (shooting or collocation), the policy function k'(k) vs the baseline, and an
# optional training movie over the LM steps. Steady-state reference lines are drawn
# only for g=0 (for g>0 the levels grow on the balanced path, so the baseline
# overlay is the reference instead); the butterfly model draws both its low and
# high steady states.
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--k_0", type=float, default=0.4)
    parser.add_argument("--z_0", type=float, default=1.0)
    parser.add_argument("--g", type=float, default=0.0)
    parser.add_argument("--a", type=float, default=None)
    parser.add_argument("--b_1", type=float, default=None)
    parser.add_argument("--b_2", type=float, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--mlp_width", type=int, default=16)
    parser.add_argument("--mlp_depth", type=int, default=3)
    parser.add_argument("--redraw_ic", action="store_true")
    parser.add_argument("--num_test_trajectories", type=int, default=1)
    parser.add_argument("--name", type=str, default=None)  # output subdir override
    parser.add_argument("--movie", action="store_true")
    args = parser.parse_args()

    data_set = DataSettings(
        redraw_ic=args.redraw_ic,
        num_val_trajectories=8 if args.redraw_ic else 0,
        num_test_trajectories=args.num_test_trajectories,
    )
    out_dir = ROOT / ".results" / (args.name or NAME)

    results, extras = growth_recursive(
        k_0=args.k_0,
        z_0=args.z_0,
        g=args.g,
        a=args.a,
        b_1=args.b_1,
        b_2=args.b_2,
        seed=args.seed,
        mlp_width=args.mlp_width,
        mlp_depth=args.mlp_depth,
        data_set=data_set,
        record_trajectories=args.movie,
    )
    save_results_json(results, out_dir)

    butterfly = args.a is not None and args.b_1 is not None and args.b_2 is not None
    df = extras["summary_trajectories"]
    nn = df[df["label"] == "test"]
    base = df[df["label"] == "baseline"]
    # The shooting baseline path runs longer than the NN test horizon; truncate it
    # for the aligned time-series overlay (but keep the full path for the k'(k)
    # policy plot, where its wider k coverage is useful).
    base_ts = base[base["t"] <= int(nn["t"].max())]
    groups = [("policy (NN)", "C0", nn), ("baseline", "C1", base_ts)]

    # Steady-state reference lines: only meaningful as constants when g=0.
    if args.g == 0.0 and butterfly:
        k_lines = [results["k_ss_low"], results["k_ss_high"]]
        c_lines = [results["c_ss_low"], results["c_ss_high"]]
    elif args.g == 0.0:
        k_lines = [results["k_ss"]]
        c_lines = [results["c_ss"]]
    else:
        k_lines = c_lines = []
    mpk_line = results["mpk_ss"]

    # Time-series panels: k, c, MPK. NN test rollout (C0) over baseline (C1), with
    # the steady-state hlines.
    panels = [("k", "k", k_lines), ("c", "c", c_lines), ("mpk", "MPK", [mpk_line])]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, (col, ylabel, hlines) in zip(axes, panels):
        for label, color, g_df in groups:
            draw_paths(ax, g_df, col, color=color, label=label)
        for hl in hlines:
            ax.axhline(hl, color="k", linestyle="--", linewidth=1.0, alpha=0.7)
        ax.set_xlabel("t")
        ax.set_ylabel(ylabel)
    leg = axes[0].legend(fontsize=8)
    for lh in leg.legend_handles:
        lh.set_alpha(1.0)
    fig.suptitle(f"{args.name or NAME} (k_0={args.k_0}, g={args.g})")
    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "trajectories.png", dpi=120)
    plt.close(fig)

    # Policy function k'(k): the trained policy and the baseline policy at the
    # visited capital levels (k on the x-axis, k' on the y), with the 45-degree line
    # and steady-state markers (k' = k at a steady state).
    fig, ax = plt.subplots(figsize=(6, 5))
    for label, color, g_df in [("policy (NN)", "C0", nn), ("baseline", "C1", base)]:
        sub = g_df.sort_values("k")
        ax.plot(sub["k"], sub["k_next"], color=color, label=label, alpha=0.8)
    lo = float(min(nn["k"].min(), base["k"].min()))
    hi = float(max(nn["k"].max(), base["k"].max()))
    ax.plot([lo, hi], [lo, hi], color="k", linestyle=":", linewidth=1.0, label="45°")
    for kl in k_lines:
        ax.axvline(kl, color="k", linestyle="--", linewidth=0.8, alpha=0.5)
    ax.set_xlabel("k")
    ax.set_ylabel("k'")
    ax.legend(fontsize=8)
    fig.suptitle(f"policy k'(k) — {args.name or NAME}")
    fig.tight_layout()
    fig.savefig(out_dir / "policy.png", dpi=120)
    plt.close(fig)

    if args.movie and extras["trajectories"] is not None:
        movie_groups = [("policy (NN)", "C0", extras["trajectories"])]
        movie_panels = [
            {"col": "k", "label": "k", "hline": k_lines[-1] if k_lines else None},
            {"col": "c", "label": "c", "hline": c_lines[-1] if c_lines else None},
            {"col": "mpk", "label": "MPK", "hline": mpk_line},
        ]
        make_movie(movie_groups, movie_panels, out_dir / "training.mp4")


if __name__ == "__main__":
    main()
