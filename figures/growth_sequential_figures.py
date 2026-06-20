import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from common import draw_paths, make_movie, save_results_json  # noqa: E402

from growth_sequential import (  # noqa: E402
    DataSettings,
    OptimizerSettings,
    growth_sequential,
)

NAME = "growth_sequential"


def parse_int_list(value):
    if value is None or value == "":
        return None
    return [int(v.strip()) for v in value.split(",") if v.strip()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--k_0", type=float, default=0.4)
    parser.add_argument("--z_0", type=float, default=1.0)
    parser.add_argument("--g", type=float, default=0.0)
    parser.add_argument("--a", type=float, default=None)
    parser.add_argument("--b_1", type=float, default=None)
    parser.add_argument("--b_2", type=float, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--mlp_width", type=int, default=32)
    parser.add_argument("--mlp_depth", type=int, default=3)
    parser.add_argument("--train_t_max", type=int, default=29)
    parser.add_argument("--train_t_values", type=str, default=None)
    parser.add_argument("--val_T", type=int, default=None)
    parser.add_argument("--test_T", type=int, default=50)
    parser.add_argument("--optimizer", choices=["gram-lm", "adam"], default="gram-lm")
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--val_loss_threshold", type=float, default=None)
    parser.add_argument("--max_epochs", type=int, default=None)
    parser.add_argument("--max_train_time", type=float, default=None)
    parser.add_argument("--train_steps_per_epoch", type=int, default=None)
    parser.add_argument("--name", type=str, default=None)
    parser.add_argument("--movie", action="store_true")
    args = parser.parse_args()

    train_t_values = parse_int_list(args.train_t_values)
    data_set = DataSettings(
        train_t_max=args.train_t_max,
        train_t_values=train_t_values,
        val_T=args.val_T,
        test_T=args.test_T,
    )
    opt_set = OptimizerSettings(
        optimizer=args.optimizer,
        lr=args.lr if args.lr is not None else 1e-3,
        max_epochs=(
            args.max_epochs
            if args.max_epochs is not None
            else (10 if args.optimizer == "adam" else 50)
        ),
        max_train_time=(
            args.max_train_time
            if args.max_train_time is not None
            else (30.0 if args.optimizer == "adam" else 15.0)
        ),
        train_steps_per_epoch=(
            args.train_steps_per_epoch
            if args.train_steps_per_epoch is not None
            else (2000 if args.optimizer == "adam" else 16)
        ),
        val_loss_threshold=(
            args.val_loss_threshold
            if args.val_loss_threshold is not None
            else (1e-8 if args.optimizer == "adam" else 1e-9)
        ),
    )
    out_dir = ROOT / ".results" / (args.name or NAME)

    results, extras = growth_sequential(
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
        opt_set=opt_set,
        record_trajectories=args.movie,
    )
    save_results_json(results, out_dir)

    df = extras["summary_trajectories"]
    nn = df[df["label"] == "test"]
    base = df[df["label"] == "baseline"]
    groups = [("sequence NN", "C0", nn), ("baseline", "C1", base)]
    train_t = np.asarray(extras["train_t"])
    train_t_max = int(train_t.max())

    butterfly = args.a is not None and args.b_1 is not None and args.b_2 is not None
    if args.g == 0.0 and butterfly:
        k_lines = [results["k_ss_low"], results["k_ss_high"]]
        c_lines = [results["c_ss_low"], results["c_ss_high"]]
    elif args.g == 0.0:
        k_lines = [results["k_ss"]]
        c_lines = [results["c_ss"]]
    else:
        k_lines = c_lines = []
    mpk_line = results["mpk_ss"]

    panels = [
        ("k", "k", k_lines),
        ("c", "c", c_lines),
        ("z", "z", []),
        ("mpk", "MPK", [mpk_line]),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), squeeze=False)
    for ax, (col, ylabel, hlines) in zip(axes.ravel(), panels):
        for label, color, g_df in groups:
            draw_paths(ax, g_df, col, color=color, label=label)
        for hl in hlines:
            ax.axhline(hl, color="k", linestyle="--", linewidth=1.0, alpha=0.7)
        ax.axvline(train_t_max, color="0.2", linestyle=":", linewidth=0.9)
        ax.scatter(
            train_t,
            np.full_like(train_t, ax.get_ylim()[0], dtype=float),
            marker="|",
            color="0.15",
            s=45,
            alpha=0.7,
        )
        ax.set_xlabel("t")
        ax.set_ylabel(ylabel)
    leg = axes.ravel()[0].legend(fontsize=8)
    for lh in leg.legend_handles:
        lh.set_alpha(1.0)
    fig.suptitle(f"{args.name or NAME} (k_0={args.k_0}, g={args.g})")
    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "trajectories.png", dpi=120)
    plt.close(fig)

    merged = nn[["t", "k", "c"]].merge(
        base[["t", "k", "c"]],
        on="t",
        suffixes=("_nn", "_baseline"),
    )
    k_err = np.abs(merged["k_nn"] - merged["k_baseline"]) / np.maximum(
        np.abs(merged["k_baseline"]), 1e-12
    )
    c_err = np.abs(merged["c_nn"] - merged["c_baseline"]) / np.maximum(
        np.abs(merged["c_baseline"]), 1e-12
    )
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.semilogy(merged["t"], k_err, color="C0", label="k relative error")
    ax.semilogy(merged["t"], c_err, color="C1", label="c relative error")
    ax.axvline(train_t_max, color="0.2", linestyle=":", linewidth=0.9)
    ax.scatter(
        train_t,
        np.full_like(train_t, ax.get_ylim()[0], dtype=float),
        marker="|",
        color="0.15",
        s=45,
        alpha=0.7,
    )
    ax.set_xlabel("t")
    ax.set_ylabel("relative error")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "errors.png", dpi=120)
    plt.close(fig)

    if args.movie and extras["trajectories"] is not None:
        movie_groups = [("sequence NN", "C0", extras["trajectories"])]
        movie_panels = [
            {"col": "k", "label": "k", "hline": k_lines[-1] if k_lines else None},
            {"col": "c", "label": "c", "hline": c_lines[-1] if c_lines else None},
            {"col": "z", "label": "z"},
            {"col": "mpk", "label": "MPK", "hline": mpk_line},
        ]
        make_movie(movie_groups, movie_panels, out_dir / "training.mp4")


if __name__ == "__main__":
    main()
