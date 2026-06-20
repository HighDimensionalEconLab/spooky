import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from common import make_movie, save_results_json  # noqa: E402

from asset_pricing_sequential import (  # noqa: E402
    DataSettings,
    OptimizerSettings,
    asset_pricing_sequential,
)

NAME = "asset_pricing_sequential"


def parse_int_list(value):
    if value is None or value == "":
        return None
    return [int(v.strip()) for v in value.split(",") if v.strip()]


def mark_training_grid(ax, train_t, train_t_max):
    ax.axvline(train_t_max, color="0.2", linestyle=":", linewidth=0.9)
    ymin, _ = ax.get_ylim()
    ax.scatter(
        train_t,
        np.full_like(train_t, ymin, dtype=float),
        marker="|",
        color="0.15",
        s=45,
        alpha=0.7,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--y_0", type=float, default=0.08)
    parser.add_argument("--beta", type=float, default=0.9)
    parser.add_argument("--g", type=float, default=-0.1)
    parser.add_argument("--c", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--mlp_width", type=int, default=32)
    parser.add_argument("--mlp_depth", type=int, default=3)
    parser.add_argument("--train_t_max", type=int, default=29)
    parser.add_argument("--train_t_values", type=str, default=None)
    parser.add_argument("--val_T", type=int, default=None)
    parser.add_argument("--val_tvc_T", type=int, default=200)
    parser.add_argument("--test_T", type=int, default=29)
    parser.add_argument("--test_tvc_T", type=int, default=200)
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
        val_tvc_T=args.val_tvc_T,
        test_T=args.test_T,
        test_tvc_T=args.test_tvc_T,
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
            else (2000 if args.optimizer == "adam" else 5)
        ),
        val_loss_threshold=(
            args.val_loss_threshold
            if args.val_loss_threshold is not None
            else (1e-8 if args.optimizer == "adam" else 1e-9)
        ),
    )
    out_dir = ROOT / ".results" / (args.name or NAME)

    results, extras = asset_pricing_sequential(
        y_0=args.y_0,
        beta=args.beta,
        g=args.g,
        c=args.c,
        seed=args.seed,
        mlp_width=args.mlp_width,
        mlp_depth=args.mlp_depth,
        data_set=data_set,
        opt_set=opt_set,
        record_trajectories=args.movie,
    )
    save_results_json(results, out_dir)

    df = extras["summary_trajectories"]
    nn = df[df["label"] == "test"].copy()
    train_t = np.asarray(extras["train_t"])
    train_t_max = int(train_t.max())

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(nn["t"], nn["p_f_t"], color="0.1", linestyle="--", label="fundamental")
    ax.plot(nn["t"], nn["p_t"], color="C0", label="sequence NN")
    ax.set_xlabel("t")
    ax.set_ylabel("price")
    mark_training_grid(ax, train_t, train_t_max)
    ax.legend(fontsize=8)
    fig.suptitle(f"{args.name or NAME} (g={args.g}, c={args.c})")
    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "prices.png", dpi=120)
    plt.close(fig)

    panels = [
        ("p_rel_error", "relative price error"),
        ("p_bubble", "bubble"),
        ("euler_residual", "pricing residual"),
    ]
    fig, axes = plt.subplots(len(panels), 1, figsize=(7, 7), sharex=True)
    for ax, (col, ylabel) in zip(axes, panels):
        ax.plot(nn["t"], nn[col], color="C0")
        ax.axhline(0.0, color="0.2", linestyle="--", linewidth=0.8)
        mark_training_grid(ax, train_t, train_t_max)
        ax.set_ylabel(ylabel)
    axes[-1].set_xlabel("t")
    fig.tight_layout()
    fig.savefig(out_dir / "errors.png", dpi=120)
    plt.close(fig)

    if args.movie and extras["trajectories"] is not None:
        movie_groups = [("sequence NN", "C0", extras["trajectories"])]
        movie_panels = [
            {"col": "p_t", "label": "price"},
            {"col": "p_bubble", "label": "bubble", "hline": 0.0},
            {"col": "p_rel_error", "label": "relative price error", "hline": 0.0},
            {"col": "euler_residual", "label": "pricing residual", "hline": 0.0},
        ]
        make_movie(movie_groups, movie_panels, out_dir / "training.mp4")


if __name__ == "__main__":
    main()
