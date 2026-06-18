import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # import the root-level solver modules

from common import draw_paths, make_movie, save_results_json  # noqa: E402

from mv_red_2020_rbc import mv_red_2020_rbc  # noqa: E402

NAME = "mv_red_2020_rbc_deterministic"
# Same k_0, three verified-accepting bond ICs (from the discrete header).
CASES = [("neutral", 0.0), ("debtor", -120.0), ("creditor", 400.0)]
COLORS = {"neutral": "C0", "debtor": "C1", "creditor": "C2"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--movie", action="store_true")
    args = parser.parse_args()

    out_dir = ROOT / ".results" / NAME

    all_results = {}
    test_groups = []  # (label, color, df_test) for the static plots and movies
    train_groups = []  # (label, color, per-step recorder df) for the movies
    k_ss = mpk_ss = None
    for label, b0 in CASES:
        results, extras = mv_red_2020_rbc(
            deterministic=True, b_0=b0, record_trajectories=args.movie
        )
        all_results[label] = results
        k_ss, mpk_ss = results["k_ss"], results["mpk_ss"]
        df = extras["summary_trajectories"]
        test_groups.append((label, COLORS[label], df[df["label"] == "test"]))
        if args.movie:
            train_groups.append((label, COLORS[label], extras["trajectories"]))

    save_results_json(all_results, out_dir)

    # One static figure per variable, the three cases overlaid. The dashed reference
    # is shared (k_ss, MPK_ss), per-case (each b_0), or absent (c).
    n = len(CASES)
    static_specs = [
        ("k", "k", [k_ss] * n),
        ("b", "b", [b0 for _, b0 in CASES]),
        ("c", "c", [None] * n),
        ("mpk", "MPK", [mpk_ss] * n),
    ]
    for col, ylabel, hlines in static_specs:
        fig, ax = plt.subplots(figsize=(8, 4))
        for (label, color, df_test), hline in zip(test_groups, hlines):
            draw_paths(ax, df_test, col, color=color, hline=hline, label=label)
        ax.set_xlabel("t")
        ax.set_ylabel(ylabel)
        leg = ax.legend()
        for lh in leg.legend_handles:
            lh.set_alpha(1.0)
        fig.tight_layout()
        fig.savefig(out_dir / f"{col}.png", dpi=120)
        plt.close(fig)

    if args.movie:
        # One movie per variable overlaying the 3 cases; b varies by case (no shared line).
        movie_specs = [
            ("k", "k", k_ss),
            ("b", "b", None),
            ("c", "c", None),
            ("mpk", "MPK", mpk_ss),
        ]
        for col, ylabel, hline in movie_specs:
            make_movie(
                train_groups,
                [{"col": col, "label": ylabel, "hline": hline}],
                out_dir / f"{col}.mp4",
            )


if __name__ == "__main__":
    main()
