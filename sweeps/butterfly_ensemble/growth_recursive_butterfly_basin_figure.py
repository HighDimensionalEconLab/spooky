import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))  # import the root-level helpers

NAME = "growth_recursive_butterfly_basin"


# Butterfly basin outcomes vs k_0, read from the production wandb sweep
# `growth_butterfly_grid` (a grid over k_0 x seed; each run logged one of the three
# mutually-exclusive outcomes correct / false_positive / failed). The slow part is
# pulling ~2500 runs from the wandb API, so the raw per-run rows are cached to a
# local CSV (--out dir); plot tweaks then re-read that cache instantly (pass
# --refresh to re-pull). We aggregate the outcome probabilities per k_0 and draw
# them as STACKED BARS (correct + false positive + failed = 1 in every k_0 slice),
# so the figure shows how the outcome distribution shifts across k_0 -- the
# false-positive slice swells near the unstable kink k_thr and vanishes in the basin
# interiors.
def pull_runs(sweep_path):
    import wandb

    api = wandb.Api()
    sweep = api.sweep(sweep_path)
    rows = []
    for i, r in enumerate(sweep.runs):
        s = r.summary._json_dict  # raw scalar dict; avoids lazy wandb.Table loads
        if s.get("k_0") is None or s.get("correct") is None:
            continue  # in-flight / crashed run
        rows.append(
            {
                "k_0": round(float(s["k_0"]), 4),
                "correct": float(s["correct"]),
                "false_positive": float(s["false_positive"]),
                "failed": float(s["failed"]),
                "k_thr": float(s.get("k_thr", np.nan)),
                "k_ss_low": float(s.get("k_ss_low", np.nan)),
                "k_ss_high": float(s.get("k_ss_high", np.nan)),
            }
        )
        if (i + 1) % 200 == 0:
            print(f"  pulled {i + 1} runs...", flush=True)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sweep",
        default="highdimensionaleconlab/spooky/odu8z3sx",
        help="wandb sweep path entity/project/sweep_id (growth_butterfly_grid)",
    )
    parser.add_argument(
        "--out", default=NAME, help="output subdir under .results/ (per-sweep)"
    )
    parser.add_argument(
        "--refresh", action="store_true", help="re-pull from wandb (ignore the cache)"
    )
    args = parser.parse_args()

    out_dir = ROOT / ".results" / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = out_dir / "basin_runs.csv"  # raw per-run rows (the slow wandb pull)

    if cache.exists() and not args.refresh:
        runs = pd.read_csv(cache)
        print(f"loaded {len(runs)} runs from cache {cache}")
    else:
        print(f"pulling runs from wandb sweep {args.sweep} ...")
        runs = pull_runs(args.sweep)
        runs.to_csv(cache, index=False)
        print(f"cached {len(runs)} runs -> {cache}")

    k_thr = (
        float(runs["k_thr"].dropna().iloc[0]) if runs["k_thr"].notna().any() else None
    )
    k_low = float(runs["k_ss_low"].dropna().iloc[0]) if k_thr is not None else None
    k_high = float(runs["k_ss_high"].dropna().iloc[0]) if k_thr is not None else None

    agg = (
        runs.groupby("k_0")[["correct", "false_positive", "failed"]].mean().sort_index()
    )
    counts = runs.groupby("k_0").size().reindex(agg.index)
    grid = agg.index.to_numpy()
    p_correct = agg["correct"].to_numpy()
    p_fp = agg["false_positive"].to_numpy()
    p_fail = agg["failed"].to_numpy()
    seeds = int(counts.median()) if len(counts) else 0
    print(
        f"k_0 points={len(grid)} seeds/point~{seeds} "
        f"max P(FP)={p_fp.max() if len(p_fp) else float('nan'):.3f}"
    )

    agg.assign(n_seeds=counts).to_csv(out_dir / "basin_fp.csv")

    # Stacked bars: the three mutually-exclusive outcomes sum to 1 in each k_0 slice
    # (correct at the bottom, then false positive, then failed on top).
    fig, ax = plt.subplots(figsize=(9, 5))
    width = float(np.median(np.diff(grid))) * 0.9 if len(grid) > 1 else 0.05
    ax.bar(grid, p_correct, width=width, color="C2", label="correct basin")
    ax.bar(
        grid,
        p_fp,
        width=width,
        bottom=p_correct,
        color="C3",
        label="false positive (wrong basin)",
    )
    ax.bar(
        grid,
        p_fail,
        width=width,
        bottom=p_correct + p_fp,
        color="C1",
        label="failed (no convergence)",
    )
    if k_thr is not None:
        ax.axvline(
            k_thr,
            color="k",
            linestyle="--",
            linewidth=1.3,
            label=f"kink k_thr={k_thr:.3f}",
        )
        for kk in (k_low, k_high):
            ax.axvline(kk, color="0.25", linestyle=":", linewidth=1.0)
    ax.set_xlabel("k_0")
    ax.set_ylabel("probability")
    ax.set_ylim(0.0, 1.0)
    ax.set_xlim(grid.min() - width, grid.max() + width)
    ax.legend(fontsize=8, loc="lower center", ncol=2, framealpha=0.9)
    ax.set_title(f"butterfly basin outcomes vs k_0 (~{seeds} seeds/point)")
    fig.tight_layout()
    fig.savefig(out_dir / "basin_fp.png", dpi=140)
    plt.close(fig)
    print(f"saved {out_dir / 'basin_fp.png'}")


if __name__ == "__main__":
    main()
