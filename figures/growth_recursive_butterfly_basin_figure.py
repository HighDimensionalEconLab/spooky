import argparse
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # import the root-level helpers

from common import save_results_json  # noqa: E402

NAME = "growth_recursive_butterfly_basin"


# Butterfly basin outcomes vs k_0, read entirely from the production wandb sweep
# `growth_butterfly_grid` (no local solving). That sweep is a grid over k_0 x seed;
# each run logged the three mutually-exclusive outcomes for one (k_0, seed):
# correct / false_positive (residual-accepted but wrong basin) / failed (no
# convergence after retries). Here we pull every run, aggregate the outcome
# probabilities per k_0, and plot them -- the false-positive curve spikes near the
# unstable kink k_thr (where the basin is genuinely delicate) and falls to ~0 in the
# basin interiors, while failures show where even retries do not converge. Filling
# the grid is parallelized across cluster agents; this figure just reads the result.
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sweep",
        default="highdimensionaleconlab/spooky/odu8z3sx",
        help="wandb sweep path entity/project/sweep_id (growth_butterfly_grid)",
    )
    args = parser.parse_args()

    import wandb

    api = wandb.Api()
    sweep = api.sweep(args.sweep)
    by_k0_correct = defaultdict(list)
    by_k0_fp = defaultdict(list)
    by_k0_fail = defaultdict(list)
    k_thr = k_low = k_high = None
    n_runs = 0
    for r in sweep.runs:
        s = r.summary
        if s.get("k_0") is None or s.get("correct") is None:
            continue  # in-flight / crashed run
        k0 = round(float(s["k_0"]), 4)
        by_k0_correct[k0].append(float(s["correct"]))
        by_k0_fp[k0].append(float(s["false_positive"]))
        by_k0_fail[k0].append(float(s["failed"]))
        if k_thr is None and s.get("k_thr") is not None:
            k_thr, k_low, k_high = (
                float(s["k_thr"]),
                float(s["k_ss_low"]),
                float(s["k_ss_high"]),
            )
        n_runs += 1

    grid = np.array(sorted(by_k0_correct))
    p_correct = np.array([np.mean(by_k0_correct[k]) for k in grid])
    p_fp = np.array([np.mean(by_k0_fp[k]) for k in grid])
    p_fail = np.array([np.mean(by_k0_fail[k]) for k in grid])
    counts = np.array([len(by_k0_correct[k]) for k in grid])
    print(
        f"sweep={args.sweep} runs={n_runs} k_0_points={len(grid)} "
        f"seeds/point~{int(np.median(counts)) if len(counts) else 0} "
        f"max P(FP)={p_fp.max() if len(p_fp) else float('nan'):.3f}"
    )

    out_dir = ROOT / ".results" / NAME
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savetxt(
        out_dir / "basin_fp.csv",
        np.column_stack([grid, p_correct, p_fp, p_fail, counts]),
        delimiter=",",
        header="k_0,p_correct,p_false_positive,p_failed,n_seeds",
        comments="",
    )
    save_results_json(
        {
            "sweep": args.sweep,
            "n_runs": n_runs,
            "k_thr": k_thr,
            "k_ss_low": k_low,
            "k_ss_high": k_high,
            "max_false_positive_rate": float(p_fp.max()) if len(p_fp) else None,
        },
        out_dir,
    )

    # Stacked bars: the three mutually-exclusive outcomes sum to 1 at each k_0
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
    ax.set_title(
        f"butterfly basin outcomes vs k_0 "
        f"(~{int(np.median(counts)) if len(counts) else 0} seeds/point)"
    )
    fig.tight_layout()
    fig.savefig(out_dir / "basin_fp.png", dpi=140)
    plt.close(fig)
    print(f"saved {out_dir / 'basin_fp.png'}")


if __name__ == "__main__":
    main()
