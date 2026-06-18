import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # import the root-level solver modules

from common import make_movie, plot_static, save_results_json  # noqa: E402

from mv_red_2020_rbc import mv_red_2020_rbc  # noqa: E402

NAME = "mv_red_2020_rbc"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--movie", action="store_true")
    args = parser.parse_args()

    out_dir = ROOT / ".results" / NAME
    results, extras = mv_red_2020_rbc(record_trajectories=args.movie)
    save_results_json(results, out_dir)

    # Economic variables: k (dashed k_ss), b (dashed b_0), c, MPK (dashed MPK_ss).
    economic = [
        {"col": "k", "label": "k", "hline": results["k_ss"]},
        {"col": "b", "label": "b", "hline": results["b_0"]},
        {"col": "c", "label": "c", "hline": None},
        {"col": "mpk", "label": "MPK", "hline": results["mpk_ss"]},
    ]
    # Shocks as step functions (visited chain log-deviations; dashed 0 = anchor).
    shocks = [
        {"col": "z_A", "label": "z_A", "hline": 0.0, "steps": True},
        {"col": "z_R", "label": "z_R", "hline": 0.0, "steps": True},
        {"col": "z_p", "label": "z_p", "hline": 0.0, "steps": True},
    ]

    df = extras["summary_trajectories"]
    test = [("", None, df[df["label"] == "test"])]
    plot_static(test, economic, out_dir / "trajectories.png", title=NAME)
    plot_static(test, shocks, out_dir / "shocks.png", title=f"{NAME} shocks")

    if args.movie:
        groups = [("", None, extras["trajectories"])]
        make_movie(groups, economic + shocks, out_dir / "training.mp4")


if __name__ == "__main__":
    main()
