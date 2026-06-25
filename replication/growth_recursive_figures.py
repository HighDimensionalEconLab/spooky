from __future__ import annotations

import pathlib

import jsonargparse
import matplotlib.pyplot as plt
import pandas as pd

from replication.utilities import QUANTILES, dedup_legend, style, write_summary

FAN = dict(facecolor="gray", alpha=0.5)


def bands(test_df, cols):
    q = test_df.groupby("t")[cols].quantile(QUANTILES).unstack()
    return q, test_df.groupby("t")[["k_bar", "c_bar"]].mean()


def fan_panel(
    t,
    median,
    fan_low,
    fan_high,
    train_T,
    title,
    benchmark=None,
    label=None,
    bench_label=None,
):
    plt.plot(t, median, "black", label=label)
    if benchmark is not None:
        plt.plot(t, benchmark, "black", linestyle="dashed", label=bench_label)
    plt.fill_between(t, fan_low, fan_high, **FAN)
    plt.axvline(x=train_T, color="0.0", linestyle="dashed")
    plt.title(title)
    plt.xlabel(r"Time($t$)")


def fig_fan_kc(test_df, train_T, path):
    q, bar = bands(test_df, ["k", "c", "k_rel_error", "c_rel_error"])
    t = bar.index.values
    style((10, 9))

    ax = plt.subplot(221)
    fan_panel(
        t,
        q["k"][0.5],
        q["k"][0.1],
        q["k"][0.9],
        train_T,
        r"Capital: $\hat{k}(t)$",
        benchmark=bar["k_bar"].values,
        label=r"$\hat{k}(t)$",
        bench_label=r"$\bar{k}(t)$",
    )
    dedup_legend(ax, prop={"size": plt.rcParams["font.size"]})

    plt.subplot(222, sharex=ax)
    fan_panel(
        t,
        q["k_rel_error"][0.5],
        q["k_rel_error"][0.1],
        q["k_rel_error"][0.9],
        train_T,
        r"Relative errors: $\varepsilon_k(t)$",
    )

    ax3 = plt.subplot(223, sharex=ax)
    fan_panel(
        t,
        q["c"][0.5],
        q["c"][0.1],
        q["c"][0.9],
        train_T,
        r"Consumption: $\hat{c}(t)$",
        benchmark=bar["c_bar"].values,
        label=r"$\hat{c}(t)$",
        bench_label=r"$\bar{c}(t)$",
    )
    dedup_legend(ax3, prop={"size": plt.rcParams["font.size"]})

    plt.subplot(224, sharex=ax)
    fan_panel(
        t,
        q["c_rel_error"][0.5],
        q["c_rel_error"][0.1],
        q["c_rel_error"][0.9],
        train_T,
        r"Relative errors: $\varepsilon_c(t)$",
    )
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def fig_policy(policy_df, kappa_ss, path):
    # Steady states (fixed points) are where the policy crosses the 45-degree line.
    q = (
        policy_df.groupby("kappa")[["kappa_next_nn", "kappa_next_bar"]]
        .quantile(QUANTILES)
        .unstack()
    )
    kappa = q.index.values
    style((6, 5))
    ax = plt.gca()
    plt.plot(kappa, kappa, color="0.6", linestyle=":", label=r"$45^\circ$")
    plt.plot(
        kappa,
        q["kappa_next_bar"][0.5],
        "blue",
        linestyle="dashed",
        label=r"$\bar{\kappa}'(\kappa)$",
    )
    plt.plot(kappa, q["kappa_next_nn"][0.5], "black", label=r"$\hat{\kappa}'(\kappa)$")
    plt.fill_between(kappa, q["kappa_next_nn"][0.1], q["kappa_next_nn"][0.9], **FAN)
    for kss in kappa_ss:
        plt.axvline(kss, color="0.3", linestyle=":", linewidth=0.8)
    plt.xlabel(r"$\kappa$")
    plt.ylabel(r"$\kappa'$")
    plt.title(r"Policy: $\hat{\kappa}'(\kappa)$")
    dedup_legend(ax, prop={"size": plt.rcParams["font.size"]})
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def fig_butterfly_trajectories(test_df, results_df, path):
    # Capital k over time from each initial condition (the ICs sit on the t=0 axis).
    # Correct basin in grey, wrong basin in red; non-converged ICs are counted but not
    # plotted. The dashed lines are the two steady states k_ss*z(t), the dotted line the
    # kink k_thr*z(t) that splits the basins.
    k_low = float(results_df["k_ss_low"].iloc[0])
    k_high = float(results_df["k_ss_high"].iloc[0])
    k_thr = float(results_df["k_thr"].iloc[0])
    correct = test_df.groupby("k_0")["basin_correct"].first()
    wrong = test_df.groupby("k_0")["false_positive"].first()
    n_total = int(correct.size)
    n_correct, n_wrong = int(correct.sum()), int(wrong.sum())
    n_failed = n_total - n_correct - n_wrong
    z = test_df.groupby("t")["z"].first()
    style((7, 5))
    ax = plt.gca()
    for _, grp in test_df.groupby("k_0"):
        if grp["basin_correct"].iloc[0]:
            ax.plot(grp["t"], grp["k"], color="0.5", linewidth=0.8, alpha=0.6)
    for _, grp in test_df.groupby("k_0"):
        if grp["false_positive"].iloc[0]:  # converged to the wrong basin
            ax.plot(grp["t"], grp["k"], color="red", linewidth=1.3, alpha=0.95)
    ax.plot(z.index, k_low * z, color="k", linestyle="--", linewidth=0.9)
    ax.plot(z.index, k_high * z, color="k", linestyle="--", linewidth=0.9)
    ax.plot(z.index, k_thr * z, color="0.4", linestyle=":", linewidth=0.9)
    ax.set_xlabel(r"Time($t$)")
    ax.set_ylabel(r"$k_t$")
    ax.set_title(
        f"Capital trajectories by initial condition\n"
        f"({n_correct} correct, {n_wrong} wrong, {n_failed} did not converge "
        f"of {n_total})"
    )
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def fig_generalization(test_df, path):
    # Two panels for the train-on-two / test-on-six generalization experiment, each line the
    # median over seeds for one test IC. Left: capital from each initial condition; the dotted
    # horizontals mark the two TRAIN ICs, so the band between them is the interpolation region
    # and outside it is extrapolation. Right: |relative policy error| on a log scale -- the two
    # extrapolation ICs (started outside the training range) are visibly worse.
    cat_color = {"train": "black", "between": "C0", "outside": "C3"}
    train_ics = sorted(test_df.loc[test_df["category"] == "train", "k_0"].unique())
    style((11, 4.5))

    ax_k = plt.subplot(121)
    for k0, grp in test_df.groupby("k_0"):
        med = grp.groupby("t")["k"].median()
        ax_k.plot(
            med.index,
            med.values,
            color=cat_color[grp["category"].iloc[0]],
            label=grp["category"].iloc[0],
        )
    for j, k_train in enumerate(train_ics):
        ax_k.axhline(
            k_train,
            color="0.5",
            linestyle=":",
            linewidth=1.0,
            label="training $k_0$" if j == 0 else None,
        )
    ax_k.set_xlabel(r"Time($t$)")
    ax_k.set_ylabel(r"$k_t$")
    ax_k.set_title("Capital by initial condition")
    dedup_legend(ax_k, prop={"size": plt.rcParams["font.size"]})

    ax_e = plt.subplot(122)
    for k0, grp in test_df.groupby("k_0"):
        med = grp.groupby("t")["k_abs_rel_error"].median().clip(lower=1e-12)
        ax_e.plot(
            med.index,
            med.values,
            color=cat_color[grp["category"].iloc[0]],
            label=grp["category"].iloc[0],
        )
    ax_e.set_yscale("log")
    ax_e.set_xlabel(r"Time($t$)")
    ax_e.set_ylabel(r"$|\varepsilon_k(t)|$")
    ax_e.set_title("Relative policy error")
    dedup_legend(ax_e, prop={"size": plt.rcParams["font.size"]})

    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def figures(output_dir: str = ".results", butterfly: bool = False):
    plt.switch_backend("Agg")
    out = pathlib.Path(output_dir)

    def path(name):
        return str(out / f"growth_recursive_{name}.pdf")

    for name in ("g0", "g_positive"):
        test = pd.read_parquet(out / f"growth_recursive_{name}_test_df.parquet")
        policy = pd.read_parquet(out / f"growth_recursive_{name}_policy_df.parquet")
        results = pd.read_parquet(out / f"growth_recursive_{name}_results.parquet")
        train_T = int(results["train_T"].iloc[0])
        kappa_ss = [float(results["k_ss"].iloc[0])]
        fig_fan_kc(test, train_T, path(name))
        fig_policy(policy, kappa_ss, path(f"{name}_policy"))

    # Train-on-two / test-on-six generalization: interpolation vs extrapolation policy error.
    gen = out / "growth_recursive_generalization_test_df.parquet"
    if gen.exists():
        fig_generalization(pd.read_parquet(gen), path("generalization"))

    # Single-seed butterfly basin grids (Euler-only, no transversality trajectory). Off by
    # default; g0 is the dense grid, g_positive checks basin selection on a balanced-growth path.
    for bname in ("butterfly_g0", "butterfly_g_positive"):
        bf = out / f"growth_recursive_{bname}_test_df.parquet"
        if butterfly and bf.exists():
            results = pd.read_parquet(out / f"growth_recursive_{bname}_results.parquet")
            fig_butterfly_trajectories(
                pd.read_parquet(bf), results, path(f"{bname}_trajectories")
            )

    write_summary(out, "growth_recursive")
    print(f"wrote figures + growth_recursive_summary.json to {output_dir}/")


if __name__ == "__main__":
    jsonargparse.CLI(figures)
