from __future__ import annotations

import pathlib

import jsonargparse
import matplotlib.pyplot as plt
import pandas as pd

from replication.utilities import (
    QUANTILES,
    dedup_legend,
    fig_g_histogram,
    fig_g_pp_error,
    style,
    write_summary,
    zoom_inset,
)

FAN = dict(facecolor="gray", alpha=0.5)


def bands(test_df, cols):
    # Deterministic baseline, so the per-t mean recovers the value.
    q = test_df.groupby("t")[cols].quantile(QUANTILES).unstack()
    return q, test_df.groupby("t")[["k_baseline", "c_baseline"]].mean()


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


def fig_fan_kc(test_df, train_T, path, inset_k=None):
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
        benchmark=bar["k_baseline"].values,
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
        benchmark=bar["c_baseline"].values,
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
    if inset_k is not None:
        kbar = bar["k_baseline"]
        zoom_inset(
            ax,
            inset_k[0],
            inset_k[1],
            kbar,
            [
                (q["k"][0.5], dict(color="black")),
                (kbar, dict(color="black", linestyle="dashed")),
            ],
            width_frac=0.03,
            bbox=(0.5, 0.7, -0.35, -0.3),
        )
    plt.savefig(path)
    plt.close()


def fig_grids(g0, grid_1, grid_2, train_T, path):
    r0, r1, r2 = (df[df["seed"] == 0] for df in (g0, grid_1, grid_2))
    k_bar = r0["k_baseline"].values
    t = r0["t"].values
    style((10, 9))

    ax = plt.subplot(221)
    plt.plot(k_bar, "black", linestyle="dashed", label=r"$\bar{k}(t)$")
    plt.plot(r0["k"].values, "black", label=r"$\hat{k}(t)$: Contiguous")
    plt.plot(r1["k"].values, "lightblue", label=r"$\hat{k}(t)$: Grid 1")
    plt.plot(r2["k"].values, "blue", label=r"$\hat{k}(t)$: Grid 2")
    plt.axvline(x=train_T, color="0.0", linestyle="dashed")
    plt.title(r"Capital: $\hat{k}(t)$")
    plt.xlabel(r"Time($t$)")
    dedup_legend(ax, loc="lower right", fancybox=False, framealpha=1.0)

    ax2 = plt.subplot(222, sharex=ax)
    plt.plot(
        t, r0["k_rel_error"].values, "black", label=r"$\varepsilon_k(t)$: Contiguous"
    )
    plt.plot(
        t, r1["k_rel_error"].values, "lightblue", label=r"$\varepsilon_k(t)$: Grid 1"
    )
    plt.plot(t, r2["k_rel_error"].values, "blue", label=r"$\varepsilon_k(t)$: Grid 2")
    plt.axvline(x=train_T, color="0.0", linestyle="dashed")
    plt.title(r"Relative errors: $\varepsilon_k(t)$")
    plt.xlabel(r"Time($t$)")
    dedup_legend(ax2, fancybox=False, framealpha=1.0)

    q0, _ = bands(g0, ["k", "k_rel_error"])
    q2, _ = bands(grid_2, ["k", "k_rel_error"])
    plt.subplot(223, sharex=ax)
    plt.plot(k_bar, "black", linestyle="dashed", label=r"$\bar{k}(t)$")
    plt.plot(t, q0["k"][0.5], "black", label=r"$\hat{k}(t)$: Contiguous")
    plt.fill_between(t, q0["k"][0.1], q0["k"][0.9], facecolor="black", alpha=0.15)
    plt.plot(t, q2["k"][0.5], "blue", label=r"$\hat{k}(t)$: Grid 2")
    plt.fill_between(t, q2["k"][0.1], q2["k"][0.9], facecolor="blue", alpha=0.15)
    plt.axvline(x=train_T, color="0.0", linestyle="dashed")
    plt.title(r"Capital: $\hat{k}(t)$")
    plt.xlabel(r"Time($t$)")

    plt.subplot(224, sharex=ax)
    plt.plot(
        t, q0["k_rel_error"][0.5], "black", label=r"$\varepsilon_k(t)$: Contiguous"
    )
    plt.fill_between(
        t, q0["k_rel_error"][0.1], q0["k_rel_error"][0.9], facecolor="black", alpha=0.15
    )
    plt.plot(t, q2["k_rel_error"][0.5], "blue", label=r"$\varepsilon_k(t)$: Grid 2")
    plt.fill_between(
        t, q2["k_rel_error"][0.1], q2["k_rel_error"][0.9], facecolor="blue", alpha=0.15
    )
    plt.axvline(x=train_T, color="0.0", linestyle="dashed")
    plt.title(r"Relative errors: $\varepsilon_k(t)$")
    plt.xlabel(r"Time($t$)")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def fig_butterfly_trajectories(test_df, results_df, path, report_failures=True):
    # Capital k over time from each initial condition (the ICs sit on the t=0 axis).
    # Each IC is one of three outcomes: correct basin (grey), converged to the wrong
    # basin (red), or did not converge (a basin failure) -- the last is not plotted,
    # only counted. With report_failures=False (the g=0 case, where every IC
    # converges) the title just reports correct/total. The dashed lines are the two
    # steady-state paths k_ss*z(t) (flat for g=0, growing for g>0).
    k_low = float(results_df["kappa_ss_low"].iloc[0])
    k_high = float(results_df["kappa_ss_high"].iloc[0])
    k_thr = float(results_df["kappa_thr"].iloc[0])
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
    if report_failures:
        ax.set_title(
            f"Capital trajectories by initial condition\n"
            f"({n_correct} correct, {n_wrong} wrong, {n_failed} did not converge "
            f"of {n_total})"
        )
    else:
        ax.set_title(
            f"Capital trajectories by initial condition "
            f"({n_correct}/{n_total} in correct basin)"
        )
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def figures(output_dir: str = ".results"):
    plt.switch_backend("Agg")
    out = pathlib.Path(output_dir)

    def load(name):
        test = pd.read_parquet(out / f"growth_sequential_{name}_test_df.parquet")
        results = pd.read_parquet(out / f"growth_sequential_{name}_results.parquet")
        return test, results, int(results["train_T"].iloc[0])

    def path(name):
        return str(out / f"growth_sequential_{name}.pdf")

    g0, _, T = load("g0")
    fig_fan_kc(g0, T, path("g0"))

    grid_1, _, _ = load("g0_grid_1")
    grid_2, _, _ = load("g0_grid_2")
    fig_grids(g0, grid_1, grid_2, T, path("g0_grids"))

    t9, _, T9 = load("g0_t_max_9")
    fig_fan_kc(t9, T9, path("g0_t_max_9"))
    t14, _, T14 = load("g0_t_max_14")
    fig_fan_kc(t14, T14, path("g0_t_max_14"))

    sk, _, Tsk = load("g0_small_k_0")
    fig_fan_kc(sk, Tsk, path("g0_small_k_0"))

    if (out / "growth_sequential_g_positive_results.parquet").exists():
        gp, gp_results, Tp = load("g_positive")
        fig_fan_kc(gp, Tp, path("g_positive"), inset_k=(24, 29))
        fig_g_histogram(gp_results, path("g_histogram"))
        fig_g_pp_error(gp_results, path("g_pp_error"))

    lin, _, Tl = load("g_positive_linear_scaling")
    fig_fan_kc(lin, Tl, path("g_positive_linear_scaling"))

    # single-seed butterfly: capital trajectories from each IC (wrong basin in red,
    # non-converged ICs omitted). g=0 always converges, so its title is just
    # correct/total; g>0 also reports the wrong and non-converged counts.
    for name, report_failures in (
        ("butterfly_g0", False),
        ("butterfly_g_positive", True),
    ):
        tf = out / f"growth_sequential_{name}_test_df.parquet"
        if tf.exists():
            results = pd.read_parquet(out / f"growth_sequential_{name}_results.parquet")
            fig_butterfly_trajectories(
                pd.read_parquet(tf),
                results,
                path(f"{name}_trajectories"),
                report_failures=report_failures,
            )

    write_summary(out, "growth_sequential")
    print(f"wrote figures + growth_sequential_summary.json to {output_dir}/")


if __name__ == "__main__":
    jsonargparse.CLI(figures)
