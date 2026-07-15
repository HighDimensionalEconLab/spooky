from __future__ import annotations

import pathlib

import jsonargparse
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.legend_handler import HandlerTuple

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
BLUE_FAN = dict(facecolor="b", alpha=0.25)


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
    line_color="black",
    fan_kw=None,
):
    plt.plot(t, median, color=line_color, label=label)
    if benchmark is not None:
        plt.plot(t, benchmark, "black", linestyle="dashed", label=bench_label)
    plt.fill_between(
        t, fan_low, fan_high, label="10th--90th percentiles", **(fan_kw or FAN)
    )
    plt.axvline(x=train_T, color="0.0", linestyle="dashed")
    plt.title(title)
    plt.xlabel(r"Time($t$)")


# Band-aware zoom pinned to the last periods of a level panel (median + benchmark +
# 10th/90th band); y-limits track band and benchmark so both stay in frame.
def end_zoom(ax, t, qcol, benchmark, x0, x1, line_color, fan_kw, rect=None):
    m = (t >= x0) & (t <= x1)
    axins = ax.inset_axes(rect or [0.68, 0.09, 0.28, 0.23])
    axins.plot(t[m], qcol[0.5].values[m], color=line_color)
    axins.plot(t[m], benchmark[m], "black", linestyle="dashed")
    axins.fill_between(t[m], qcol[0.1].values[m], qcol[0.9].values[m], **fan_kw)
    lo = min(qcol[0.1].values[m].min(), benchmark[m].min())
    hi = max(qcol[0.9].values[m].max(), benchmark[m].max())
    pad = 0.25 * (hi - lo)
    axins.set_xlim(x0, x1)
    axins.set_ylim(lo - pad, hi + pad)
    axins.tick_params(labelsize=8)
    axins.tick_params(axis="y", which="both", left=False, labelleft=False)
    ax.indicate_inset_zoom(axins, edgecolor="0.5", linestyle="--", linewidth=0.7)


# 1x2 overview for the baseline case: capital and consumption paths together on the
# left, both relative errors on the right; combined band+line legend keys.
def fig_kc_overview(
    test_df, train_T, path, end_zoom_window=(47, 49), end_zoom_rect=None
):
    q, bar = bands(test_df, ["k", "c", "k_rel_error", "c_rel_error"])
    t = bar.index.values
    style()

    def series(ax, col, color, fan_kw):
        (line,) = ax.plot(t, q[col][0.5], color=color)
        band = ax.fill_between(t, q[col][0.1], q[col][0.9], **fan_kw)
        return (band, line)

    ax = plt.subplot(121)
    (bench_k,) = ax.plot(t, bar["k_baseline"].values, "black", linestyle="dashed")
    (bench_c,) = ax.plot(t, bar["c_baseline"].values, "b", linestyle="dashed")
    hk = series(ax, "k", "black", FAN)
    hc = series(ax, "c", "b", BLUE_FAN)
    ax.axvline(x=train_T, color="0.0", linestyle="dashed")
    ax.set_title(r"Capital and Consumption: $k_\theta(t)$, $c_\theta(t)$")
    ax.set_xlabel(r"Time($t$)")
    ax.legend(
        [hk, bench_k, hc, bench_c],
        [r"$k_\theta(t)$", r"$k(t)$", r"$c_\theta(t)$", r"$c(t)$"],
        handler_map={tuple: HandlerTuple(ndivide=None)},
        fancybox=False,
        framealpha=1.0,
    )
    if end_zoom_window is not None:
        end_zoom(
            ax,
            t,
            q["k"],
            bar["k_baseline"].values,
            *end_zoom_window,
            line_color="black",
            fan_kw=FAN,
            rect=end_zoom_rect or [0.66, 0.52, 0.28, 0.24],
        )

    ax2 = plt.subplot(122, sharex=ax)
    hek = series(ax2, "k_rel_error", "black", FAN)
    hec = series(ax2, "c_rel_error", "b", BLUE_FAN)
    ax2.axvline(x=train_T, color="0.0", linestyle="dashed")
    ax2.set_title(r"Relative errors: $\varepsilon_k(t)$, $\varepsilon_c(t)$")
    ax2.set_xlabel(r"Time($t$)")
    ax2.legend(
        [hek, hec],
        [r"$\varepsilon_k(t)$", r"$\varepsilon_c(t)$"],
        handler_map={tuple: HandlerTuple(ndivide=None)},
        fancybox=False,
        framealpha=1.0,
    )
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def fig_fan_kc(
    test_df,
    train_T,
    path,
    inset_k=None,
    end_zoom_window=None,
    end_zoom_cols=("k", "c"),
    end_zoom_rect=None,
    levels_only=False,  # 1x2 (capital, consumption), no error panels
):
    q, bar = bands(test_df, ["k", "c", "k_rel_error", "c_rel_error"])
    t = bar.index.values
    style() if levels_only else style((10, 9))

    ax = plt.subplot(121 if levels_only else 221)
    fan_panel(
        t,
        q["k"][0.5],
        q["k"][0.1],
        q["k"][0.9],
        train_T,
        r"Capital: $k_\theta(t)$",
        benchmark=bar["k_baseline"].values,
        label=r"$k_\theta(t)$: median",
        bench_label=r"$k(t)$",
    )
    dedup_legend(ax, prop={"size": plt.rcParams["font.size"]})

    if not levels_only:
        ax2 = plt.subplot(222, sharex=ax)
        fan_panel(
            t,
            q["k_rel_error"][0.5],
            q["k_rel_error"][0.1],
            q["k_rel_error"][0.9],
            train_T,
            r"Relative errors: $\varepsilon_k(t)$",
            label=r"$\varepsilon_k(t)$: median",
        )
        dedup_legend(ax2, prop={"size": plt.rcParams["font.size"]})

    ax3 = plt.subplot(122 if levels_only else 223, sharex=ax)
    fan_panel(
        t,
        q["c"][0.5],
        q["c"][0.1],
        q["c"][0.9],
        train_T,
        r"Consumption: $c_\theta(t)$",
        benchmark=bar["c_baseline"].values,
        label=r"$c_\theta(t)$: median",
        bench_label=r"$c(t)$",
        line_color="b",
        fan_kw=BLUE_FAN,
    )
    dedup_legend(ax3, prop={"size": plt.rcParams["font.size"]})

    if not levels_only:
        ax4 = plt.subplot(224, sharex=ax)
        fan_panel(
            t,
            q["c_rel_error"][0.5],
            q["c_rel_error"][0.1],
            q["c_rel_error"][0.9],
            train_T,
            r"Relative errors: $\varepsilon_c(t)$",
            label=r"$\varepsilon_c(t)$: median",
            line_color="b",
            fan_kw=BLUE_FAN,
        )
        dedup_legend(ax4, prop={"size": plt.rcParams["font.size"]})

    plt.tight_layout()
    if end_zoom_window is not None:
        if "k" in end_zoom_cols:
            end_zoom(
                ax,
                t,
                q["k"],
                bar["k_baseline"].values,
                *end_zoom_window,
                line_color="black",
                fan_kw=FAN,
                rect=end_zoom_rect,
            )
        if "c" in end_zoom_cols:
            end_zoom(
                ax3,
                t,
                q["c"],
                bar["c_baseline"].values,
                *end_zoom_window,
                line_color="b",
                fan_kw=BLUE_FAN,
            )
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


# Ensemble medians + bands for the two sparse training grids (the contiguous-grid
# results are omitted). Capital row in black/gray, consumption row in blue/lightblue;
# combined band+line legend keys as in the asset-pricing grids figure. g0 is kept in
# the signature so the driver call stays stable.
def fig_grids(g0, grid_1, grid_2, train_T, path):
    cols = ["k", "c", "k_rel_error", "c_rel_error"]
    q1, bar = bands(grid_1, cols)
    q2, _ = bands(grid_2, cols)
    t = bar.index.values
    style((10, 9))

    def panel(ax, col, colors, sym, title, benchmark=None, bench_label=None):
        handles, names = [], []
        if benchmark is not None:
            (bench,) = ax.plot(t, benchmark, "black", linestyle="dashed")
            handles.append(bench)
            names.append(bench_label)
        for qi, color, name in zip((q1, q2), colors, ("Grid 1", "Grid 2")):
            (line,) = ax.plot(t, qi[col][0.5], color=color)
            band = ax.fill_between(
                t, qi[col][0.1], qi[col][0.9], facecolor=color, alpha=0.35
            )
            handles.append((band, line))
            names.append(rf"${sym}$: {name}")
        ax.axvline(x=train_T, color="0.0", linestyle="dashed")
        ax.set_title(title)
        ax.set_xlabel(r"Time($t$)")
        ax.legend(
            handles,
            names,
            handler_map={tuple: HandlerTuple(ndivide=None)},
            fancybox=False,
            framealpha=1.0,
        )

    ax = plt.subplot(221)
    panel(
        ax,
        "k",
        ("gray", "black"),
        r"k_\theta(t)",
        r"Capital: $k_\theta(t)$",
        benchmark=bar["k_baseline"].values,
        bench_label=r"$k(t)$",
    )
    ax2 = plt.subplot(222, sharex=ax)
    panel(
        ax2,
        "k_rel_error",
        ("gray", "black"),
        r"\varepsilon_k(t)",
        r"Relative errors: $\varepsilon_k(t)$",
    )
    ax3 = plt.subplot(223, sharex=ax)
    panel(
        ax3,
        "c",
        ("lightblue", "blue"),
        r"c_\theta(t)",
        r"Consumption: $c_\theta(t)$",
        benchmark=bar["c_baseline"].values,
        bench_label=r"$c(t)$",
    )
    ax4 = plt.subplot(224, sharex=ax)
    panel(
        ax4,
        "c_rel_error",
        ("lightblue", "blue"),
        r"\varepsilon_c(t)",
        r"Relative errors: $\varepsilon_c(t)$",
    )
    plt.tight_layout()
    # End-of-horizon zoom on capital: the steady state is flat there, so the two
    # grids' bands are visible at this scale (placed mid-bottom, clear of the legend).
    x0, x1 = 46, 50
    m = (t >= x0) & (t <= x1)
    axins = ax.inset_axes([0.26, 0.16, 0.26, 0.24])
    axins.plot(t[m], bar["k_baseline"].values[m], "black", linestyle="dashed")
    for qi, color in ((q1, "gray"), (q2, "black")):
        axins.plot(t[m], qi["k"][0.5].values[m], color=color)
        axins.fill_between(
            t[m],
            qi["k"][0.1].values[m],
            qi["k"][0.9].values[m],
            facecolor=color,
            alpha=0.35,
        )
    lo = min(
        q1["k"][0.1].values[m].min(),
        q2["k"][0.1].values[m].min(),
        bar["k_baseline"].values[m].min(),
    )
    hi = max(
        q1["k"][0.9].values[m].max(),
        q2["k"][0.9].values[m].max(),
        bar["k_baseline"].values[m].max(),
    )
    pad = 0.25 * (hi - lo)
    axins.set_xlim(x0, x1)
    axins.set_ylim(lo - pad, hi + pad)
    axins.tick_params(labelsize=8)
    axins.tick_params(axis="y", which="both", left=False, labelleft=False)
    ax.indicate_inset_zoom(axins, edgecolor="0.5", linestyle="--", linewidth=0.7)
    plt.savefig(path)
    plt.close()


def fig_butterfly_trajectories(test_df, results_df, path, report_failures=True):
    # Capital (left) and consumption (right) over time from each initial condition
    # (the ICs sit on the t=0 axis). Each IC is one of three outcomes: correct basin
    # (grey), converged to the wrong basin (red), or did not converge (a basin
    # failure) -- the last is not plotted, only counted. With report_failures=False
    # (the g=0 case, where every IC converges) the title omits the counts. The dashed
    # lines are the two steady-state paths x_ss*z(t) (flat for g=0, growing for g>0);
    # the dotted basin-threshold path exists only for capital.
    k_low = float(results_df["kappa_ss_low"].iloc[0])
    k_high = float(results_df["kappa_ss_high"].iloc[0])
    k_thr = float(results_df["kappa_thr"].iloc[0])
    c_low = float(results_df["c_tilde_ss_low"].iloc[0])
    c_high = float(results_df["c_tilde_ss_high"].iloc[0])
    correct = test_df.groupby("k_0")["basin_correct"].first()
    wrong = test_df.groupby("k_0")["false_positive"].first()
    n_total = int(correct.size)
    n_correct, n_wrong = int(correct.sum()), int(wrong.sum())
    n_failed = n_total - n_correct - n_wrong
    z = test_df.groupby("t")["z"].first()
    style()
    ax_k = plt.subplot(121)
    ax_c = plt.subplot(122, sharex=ax_k)
    for col, ax, color in (("k", ax_k, "0.5"), ("c", ax_c, "b")):
        for _, grp in test_df.groupby("k_0"):
            if grp["basin_correct"].iloc[0]:
                ax.plot(
                    grp["t"],
                    grp[col],
                    color=color,
                    linewidth=0.8,
                    alpha=0.6,
                    label=rf"${col}_\theta(t)$",
                )
        for _, grp in test_df.groupby("k_0"):
            if grp["false_positive"].iloc[0]:  # converged to the wrong basin
                ax.plot(
                    grp["t"],
                    grp[col],
                    color="red",
                    linewidth=1.3,
                    alpha=0.95,
                    label=rf"${col}_\theta(t)$: wrong basin",
                )
    # Subscript 1 = higher steady state (dashed), 2 = lower (dotted).
    ax_k.plot(
        z.index,
        k_high * z,
        color="k",
        linestyle="--",
        linewidth=0.9,
        label=r"$k_1^*$",
    )
    ax_k.plot(
        z.index,
        k_low * z,
        color="k",
        linestyle=":",
        linewidth=0.9,
        label=r"$k_2^*$",
    )
    ax_k.plot(z.index, k_thr * z, color="0.4", linestyle=":", linewidth=0.9)
    train_T = int(results_df["train_T"].iloc[0])
    ax_k.axvline(x=train_T, color="0.0", linestyle="dashed")
    ax_c.axvline(x=train_T, color="0.0", linestyle="dashed")
    ax_c.plot(
        z.index,
        c_high * z,
        color="k",
        linestyle="--",
        linewidth=0.9,
        label=r"$c_1^*$",
    )
    ax_c.plot(
        z.index,
        c_low * z,
        color="k",
        linestyle=":",
        linewidth=0.9,
        label=r"$c_2^*$",
    )
    ax_k.set_xlabel(r"Time($t$)")
    ax_k.set_title(r"Capital paths: $k_\theta(t)$")
    ax_c.set_xlabel(r"Time($t$)")
    ax_c.set_title(r"Consumption paths: $c_\theta(t)$")
    dedup_legend(ax_k, prop={"size": plt.rcParams["font.size"]})
    dedup_legend(ax_c, prop={"size": plt.rcParams["font.size"]})
    if report_failures:
        plt.suptitle(
            f"Trajectories by initial condition "
            f"({n_correct} correct, {n_wrong} wrong, {n_failed} did not converge "
            f"of {n_total})"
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
    fig_kc_overview(g0, T, path("g0"))

    grid_1, _, _ = load("g0_grid_1")
    grid_2, _, _ = load("g0_grid_2")
    fig_grids(g0, grid_1, grid_2, T, path("g0_grids"))

    t9, _, T9 = load("g0_t_max_9")
    fig_fan_kc(
        t9,
        T9,
        path("g0_t_max_9"),
        end_zoom_window=(16, 20),
        end_zoom_cols=("k",),
        end_zoom_rect=[0.66, 0.4, 0.28, 0.24],
        levels_only=True,
    )
    t14, _, T14 = load("g0_t_max_14")
    fig_fan_kc(
        t14,
        T14,
        path("g0_t_max_14"),
        end_zoom_window=(21, 25),
        end_zoom_cols=("k",),
        end_zoom_rect=[0.66, 0.4, 0.28, 0.24],
        levels_only=True,
    )

    sk, _, Tsk = load("g0_small_k_0")
    fig_fan_kc(sk, Tsk, path("g0_small_k_0"))

    if (out / "growth_sequential_g_positive_results.parquet").exists():
        gp, gp_results, Tp = load("g_positive")
        fig_kc_overview(gp, Tp, path("g_positive"), end_zoom_window=None)
        fig_g_histogram(gp_results, path("g_histogram"))
        fig_g_pp_error(gp_results, path("g_pp_error"))

    lin, _, Tl = load("g_positive_linear_scaling")
    # growing paths occupy the upper right, so the zoom inset moves to the
    # lower right (below the consumption curve)
    fig_kc_overview(
        lin,
        Tl,
        path("g_positive_linear_scaling"),
        end_zoom_window=(46, 50),
        end_zoom_rect=[0.68, 0.09, 0.28, 0.23],
    )

    # single-seed butterfly: capital trajectories from each IC (wrong basin in red,
    # non-converged ICs omitted). g=0 always converges, so its title is just
    # correct/total; g>0 also reports the wrong and non-converged counts.
    for name, report_failures in (("butterfly_g0", False),):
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
