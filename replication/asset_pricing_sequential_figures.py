from __future__ import annotations

import json
import pathlib
import shutil

import jsonargparse
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mpl_toolkits.axes_grid1.inset_locator import mark_inset, zoomed_inset_axes

QUANTILES = [0.1, 0.5, 0.9]
PRICE_TITLE = r"Prices: $\hat{p}(t)$"
ERROR_TITLE = r"Relative errors: $\varepsilon_p(t)$"


def style(figsize=(10, 4.5), fontsize=12, ticksize=14):
    # Matches the paper's plot_params (LaTeX serif if a TeX install is available).
    plt.rcParams.update(
        {
            "text.usetex": shutil.which("latex") is not None,
            "font.family": "serif",
            "figure.figsize": figsize,
            "figure.dpi": 80,
            "figure.edgecolor": "k",
            "font.size": fontsize,
            "axes.labelsize": fontsize,
            "axes.titlesize": fontsize,
            "xtick.labelsize": ticksize,
            "ytick.labelsize": ticksize,
        }
    )


def bands(test_df, cols):
    # Per-t [q10, q50, q90] across seeds for each column, plus the fundamental p_f.
    q = test_df.groupby("t")[cols].quantile(QUANTILES).unstack()
    return q, test_df.groupby("t")["p_f"].mean()


def dedup_legend(ax, **kw):
    handles, labels = ax.get_legend_handles_labels()
    by = dict(zip(labels, handles))
    ax.legend(by.values(), by.keys(), **kw)


def zoom_inset(ax, x0, x1, center, lines, width_frac, bbox):
    ave = 0.5 * (center.loc[x0] + center.loc[x1])
    w = width_frac * ave
    axins = zoomed_inset_axes(
        ax, 4, loc="upper center", bbox_to_anchor=bbox, bbox_transform=ax.transAxes
    )
    for series, kw in lines:
        axins.plot(series, **kw)
    axins.set_xlim(x0, x1)
    axins.set_ylim(ave - w, ave + w)
    axins.xaxis.tick_top()
    axins.tick_params(
        axis="x", which="both", bottom=False, top=False, labelbottom=False
    )
    axins.tick_params(axis="y", labelsize=8)
    mark_inset(ax, axins, loc1=1, loc2=3, linewidth=0.7, ls="--", ec="0.5")


def fig_single_run(test_df, train_T, path):
    # One seed: NN price vs fundamental and the relative error (g0 figure).
    df = test_df[test_df["seed"] == 0]
    p_t, p_f, err = df["p_t"], df["p_f"], df["p_rel_error"]
    style()
    ax = plt.subplot(121)
    plt.plot(p_f.values, "black", linestyle="dashed", label=r"$p_f(t)$")
    plt.plot(p_t.values, "black", label=r"$\hat{p}(t)$")
    plt.axvline(x=train_T, color="0.0", linestyle="dashed")
    plt.ylim([0.9 * min(p_f.min(), p_t.min()), 1.1 * max(p_f.max(), p_t.max())])
    dedup_legend(ax, prop={"size": plt.rcParams["font.size"]})
    plt.title(PRICE_TITLE)
    plt.xlabel(r"Time($t$)")
    plt.subplot(122, sharex=ax)
    plt.plot(df["t"].values, err.values, "black")
    plt.axvline(x=train_T, color="0.0", linestyle="dashed")
    plt.title(ERROR_TITLE)
    plt.xlabel(r"Time($t$)")
    plt.tight_layout()
    p_f_t = p_f.reset_index(drop=True)
    zoom_inset(
        ax,
        train_T + 13,
        train_T + 18,
        p_f_t,
        [
            (p_f_t, dict(color="black", linestyle="dashed")),
            (p_t.reset_index(drop=True), dict(color="black")),
        ],
        width_frac=0.007,
        bbox=(0.5, 0.7, -0.3, 0.3),
    )
    plt.savefig(path)
    plt.close()


def fig_fan(
    test_df,
    train_T,
    path,
    price_title=PRICE_TITLE,
    error_title=ERROR_TITLE,
    inset=None,
    decomp_beta=None,
):
    # Ensemble median + 10/90 fan for prices and relative errors. With decomp_beta
    # also draws the bubble-removed estimate p_hat - zeta * beta^{-t} (t_max_9).
    cols = ["p_t", "p_rel_error"]
    if decomp_beta is not None:
        test_df = test_df.copy()
        zeta0 = (
            (test_df["p_t"] - test_df["p_f"])
            .groupby(test_df["seed"])
            .transform("first")
        )
        test_df["p_hat_f"] = test_df["p_t"] - zeta0 * (decomp_beta ** (-test_df["t"]))
        cols = ["p_t", "p_rel_error", "p_hat_f"]
    q, p_f = bands(test_df, cols)
    t = p_f.index.values
    fan = (
        dict(facecolor="black", alpha=0.15)
        if decomp_beta
        else dict(facecolor="gray", alpha=0.5)
    )

    style()
    ax = plt.subplot(121)
    plt.plot(t, q["p_t"][0.5], "black", label=r"$\hat{p}(t)$")
    plt.plot(t, p_f.values, "black", linestyle="dashed", label=r"$p_f(t)$")
    plt.fill_between(t, q["p_t"][0.1], q["p_t"][0.9], **fan)
    if decomp_beta is not None:
        plt.fill_between(
            t, q["p_hat_f"][0.1], q["p_hat_f"][0.9], facecolor="blue", alpha=0.15
        )
        plt.plot(
            t, q["p_hat_f"][0.5], "blue", label=r"$\hat{p}(t)-\hat{\zeta}\beta^{-t}$"
        )
    plt.axvline(x=train_T, color="0.0", linestyle="dashed")
    mid = q["p_t"][0.5]
    plt.ylim([0.9 * np.minimum(p_f, mid).min(), 1.1 * np.maximum(p_f, mid).max()])
    dedup_legend(ax, prop={"size": plt.rcParams["font.size"]})
    plt.title(price_title)
    plt.xlabel(r"Time($t$)")
    plt.subplot(122, sharex=ax)
    plt.plot(t, q["p_rel_error"][0.5], "black")
    plt.fill_between(
        t, q["p_rel_error"][0.1], q["p_rel_error"][0.9], facecolor="gray", alpha=0.5
    )
    plt.axvline(x=train_T, color="0.0", linestyle="dashed")
    plt.title(error_title)
    plt.xlabel(r"Time($t$)")
    plt.tight_layout()
    if inset is not None:  # added after tight_layout (insets are not tight_layout-safe)
        zoom_inset(
            ax,
            inset[0],
            inset[1],
            p_f,
            [
                (mid, dict(color="black")),
                (p_f, dict(color="black", linestyle="dashed")),
            ],
            width_frac=0.02,
            bbox=(0.5, 0.7, -0.3, -0.3),
        )
    plt.savefig(path)
    plt.close()


def fig_grids(g0, grid_1, grid_2, train_T, path):
    # Sparse-grid comparison: single runs (top) and ensembles (bottom).
    r0, r1, r2 = (df[df["seed"] == 0] for df in (g0, grid_1, grid_2))
    p_f = r0["p_f"].values
    style((10, 9))
    ax = plt.subplot(221)
    plt.plot(p_f, "black", linestyle="dashed", label=r"$p_f(t)$")
    plt.plot(r0["p_t"].values, "black", label=r"$\hat{p}(t)$: Contiguous")
    plt.plot(
        r1["p_t"].values,
        "lightblue",
        label=r"$\hat{p}(t)$: $\mathcal{X}_{train}$(Grid 1)",
    )
    plt.plot(
        r2["p_t"].values,
        "blue",
        label=r"$\hat{p}(t)$: $\mathcal{X}_{train}$(Grid 2)",
    )
    plt.axvline(x=train_T, color="0.0", linestyle="dashed")
    plt.title(PRICE_TITLE)
    plt.xlabel(r"Time($t$)")
    dedup_legend(ax, loc="lower left", fancybox=False, framealpha=1.0)

    ax2 = plt.subplot(222, sharex=ax)
    t = r0["t"].values
    plt.plot(
        t, r0["p_rel_error"].values, "black", label=r"$\varepsilon_p(t)$: Contiguous"
    )
    plt.plot(
        t,
        r1["p_rel_error"].values,
        "lightblue",
        label=r"$\varepsilon_p(t)$: Grid 1",
    )
    plt.plot(t, r2["p_rel_error"].values, "blue", label=r"$\varepsilon_p(t)$: Grid 2")
    plt.axvline(x=train_T, color="0.0", linestyle="dashed")
    plt.title(ERROR_TITLE)
    plt.xlabel(r"Time($t$)")
    dedup_legend(ax2, fancybox=False, framealpha=1.0)

    q0, _ = bands(g0, ["p_t", "p_rel_error"])
    q2, _ = bands(grid_2, ["p_t", "p_rel_error"])
    plt.subplot(223, sharex=ax)
    plt.plot(p_f, "black", linestyle="dashed", label=r"$p_f(t)$")
    plt.plot(t, q0["p_t"][0.5], "black", label=r"$\hat{p}(t)$: Contiguous")
    plt.fill_between(t, q0["p_t"][0.1], q0["p_t"][0.9], facecolor="black", alpha=0.15)
    plt.plot(t, q2["p_t"][0.5], "blue", label=r"$\hat{p}(t)$: Grid 2")
    plt.fill_between(t, q2["p_t"][0.1], q2["p_t"][0.9], facecolor="blue", alpha=0.15)
    plt.axvline(x=train_T, color="0.0", linestyle="dashed")
    plt.title(PRICE_TITLE)
    plt.xlabel(r"Time($t$)")

    plt.subplot(224, sharex=ax)
    plt.plot(
        t, q0["p_rel_error"][0.5], "black", label=r"$\varepsilon_p(t)$: Contiguous"
    )
    plt.fill_between(
        t, q0["p_rel_error"][0.1], q0["p_rel_error"][0.9], facecolor="black", alpha=0.15
    )
    plt.plot(t, q2["p_rel_error"][0.5], "blue", label=r"$\varepsilon_p(t)$: Grid 2")
    plt.fill_between(
        t, q2["p_rel_error"][0.1], q2["p_rel_error"][0.9], facecolor="blue", alpha=0.15
    )
    plt.axvline(x=train_T, color="0.0", linestyle="dashed")
    plt.title(ERROR_TITLE)
    plt.xlabel(r"Time($t$)")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def fig_g_histogram(results_df, path):
    # Distribution of the learned growth rate g_hat = exp(rescale_weight) - 1.
    w = results_df["rescale_weight"]
    g = float(results_df["g"].iloc[0])
    style()
    plt.hist(np.exp(w) - 1, weights=w, alpha=0.75)
    plt.vlines(g, ymin=0.0, ymax=0.4, colors="red", linestyles="dashed")
    plt.ylim([0.0, 0.5])
    plt.title(r"$g$ approximation: $\hat{g}$")
    plt.xlabel(r"$\hat{g}$")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def fan_panel(t, q, p_f, train_T, title, prices):
    # One ensemble panel: prices (median, fundamental, fan) or relative-error fan.
    col = "p_t" if prices else "p_rel_error"
    plt.plot(t, q[col][0.5], "black", label=r"$\hat{p}(t)$" if prices else None)
    if prices:
        plt.plot(t, p_f.values, "black", linestyle="dashed", label=r"$p_f(t)$")
    plt.fill_between(t, q[col][0.1], q[col][0.9], facecolor="gray", alpha=0.5)
    plt.axvline(x=train_T, color="0.0", linestyle="dashed")
    if prices:
        mid = q["p_t"][0.5]
        plt.ylim([0.9 * np.minimum(p_f, mid).min(), 1.1 * np.maximum(p_f, mid).max()])
    plt.title(title)
    plt.xlabel(r"Time($t$)")


def fig_combined(g0, train_T0, gp, train_Tp, path):
    # The main paper figure: 2x2 ensemble. Top row g=-0.1 (steady state), bottom
    # row g=0.02 (BGP); prices (left) and relative errors (right), median + 10/90.
    q0, p_f0 = bands(g0, ["p_t", "p_rel_error"])
    qp, p_fp = bands(gp, ["p_t", "p_rel_error"])
    t0, tp = p_f0.index.values, p_fp.index.values
    style((10, 9))
    ax = plt.subplot(221)
    fan_panel(t0, q0, p_f0, train_T0, r"Prices: $\hat{p}(t)$, $g=-0.1$", prices=True)
    dedup_legend(ax, prop={"size": plt.rcParams["font.size"]})
    plt.subplot(222, sharex=ax)
    fan_panel(
        t0,
        q0,
        p_f0,
        train_T0,
        r"Relative errors: $\varepsilon_p(t)$, $g=-0.1$",
        prices=False,
    )
    ax3 = plt.subplot(223)
    fan_panel(tp, qp, p_fp, train_Tp, r"Prices: $\hat{p}(t)$, $g=0.02$", prices=True)
    dedup_legend(ax3, prop={"size": plt.rcParams["font.size"]})
    plt.subplot(224, sharex=ax3)
    fan_panel(
        tp,
        qp,
        p_fp,
        train_Tp,
        r"Relative errors: $\varepsilon_p(t)$, $g=0.02$",
        prices=False,
    )
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def write_summary(out):
    # Combine the per-experiment JSONs into one paper-summary JSON.
    summary = {}
    for jf in sorted(out.glob("asset_pricing_sequential_*.json")):
        if jf.name == "asset_pricing_sequential_summary.json":
            continue
        d = json.loads(jf.read_text())
        summary[d["experiment"]] = d
    (out / "asset_pricing_sequential_summary.json").write_text(
        json.dumps(summary, indent=2)
    )


def figures(output_dir: str = ".results"):
    plt.switch_backend("Agg")
    out = pathlib.Path(output_dir)

    def load(name):
        test = pd.read_parquet(out / f"asset_pricing_sequential_{name}_test_df.parquet")
        results = pd.read_parquet(
            out / f"asset_pricing_sequential_{name}_results.parquet"
        )
        return test, results, int(results["train_T"].iloc[0])

    def path(name):
        return str(out / f"asset_pricing_sequential_{name}.pdf")

    g0, _, T = load("g0")
    fig_single_run(g0, T, path("g0"))

    grid_1, _, _ = load("g0_grid_1")
    grid_2, _, _ = load("g0_grid_2")
    fig_grids(g0, grid_1, grid_2, T, path("g0_grids"))

    t9, _, T9 = load("g0_t_max_9")
    fig_fan(t9, T9, path("g0_t_max_9"), decomp_beta=0.9)
    t14, _, T14 = load("g0_t_max_14")
    fig_fan(t14, T14, path("g0_t_max_14"))

    gp, gp_results, Tp = load("g_positive")
    fig_fan(
        gp,
        Tp,
        path("g_positive"),
        price_title=r"Price: $\hat{p}(t)$",
        error_title=r"Relative error: $\varepsilon_p(t)$",
        inset=(24, 29),
    )
    fig_g_histogram(gp_results, path("g_histogram"))

    fig_combined(g0, T, gp, Tp, path("combined"))  # main paper figure

    lin, _, Tl = load("g_positive_linear_scaling")
    fig_fan(
        lin,
        Tl,
        path("g_positive_linear_scaling"),
        price_title=r"Price: $\hat{p}(t)$",
        error_title=r"Relative error: $\varepsilon_p(t)$",
    )

    write_summary(out)
    print(f"wrote figures + asset_pricing_sequential_summary.json to {output_dir}/")


if __name__ == "__main__":
    jsonargparse.CLI(figures)
