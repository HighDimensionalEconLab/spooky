from __future__ import annotations

import pathlib

import jsonargparse
import matplotlib.pyplot as plt
import numpy as np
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

PRICE_TITLE = r"Prices: $p_\theta(t)$"
ERROR_TITLE = r"Relative errors: $\varepsilon_p(t)$"

# Closed-form baseline: thick, light, and dotted, drawn under the median so both
# stay visible where the approximation sits on top of it.
BASELINE_KW = dict(color="0.6", linestyle="dotted", linewidth=2.4, zorder=1.8)


def bands(test_df, cols):
    q = test_df.groupby("t")[cols].quantile(QUANTILES).unstack()
    return q, test_df.groupby("t")["p_f"].mean()


def fig_single_run(test_df, train_T, path):
    df = test_df[test_df["seed"] == 0]
    p_t, p_f, err = df["p_t"], df["p_f"], df["p_rel_error"]
    style()
    ax = plt.subplot(121)
    plt.plot(p_t.values, "black", label=r"$p_\theta(t)$")
    plt.plot(p_f.values, label=r"$p_f(t)$", **BASELINE_KW)
    plt.axvline(x=train_T, color="0.0", linestyle="dashed")
    plt.ylim([0.9 * min(p_f.min(), p_t.min()), 1.1 * max(p_f.max(), p_t.max())])
    dedup_legend(ax, prop={"size": plt.rcParams["font.size"]})
    plt.title(PRICE_TITLE)
    plt.xlabel(r"Time($t$)")
    ax2 = plt.subplot(122, sharex=ax)
    plt.plot(df["t"].values, err.values, "black", label=r"$\varepsilon_p(t)$")
    plt.axvline(x=train_T, color="0.0", linestyle="dashed")
    dedup_legend(ax2, prop={"size": plt.rcParams["font.size"]})
    plt.title(ERROR_TITLE)
    plt.xlabel(r"Time($t$)")
    plt.tight_layout()
    # Line-only zoom (single seed, no band); styled like band_zoom's insets.
    x0, x1 = train_T + 13, train_T + 18
    t = df["t"].values
    win = (t >= x0) & (t <= x1)
    axins = ax.inset_axes([0.7, 0.09, 0.26, 0.2])
    axins.plot(t[win], p_t.values[win], "black")
    axins.plot(t[win], p_f.values[win], **BASELINE_KW)
    lo = min(p_t.values[win].min(), p_f.values[win].min())
    hi = max(p_t.values[win].max(), p_f.values[win].max())
    pad = 0.25 * (hi - lo)
    axins.set_xlim(x0, x1)
    axins.set_ylim(lo - pad, hi + pad)
    axins.tick_params(labelsize=8)
    axins.tick_params(axis="y", which="both", left=False, labelleft=False)
    ax.indicate_inset_zoom(axins, edgecolor="0.5", linestyle="--", linewidth=0.7)
    plt.savefig(path)
    plt.close()


def fig_fan(
    test_df,
    train_T,
    path,
    price_title=PRICE_TITLE,
    error_title=ERROR_TITLE,
    inset=None,
    inset_bbox=(0.5, 0.7, -0.3, -0.3),
    band_inset=None,  # (x0, x1) -> band-aware zoom (band_zoom) instead of zoom_inset
    band_inset_rect=None,
    decomp_beta=None,
):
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
    plt.plot(t, q["p_t"][0.5], "black", label=r"$p_\theta(t)$: median")
    plt.plot(t, p_f.values, label=r"$p_f(t)$", **BASELINE_KW)
    plt.fill_between(
        t, q["p_t"][0.1], q["p_t"][0.9], label="10th--90th percentiles", **fan
    )
    if decomp_beta is not None:
        plt.fill_between(
            t, q["p_hat_f"][0.1], q["p_hat_f"][0.9], facecolor="blue", alpha=0.15
        )
        plt.plot(
            t, q["p_hat_f"][0.5], "blue", label=r"$p_\theta(t)-\hat{\zeta}\beta^{-t}$"
        )
    plt.axvline(x=train_T, color="0.0", linestyle="dashed")
    mid = q["p_t"][0.5]
    plt.ylim([0.9 * np.minimum(p_f, mid).min(), 1.1 * np.maximum(p_f, mid).max()])
    dedup_legend(ax, prop={"size": plt.rcParams["font.size"]})
    plt.title(price_title)
    plt.xlabel(r"Time($t$)")
    ax2 = plt.subplot(122, sharex=ax)
    plt.plot(t, q["p_rel_error"][0.5], "black", label=r"$\varepsilon_p(t)$: median")
    plt.fill_between(
        t,
        q["p_rel_error"][0.1],
        q["p_rel_error"][0.9],
        facecolor="gray",
        alpha=0.5,
        label="10th--90th percentiles",
    )
    plt.axvline(x=train_T, color="0.0", linestyle="dashed")
    dedup_legend(ax2, prop={"size": plt.rcParams["font.size"]})
    plt.title(error_title)
    plt.xlabel(r"Time($t$)")
    plt.tight_layout()
    if inset is not None:
        zoom_inset(
            ax,
            inset[0],
            inset[1],
            p_f,
            [
                (mid, dict(color="black")),
                (p_f, BASELINE_KW),
            ],
            width_frac=0.02,
            bbox=inset_bbox,
        )
    if band_inset is not None:
        band_zoom(
            ax,
            q,
            p_f,
            band_inset[0],
            band_inset[1],
            rect=band_inset_rect,
            train_T=train_T,
        )
    plt.savefig(path)
    plt.close()


# Ensemble medians + bands, Contiguous vs the two sparse training grids.
def fig_grids(g0, grid_1, grid_2, train_T, path):
    q0, p_f = bands(g0, ["p_t", "p_rel_error"])
    q1, _ = bands(grid_1, ["p_t", "p_rel_error"])
    q2, _ = bands(grid_2, ["p_t", "p_rel_error"])
    t = p_f.index.values
    style()
    grids = [(q0, "black", 0.15), (q1, "cornflowerblue", 0.2), (q2, "blue", 0.15)]
    grid_names = ["Contiguous", "Grid 1", "Grid 2"]

    # Combined legend keys (band patch + median line per grid): one entry stands for
    # the whole ensemble, so neither "median" nor separate band entries are needed.
    def ensemble_panel(col):
        handles = []
        for qi, color, alpha in grids:
            (line,) = plt.plot(t, qi[col][0.5], color)
            band = plt.fill_between(
                t, qi[col][0.1], qi[col][0.9], facecolor=color, alpha=alpha
            )
            handles.append((band, line))
        plt.axvline(x=train_T, color="0.0", linestyle="dashed")
        plt.xlabel(r"Time($t$)")
        return handles

    ax = plt.subplot(121)
    (pf_line,) = plt.plot(t, p_f.values, **BASELINE_KW)
    handles = ensemble_panel("p_t")
    plt.title(PRICE_TITLE)
    ax.legend(
        [pf_line] + handles,
        [r"$p_f(t)$"] + [rf"$p_\theta(t)$: {name}" for name in grid_names],
        handler_map={tuple: HandlerTuple(ndivide=None)},
        loc="lower right",
        fancybox=False,
        framealpha=1.0,
    )

    ax2 = plt.subplot(122, sharex=ax)
    handles = ensemble_panel("p_rel_error")
    plt.title(ERROR_TITLE)
    ax2.legend(
        handles,
        [rf"$\varepsilon_p(t)$: {name}" for name in grid_names],
        handler_map={tuple: HandlerTuple(ndivide=None)},
        fancybox=False,
        framealpha=1.0,
    )
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def fan_panel(t, q, p_f, train_T, title, prices):
    col = "p_t" if prices else "p_rel_error"
    plt.plot(
        t,
        q[col][0.5],
        "black",
        label=r"$p_\theta(t)$: median" if prices else r"$\varepsilon_p(t)$: median",
    )
    if prices:
        plt.plot(t, p_f.values, label=r"$p_f(t)$", **BASELINE_KW)
    plt.fill_between(
        t,
        q[col][0.1],
        q[col][0.9],
        facecolor="gray",
        alpha=0.5,
        label="10th--90th percentiles",
    )
    plt.axvline(x=train_T, color="0.0", linestyle="dashed")
    if prices:
        mid = q["p_t"][0.5]
        plt.ylim([0.9 * np.minimum(p_f, mid).min(), 1.1 * np.maximum(p_f, mid).max()])
    plt.title(title)
    plt.xlabel(r"Time($t$)")


# Band-aware zoom for the price fan panels: unlike zoom_inset, the y-limits track the
# 10th/90th quantiles so the (very tight) ensemble band is actually visible.
def band_zoom(ax, q, p_f, x0, x1, rect, train_T=None):
    axins = ax.inset_axes(rect)
    lo, hi = q["p_t"][0.1].loc[x0:x1], q["p_t"][0.9].loc[x0:x1]
    t = lo.index.values
    axins.plot(t, q["p_t"][0.5].loc[x0:x1], "black")
    axins.plot(t, p_f.loc[x0:x1], **BASELINE_KW)
    axins.fill_between(t, lo, hi, facecolor="gray", alpha=0.5)
    if train_T is not None:
        axins.axvline(x=train_T, color="0.0", linestyle="dashed")
    pad = 0.25 * (hi.max() - lo.min())
    axins.set_xlim(x0, x1)
    axins.set_ylim(lo.min() - pad, hi.max() + pad)
    axins.tick_params(labelsize=8)
    axins.tick_params(axis="y", which="both", left=False, labelleft=False)
    ax.indicate_inset_zoom(axins, edgecolor="0.5", linestyle="--", linewidth=0.7)


def fig_combined(g0, train_T0, gp, train_Tp, path):
    q0, p_f0 = bands(g0, ["p_t", "p_rel_error"])
    qp, p_fp = bands(gp, ["p_t", "p_rel_error"])
    t0, tp = p_f0.index.values, p_fp.index.values
    style((10, 9))
    ax = plt.subplot(221)
    fan_panel(t0, q0, p_f0, train_T0, r"Prices: $p_\theta(t)$, $g=-0.1$", prices=True)
    dedup_legend(ax, prop={"size": plt.rcParams["font.size"]})
    band_zoom(ax, q0, p_f0, 40, 43, rect=[0.63, 0.1, 0.32, 0.26])
    ax2 = plt.subplot(222, sharex=ax)
    fan_panel(
        t0,
        q0,
        p_f0,
        train_T0,
        r"Relative errors: $\varepsilon_p(t)$, $g=-0.1$",
        prices=False,
    )
    dedup_legend(ax2, prop={"size": plt.rcParams["font.size"]})
    ax3 = plt.subplot(223)
    fan_panel(tp, qp, p_fp, train_Tp, r"Prices: $p_\theta(t)$, $g=0.02$", prices=True)
    dedup_legend(ax3, prop={"size": plt.rcParams["font.size"]})
    # No zoom inset here: for g=0.02 the ensemble band (~6e-4 of the price level) is two
    # orders of magnitude thinner than the growth per period, so no window makes it
    # visible in levels — the relative-error panel carries the dispersion instead.
    ax4 = plt.subplot(224, sharex=ax3)
    fan_panel(
        tp,
        qp,
        p_fp,
        train_Tp,
        r"Relative errors: $\varepsilon_p(t)$, $g=0.02$",
        prices=False,
    )
    dedup_legend(ax4, prop={"size": plt.rcParams["font.size"]})
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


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
    fig_fan(
        t14,
        T14,
        path("g0_t_max_14"),
        band_inset=(13, 15),
        band_inset_rect=[0.68, 0.09, 0.28, 0.23],
    )

    gp, gp_results, Tp = load("g_positive")
    fig_fan(
        gp,
        Tp,
        path("g_positive"),
        price_title=r"Price: $p_\theta(t)$",
        error_title=r"Relative error: $\varepsilon_p(t)$",
    )
    fig_g_histogram(gp_results, path("g_histogram"))
    fig_g_pp_error(gp_results, path("g_pp_error"))

    fig_combined(g0, T, gp, Tp, path("combined"))

    lin, _, Tl = load("g_positive_linear_scaling")
    fig_fan(
        lin,
        Tl,
        path("g_positive_linear_scaling"),
        price_title=r"Price: $p_\theta(t)$",
        error_title=r"Relative error: $\varepsilon_p(t)$",
    )

    write_summary(out, "asset_pricing_sequential")
    print(f"wrote figures + asset_pricing_sequential_summary.json to {output_dir}/")


if __name__ == "__main__":
    jsonargparse.CLI(figures)
