from __future__ import annotations

import pathlib

import jsonargparse
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.legend_handler import HandlerTuple

from replication.utilities import QUANTILES, dedup_legend, style, write_summary

FAN = dict(facecolor="gray", alpha=0.5)
BLUE_FAN = dict(facecolor="b", alpha=0.25)

# Benchmark paths: thick, light, and dotted, drawn under the median so both stay
# visible where the approximation sits on top of it (same style as asset pricing).
# The blue variant keeps the capital/consumption color coding in shared panels.
BASELINE_KW = dict(color="0.6", linestyle="dotted", linewidth=2.4, zorder=1.8)
BLUE_BASELINE_KW = dict(
    color="cornflowerblue", linestyle="dotted", linewidth=2.4, zorder=1.8
)


def bands(test_df, cols):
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
        plt.plot(t, benchmark, label=bench_label, **BASELINE_KW)
    plt.fill_between(
        t, fan_low, fan_high, label="10th--90th percentiles", **(fan_kw or FAN)
    )
    if train_T is not None:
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
        benchmark=bar["k_baseline"].values,
        label=r"$\hat{k}(t)$: median",
        bench_label=r"$k(t)$",
    )
    dedup_legend(ax, prop={"size": plt.rcParams["font.size"]})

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

    ax3 = plt.subplot(223, sharex=ax)
    fan_panel(
        t,
        q["c"][0.5],
        q["c"][0.1],
        q["c"][0.9],
        train_T,
        r"Consumption: $\hat{c}(t)$",
        benchmark=bar["c_baseline"].values,
        label=r"$\hat{c}(t)$: median",
        bench_label=r"$c(t)$",
        line_color="b",
        fan_kw=BLUE_FAN,
    )
    dedup_legend(ax3, prop={"size": plt.rcParams["font.size"]})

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
    plt.savefig(path)
    plt.close()


# 1x2 overview: capital and consumption paths together on the left, both relative
# errors on the right; combined band+line legend keys (mirrors the sequential g0).
def fig_kc_overview(test_df, train_T, path):
    q, bar = bands(test_df, ["k", "c", "k_rel_error", "c_rel_error"])
    t = bar.index.values
    style()

    def series(ax, col, color, fan_kw):
        (line,) = ax.plot(t, q[col][0.5], color=color)
        band = ax.fill_between(t, q[col][0.1], q[col][0.9], **fan_kw)
        return (band, line)

    ax = plt.subplot(121)
    (bench_k,) = ax.plot(t, bar["k_baseline"].values, **BASELINE_KW)
    (bench_c,) = ax.plot(t, bar["c_baseline"].values, **BLUE_BASELINE_KW)
    hk = series(ax, "k", "black", FAN)
    hc = series(ax, "c", "b", BLUE_FAN)
    ax.set_title(r"Capital and Consumption: $\hat{k}(t)$, $\hat{c}(t)$")
    ax.set_xlabel(r"Time($t$)")
    ax.legend(
        [hk, bench_k, hc, bench_c],
        [r"$\hat{k}(t)$", r"$k(t)$", r"$\hat{c}(t)$", r"$c(t)$"],
        handler_map={tuple: HandlerTuple(ndivide=None)},
        fancybox=False,
        framealpha=1.0,
    )

    ax2 = plt.subplot(122, sharex=ax)
    hek = series(ax2, "k_rel_error", "black", FAN)
    hec = series(ax2, "c_rel_error", "b", BLUE_FAN)
    # Plain decimals: the default 1e-5 offset notation is easy to miss at the top.
    ax2.ticklabel_format(axis="y", style="plain")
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


def fig_generalization(test_df, path):
    # Two panels for the train-on-two / test-on-six generalization experiment, each line the
    # median over seeds for one test IC. Left: capital from each initial condition; the dotted
    # horizontals mark the two TRAIN ICs, so the band between them is the interpolation region
    # and outside it is extrapolation. Right: |relative policy error| on a log scale -- the two
    # extrapolation ICs (started outside the training range) are visibly worse.
    cat_color = {"train": "black", "between": "C0", "outside": "black"}
    train_ics = sorted(test_df.loc[test_df["category"] == "train", "k_0"].unique())
    style((11, 4.5))

    ax_k = plt.subplot(121)
    ax_k.axhspan(
        train_ics[0],
        train_ics[-1],
        color="0.92",
        zorder=0,
        label="interpolation region",
    )
    for k0, grp in test_df.groupby("k_0"):
        if grp["category"].iloc[0] != "outside":
            continue  # only the extrapolation ICs; the in-range ones clutter the point
        med = grp.groupby("t")["k"].median()
        ax_k.plot(
            med.index,
            med.values,
            color=cat_color[grp["category"].iloc[0]],
            label=r"$\hat{k}(t)$: two different initial conditions",
        )
        bench = grp.groupby("t")["k_baseline"].mean()
        ax_k.plot(
            bench.index,
            bench.values,
            label=r"$k(t)$",
            **BASELINE_KW,
        )
    for j, k_train in enumerate(train_ics):
        ax_k.axhline(
            k_train,
            color="0.5",
            linestyle=":",
            linewidth=1.0,
        )
    ax_k.set_xlabel(r"Time($t$)")
    ax_k.set_ylabel(r"$k_t$")
    ax_k.set_title("Capital by initial condition")
    dedup_legend(ax_k, prop={"size": plt.rcParams["font.size"]})

    ax_c = plt.subplot(122)
    for k0, grp in test_df.groupby("k_0"):
        if grp["category"].iloc[0] != "outside":
            continue
        med = grp.groupby("t")["c"].median()
        ax_c.plot(
            med.index,
            med.values,
            color="b",
            label=r"$\hat{c}(t)$: two different initial conditions",
        )
        bench = grp.groupby("t")["c_baseline"].mean()
        ax_c.plot(
            bench.index,
            bench.values,
            label=r"$c(t)$",
            **BLUE_BASELINE_KW,
        )
    ax_c.set_xlabel(r"Time($t$)")
    ax_c.set_title("Consumption by initial condition")
    dedup_legend(ax_c, prop={"size": plt.rcParams["font.size"]})

    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def figures(output_dir: str = ".results"):
    plt.switch_backend("Agg")
    out = pathlib.Path(output_dir)

    def path(name):
        return str(out / f"growth_recursive_{name}.pdf")

    for name in ("g0", "g_positive"):
        test = pd.read_parquet(out / f"growth_recursive_{name}_test_df.parquet")
        results = pd.read_parquet(out / f"growth_recursive_{name}_results.parquet")
        train_T = int(results["train_T"].iloc[0])
        fig_kc_overview(test, train_T, path(name))

    # Train-on-two / test-on-six generalization: interpolation vs extrapolation policy error.
    gen = out / "growth_recursive_generalization_test_df.parquet"
    if gen.exists():
        fig_generalization(pd.read_parquet(gen), path("generalization"))

    write_summary(out, "growth_recursive")
    print(f"wrote figures + growth_recursive_summary.json to {output_dir}/")


if __name__ == "__main__":
    jsonargparse.CLI(figures)
