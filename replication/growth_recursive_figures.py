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


def figures(output_dir: str = ".results"):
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

    write_summary(out, "growth_recursive")
    print(f"wrote figures + growth_recursive_summary.json to {output_dir}/")


if __name__ == "__main__":
    jsonargparse.CLI(figures)
