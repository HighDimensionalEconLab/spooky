from __future__ import annotations

import pathlib

import jsonargparse
import matplotlib.pyplot as plt
import pandas as pd

from replication.utilities import style, write_summary


def fig_stochastic(test_df, path):
    # Ensemble of stochastic test trajectories: capital and bonds over time (top),
    # and the absolute bond/capital Euler residuals along each trajectory (bottom,
    # log-scale, y-synced). There is no baseline policy here, so the model's own
    # optimality residuals stand in for the discrete relative policy error. Each
    # trajectory drawn translucently; x-axis is t throughout.
    df = test_df.assign(
        bond_res=test_df["euler_b"].abs(),
        cap_res=test_df["euler_k"].abs(),
    )
    paths = df.groupby(["seed", "trajectory"])
    alpha = 0.15
    style((10, 7))

    ax = plt.subplot(221)
    for _, g in paths:
        plt.plot(g["t"], g["k"], "black", alpha=alpha)
    plt.title(r"Capital paths: $\hat{k}(t)$")
    plt.subplot(222, sharex=ax)
    for _, g in paths:
        plt.plot(g["t"], g["b"], "b", alpha=alpha)
    plt.title(r"Bond paths: $\hat{b}(t)$")

    ax_res = plt.subplot(223, sharex=ax)
    for _, g in paths:
        plt.plot(g["t"], g["cap_res"], "gray", alpha=alpha)
    plt.yscale("log")
    plt.title(r"Abs. capital Euler residual")
    plt.xlabel(r"Time($t$)")
    plt.subplot(224, sharex=ax, sharey=ax_res)
    for _, g in paths:
        plt.plot(g["t"], g["bond_res"], "lightblue", alpha=alpha)
    plt.yscale("log")
    plt.title(r"Abs. bond Euler residual")
    plt.xlabel(r"Time($t$)")

    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def figures(output_dir: str = ".results"):
    plt.switch_backend("Agg")
    out = pathlib.Path(output_dir)
    # one figure per bond IC (debtor / neutral / creditor); skip any not generated
    for name in ("stochastic", "stochastic_neutral", "stochastic_creditor"):
        f = out / f"mv2020_rbc_continuous_{name}_test_df.parquet"
        if f.exists():
            fig_stochastic(
                pd.read_parquet(f), str(out / f"mv2020_rbc_continuous_{name}.pdf")
            )
    write_summary(out, "mv2020_rbc_continuous")
    print(f"wrote mv2020_rbc_continuous figures to {output_dir}/")


if __name__ == "__main__":
    jsonargparse.CLI(figures)
