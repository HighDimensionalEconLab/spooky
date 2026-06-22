from __future__ import annotations

import pathlib

import jsonargparse
import matplotlib.pyplot as plt
import pandas as pd

from replication.utilities import dedup_legend, style

CASES = [("creditor", "C0"), ("neutral", "C1"), ("debtor", "C2")]


def fig_stochastic(test_df, path):
    # Main-paper version (no MATLAB): ensemble of stochastic test trajectories --
    # capital and bonds over time (top), and the model's own absolute bond/capital
    # Euler residuals along each trajectory (bottom, log-scale, y-synced). Each
    # trajectory drawn translucently; x-axis is t throughout. Mirrors the continuous
    # figure.
    df = test_df.assign(
        bond_res=test_df["euler_bond"].abs(),
        cap_res=test_df["euler_cap"].abs(),
    )
    paths = df.groupby(["seed", "trajectory"])
    alpha = 0.15
    style((10, 7))

    ax = plt.subplot(221)
    for _, g in paths:
        plt.plot(g["t"], g["k"], "black", alpha=alpha)
    plt.title(r"Capital: $k_t$")
    plt.subplot(222, sharex=ax)
    for _, g in paths:
        plt.plot(g["t"], g["b"], "black", alpha=alpha)
    plt.title(r"Bonds: $b_t$")

    ax_res = plt.subplot(223, sharex=ax)
    for _, g in paths:
        plt.plot(g["t"], g["bond_res"], "C3", alpha=alpha)
    plt.yscale("log")
    plt.title(r"Abs. bond Euler residual")
    plt.xlabel(r"Time($t$)")
    plt.subplot(224, sharex=ax, sharey=ax_res)
    for _, g in paths:
        plt.plot(g["t"], g["cap_res"], "C3", alpha=alpha)
    plt.yscale("log")
    plt.title(r"Abs. capital Euler residual")
    plt.xlabel(r"Time($t$)")

    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def fig_stochastic_matlab(test_df, path):
    # Appendix version (MATLAB comparison), 3x2. Top row: at each t, the share of
    # inside-grid trajectories whose bond / capital Euler residual is smaller than the
    # MATLAB reference policy's (0.5 dashed = parity). Bottom two rows: the relative
    # policy error vs MATLAB as dots, partitioned by who is more Euler-accurate at the
    # point -- middle row = points where the NN wins (red; the discrepancy reflects
    # MATLAB's local inaccuracy), bottom row = points where MATLAB wins (gray; the
    # NN's). Every point falls in exactly one of the two bottom rows. Columns are
    # bond/lambda (left) and capital/q (right); the four error panes share a log y.
    ig = test_df[test_df["euler_bond_matlab"].notna()].assign(
        q_err=lambda d: ((d["q"] - d["q_matlab"]) / d["q_matlab"]).abs(),
        lam_err=lambda d: ((d["lam"] - d["lam_matlab"]) / d["lam_matlab"]).abs(),
        cap_better=lambda d: d["euler_cap"].abs() < d["euler_cap_matlab"].abs(),
        bond_better=lambda d: d["euler_bond"].abs() < d["euler_bond_matlab"].abs(),
    )
    share = ig.groupby("t")[["bond_better", "cap_better"]].mean()
    style((10, 11))

    ax = plt.subplot(321)
    plt.plot(share.index, share["bond_better"], "C0")
    plt.axhline(0.5, ls="--", color="0.6", lw=0.8)
    plt.ylim(0, 1)
    plt.title(r"Bond Euler: share NN more accurate")
    plt.subplot(322, sharex=ax)
    plt.plot(share.index, share["cap_better"], "C0")
    plt.axhline(0.5, ls="--", color="0.6", lw=0.8)
    plt.ylim(0, 1)
    plt.title(r"Capital Euler: share NN more accurate")

    def err_pane(idx, sub, err_col, color, title, share_ax, xlabel):
        a = plt.subplot(idx, sharex=ax, sharey=share_ax)
        plt.scatter(sub["t"], sub[err_col], s=5, c=color, alpha=0.25)
        plt.yscale("log")
        plt.title(title)
        if xlabel:
            plt.xlabel(r"Time($t$)")
        return a

    ax_e = err_pane(
        323,
        ig[ig["bond_better"]],
        "lam_err",
        "C3",
        r"$|\hat{\lambda}-\lambda^*|/|\lambda^*|$, NN lower bond Euler",
        None,
        False,
    )
    err_pane(
        324,
        ig[ig["cap_better"]],
        "q_err",
        "C3",
        r"$|\hat{q}-q^*|/|q^*|$, NN lower capital Euler",
        ax_e,
        False,
    )
    err_pane(
        325,
        ig[~ig["bond_better"]],
        "lam_err",
        "0.4",
        r"$|\hat{\lambda}-\lambda^*|/|\lambda^*|$, MATLAB lower bond Euler",
        ax_e,
        True,
    )
    err_pane(
        326,
        ig[~ig["cap_better"]],
        "q_err",
        "0.4",
        r"$|\hat{q}-q^*|/|q^*|$, MATLAB lower capital Euler",
        ax_e,
        True,
    )

    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def fig_deterministic(case_dfs, path):
    # Perfect-foresight transitions from three bond ICs, overlaid. Top: capital and
    # bonds. Bottom: the absolute Euler residual of the matching equation under each
    # path (capital equation below capital, bond equation below bonds), log-scale and
    # y-synced. x-axis is t throughout.
    style((10, 7))

    ax = plt.subplot(221)
    for (label, color), df in case_dfs:
        plt.plot(df["t"], df["k"], color=color, label=label)
    plt.title(r"Capital: $k_t$")
    plt.text(
        0.97,
        0.06,
        "all 3 ICs coincide (capital is bond-independent)",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8,
        color="0.3",
    )

    ax_b = plt.subplot(222, sharex=ax)
    for (label, color), df in case_dfs:
        plt.plot(df["t"], df["b"], color=color, label=label)
    plt.title(r"Bonds: $b_t$")
    dedup_legend(ax_b)

    ax_e = plt.subplot(223, sharex=ax)
    for (label, color), df in case_dfs:
        plt.plot(df["t"], df["euler_cap"].abs(), color=color, label=label)
    plt.yscale("log")
    plt.title(r"Abs. capital Euler residual")
    plt.xlabel(r"Time($t$)")
    plt.subplot(224, sharex=ax, sharey=ax_e)
    for (label, color), df in case_dfs:
        plt.plot(df["t"], df["euler_bond"].abs(), color=color, label=label)
    plt.yscale("log")
    plt.title(r"Abs. bond Euler residual")
    plt.xlabel(r"Time($t$)")

    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def figures(output_dir: str = ".results"):
    plt.switch_backend("Agg")
    out = pathlib.Path(output_dir)

    def load(name):
        return pd.read_parquet(out / f"mv2020_discrete_{name}_test_df.parquet")

    fig_stochastic(load("stochastic"), str(out / "mv2020_discrete_stochastic.pdf"))
    fig_stochastic_matlab(
        load("stochastic"), str(out / "mv2020_discrete_stochastic_matlab.pdf")
    )
    fig_deterministic(
        [((label, color), load(f"det_{label}")) for label, color in CASES],
        str(out / "mv2020_discrete_deterministic.pdf"),
    )
    print(f"wrote mv2020_discrete figures to {output_dir}/")


if __name__ == "__main__":
    jsonargparse.CLI(figures)
