from __future__ import annotations

import inspect
import pathlib

import jsonargparse
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import mv2020_rbc_discrete
from replication.utilities import dedup_legend, style, write_summary

CASES = [("creditor", "C0"), ("neutral", "C1"), ("debtor", "C2")]

# Structural defaults off the solver signature, for the composite-consumption panel.
SIG = inspect.signature(mv2020_rbc_discrete.mv2020_rbc_discrete).parameters
BETA, SIGMA, TAU = (SIG[name].default for name in ("beta", "sigma", "tau"))


def fig_stochastic(test_df, path):
    # Main-paper version (no MATLAB): ensemble of stochastic test trajectories --
    # capital and bonds over time (top), and the model's own absolute bond/capital
    # Euler residuals along each trajectory (bottom, log-scale, y-synced). Each
    # trajectory drawn translucently; x-axis is t throughout. Mirrors the continuous
    # figure.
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


def fig_stochastic_matlab(test_df, path):
    # Appendix version (MATLAB comparison), 2x2. Top row: at each t, the share of
    # inside-grid trajectories whose bond / capital Euler residual is smaller than the
    # MATLAB reference policy's (0.5 dashed = parity), capital (left) / bond (right).
    # Bottom row: the relative policy error vs MATLAB at each t -- median across
    # inside-grid points with a shaded 10th-90th percentile band, bond/lambda (left)
    # and capital/q (right), on a shared log y.
    ig = test_df[test_df["euler_b_matlab"].notna()].assign(
        q_err=lambda d: ((d["q"] - d["q_matlab"]) / d["q_matlab"]).abs(),
        lam_err=lambda d: ((d["lam"] - d["lam_matlab"]) / d["lam_matlab"]).abs(),
        cap_better=lambda d: d["euler_k"].abs() < d["euler_k_matlab"].abs(),
        bond_better=lambda d: d["euler_b"].abs() < d["euler_b_matlab"].abs(),
    )
    share = ig.groupby("t")[["bond_better", "cap_better"]].mean()
    style((10, 7))

    ax = plt.subplot(221)
    plt.plot(share.index, 100 * share["cap_better"], "C0")
    plt.axhline(50, ls="--", color="0.6", lw=0.8)
    plt.ylim(0, 100)
    plt.ylabel(r"\% of trajectories")
    plt.title(r"Capital Euler: NN more accurate than FiPIt")
    plt.subplot(222, sharex=ax)
    plt.plot(share.index, 100 * share["bond_better"], "C0")
    plt.axhline(50, ls="--", color="0.6", lw=0.8)
    plt.ylim(0, 100)
    plt.title(r"Bond Euler: NN more accurate than FiPIt")

    def quantile_pane(idx, err_col, sym, share_ax, line_color, fan_kw):
        q = ig.groupby("t")[err_col].quantile([0.1, 0.5, 0.9]).unstack()
        a = plt.subplot(idx, sharex=ax, sharey=share_ax)
        plt.plot(q.index, q[0.5], color=line_color, label=rf"${sym}$: median")
        plt.fill_between(
            q.index, q[0.1], q[0.9], label="10th--90th percentiles", **fan_kw
        )
        plt.yscale("log")
        plt.title(rf"Relative errors: ${sym}$ across trajectories")
        plt.xlabel(r"Time($t$)")
        dedup_legend(a, prop={"size": plt.rcParams["font.size"]})
        return a

    ax_e = quantile_pane(
        223,
        "lam_err",
        r"|\varepsilon_\lambda(t)|",
        None,
        "b",
        dict(facecolor="b", alpha=0.25),
    )
    quantile_pane(
        224,
        "q_err",
        r"|\varepsilon_q(t)|",
        ax_e,
        "black",
        dict(facecolor="gray", alpha=0.5),
    )

    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def fig_deterministic(case_dfs, path):
    # Perfect-foresight transitions from three bond ICs, overlaid. Columns 1-2:
    # capital and bonds (top) with the absolute Euler residual of the matching
    # equation below each (log-scale, y-synced). Column 3: the GHH composite
    # consumption c_tilde = (lam (1+tau))^(-1/sigma) -- exactly constant under
    # beta R = 1 -- with the cross-IC level gaps annotated against the annuity
    # formula (top), and its relative deviation from the path mean below
    # (log-scale). x-axis is t throughout.
    style((13, 7))

    ax = plt.subplot(231)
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

    ax_b = plt.subplot(232, sharex=ax)
    for (label, color), df in case_dfs:
        plt.plot(df["t"], df["b"], color=color, label=label)
    plt.title(r"Bonds: $b_t$")
    dedup_legend(ax_b)

    plt.subplot(233, sharex=ax)
    c_tilde, b0 = {}, {}
    for (label, color), df in case_dfs:
        c_tilde[label] = (df["lam"].to_numpy() * (1.0 + TAU)) ** (-1.0 / SIGMA)
        b0[label] = float(df["b"].iloc[0])
        plt.plot(df["t"], c_tilde[label], color=color, label=label)
    plt.title(r"Composite consumption: $\tilde c_t$")
    # Annotate the gap between adjacent IC levels against the annuity formula:
    # extra initial wealth is consumed as annuity interest, (1-beta) db_0 / (1+tau).
    t_end = float(case_dfs[0][1]["t"].max())
    for hi, lo in [("creditor", "neutral"), ("neutral", "debtor")]:
        y_hi, y_lo = c_tilde[hi][-1], c_tilde[lo][-1]
        plt.annotate(
            "",
            xy=(t_end, y_hi),
            xytext=(t_end, y_lo),
            arrowprops=dict(arrowstyle="<->", color="0.35", lw=0.9),
        )
        theory = (1.0 - BETA) * (b0[hi] - b0[lo]) / (1.0 + TAU)
        plt.text(
            t_end - 1.5,
            0.5 * (y_hi + y_lo),
            f"$\\Delta = {y_hi - y_lo:.3f}$\n"
            f"theory $(1-\\beta)\\Delta b_0/(1+\\tau) = {theory:.3f}$",
            ha="right",
            va="center",
            fontsize=8,
            color="0.3",
        )

    ax_e = plt.subplot(234, sharex=ax)
    for (label, color), df in case_dfs:
        plt.plot(df["t"], df["euler_k"].abs(), color=color, label=label)
    plt.yscale("log")
    plt.title(r"Abs. capital Euler residual")
    plt.xlabel(r"Time($t$)")
    plt.subplot(235, sharex=ax, sharey=ax_e)
    for (label, color), df in case_dfs:
        plt.plot(df["t"], df["euler_b"].abs(), color=color, label=label)
    plt.yscale("log")
    plt.title(r"Abs. bond Euler residual")
    plt.xlabel(r"Time($t$)")

    plt.subplot(236, sharex=ax)
    for (label, color), df in case_dfs:
        dev = np.abs((c_tilde[label] - c_tilde[label].mean()) / c_tilde[label].mean())
        plt.plot(df["t"], dev, color=color, label=label)
    plt.yscale("log")
    plt.title(
        r"Relative smoothing error: $|(\tilde c_t - \bar{\tilde c})/\bar{\tilde c}\,|$"
    )
    plt.xlabel(r"Time($t$)")

    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def figures(output_dir: str = ".results"):
    plt.switch_backend("Agg")
    out = pathlib.Path(output_dir)

    def load(name):
        return pd.read_parquet(out / f"mv2020_rbc_discrete_{name}_test_df.parquet")

    fig_stochastic(load("stochastic"), str(out / "mv2020_rbc_discrete_stochastic.pdf"))
    fig_stochastic_matlab(
        load("stochastic"), str(out / "mv2020_rbc_discrete_stochastic_matlab.pdf")
    )
    fig_deterministic(
        [((label, color), load(f"det_{label}")) for label, color in CASES],
        str(out / "mv2020_rbc_discrete_deterministic.pdf"),
    )
    write_summary(out, "mv2020_rbc_discrete")
    print(f"wrote figures + mv2020_rbc_discrete_summary.json to {output_dir}/")


if __name__ == "__main__":
    jsonargparse.CLI(figures)
