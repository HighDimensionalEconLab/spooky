from __future__ import annotations

import json
import pathlib
import shutil

import jsonargparse
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mpl_toolkits.axes_grid1.inset_locator import mark_inset, zoomed_inset_axes
from scipy.stats import gaussian_kde

QUANTILES = [0.1, 0.5, 0.9]


def enable_compilation_cache(path=".jax_cache"):
    # Must run before the first jax compilation; low thresholds force caching of
    # our sub-second compiles, which the defaults skip.
    import jax

    jax.config.update("jax_compilation_cache_dir", path)
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", 0)


def ensemble(func, n_seeds, start_seed=0, options=None):
    options = options or {}
    parser = jsonargparse.ArgumentParser(exit_on_error=False)
    parser.add_function_arguments(func)

    rows = []
    frames: dict[str, list[pd.DataFrame]] = {}
    hyperparameters = None
    for seed in range(start_seed, start_seed + n_seeds):
        cfg = parser.parse_object({**options, "seed": seed})
        results, extra = func(**parser.instantiate_classes(cfg).as_dict())
        rows.append({**results, "seed": seed})
        # Required of every solver (collect_json depends on the saved file); identical
        # across seeds (the runtime-folded settings), so the first suffices.
        if hyperparameters is None:
            hyperparameters = extra.pop("hyperparameters")
        for key, value in extra.items():
            if isinstance(value, pd.DataFrame):
                frames.setdefault(key, []).append(value.assign(seed=seed))

    results_df = pd.DataFrame(rows)
    frames_df = {key: pd.concat(dfs, ignore_index=True) for key, dfs in frames.items()}
    return results_df, frames_df, hyperparameters


def summary_stats(series, collapse_tol=None):
    stats = {
        "median": float(series.median()),
        "mean": float(series.mean()),
        "std": float(series.std()),
        "q10": float(series.quantile(0.1)),
        "q90": float(series.quantile(0.9)),
    }
    if collapse_tol is not None:
        # Collapse to a single value when the series is constant up to numerical
        # noise (std at/below ~sqrt(machine eps), scaled by magnitude) or
        # degenerate (NaN std, e.g. an all-NaN column). The median is the
        # representative value. `not (std > tol)` also catches the NaN case.
        std, median = stats["std"], stats["median"]
        if not (std > collapse_tol * max(1.0, abs(median))):
            return median
    return stats


def save_experiment(
    name,
    results_df,
    frames,
    output_dir,
    meta,
    prefix="asset_pricing_sequential",
    hyperparameters=None,
):
    out = pathlib.Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{prefix}_{name}"
    results_df.to_parquet(out / f"{stem}_results.parquet")
    for key, df in frames.items():
        df.to_parquet(out / f"{stem}_{key}.parquet")
    if hyperparameters is not None:
        (out / f"{stem}_hyperparameters.json").write_text(
            json.dumps(hyperparameters, indent=2)
        )

    numeric = results_df.select_dtypes("number").drop(columns=["seed"], errors="ignore")
    # Threshold for collapsing a constant column to a scalar: ~sqrt(machine eps)
    # for the precision the ensemble was run in (float32 noise is far coarser).
    eps = np.finfo(np.float64 if meta.get("use_float64", True) else np.float32).eps
    collapse_tol = float(np.sqrt(eps))
    col_stats = {
        col: summary_stats(results_df[col], collapse_tol) for col in numeric.columns
    }
    header = {
        "experiment": name,
        **meta,
        "n_accepted": int(results_df["solution_accepted"].sum()),
        "frac_accepted": float(results_df["solution_accepted"].mean()),
    }
    # Full distributions first, then the collapsed constant scalars at the end.
    expanded = {k: v for k, v in col_stats.items() if isinstance(v, dict)}
    collapsed = {k: v for k, v in col_stats.items() if not isinstance(v, dict)}
    scalars = {**header, **expanded, **collapsed}
    (out / f"{stem}.json").write_text(json.dumps(scalars, indent=2))


def write_summary(output_dir, prefix):
    out = pathlib.Path(output_dir)
    summary = {}
    for jf in sorted(out.glob(f"{prefix}_*.json")):
        if jf.name.endswith("_summary.json") or jf.name.endswith(
            "_hyperparameters.json"
        ):
            continue
        d = json.loads(jf.read_text())
        # Only this prefix's own experiments: a variant model sharing the prefix as a
        # stem (e.g. mv2020_rbc_discrete_tvc_*) reuses experiment names and would
        # silently overwrite entries here.
        if jf.name != f"{prefix}_{d['experiment']}.json":
            continue
        summary[d["experiment"]] = d
    (out / f"{prefix}_summary.json").write_text(json.dumps(summary, indent=2))


def style(figsize=(10, 4.5), fontsize=12, ticksize=14):
    plt.rcParams.update(
        {
            "text.usetex": shutil.which("latex") is not None,
            "font.family": "serif",
            # Use an ASCII hyphen for minus signs: some serif fonts lack the
            # U+2212 glyph, which otherwise drops minus signs from tick labels.
            "axes.unicode_minus": False,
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


def fig_g_histogram(results_df, path):
    w = results_df["rescale_weight"]
    g = float(results_df["g"].iloc[0])
    style()
    shares, _, _ = plt.hist(
        np.expm1(w),
        weights=np.ones(len(w)) / len(w),
        alpha=0.75,
        label=r"$\hat{g}$: histogram",
    )
    # axvline rather than vlines: its legend handle keeps the color/style
    # (ymax is in axes fraction, so the marker stays below the top).
    plt.axvline(g, ymax=0.8, color="red", linestyle="dashed", label=r"True $g$")
    # Adaptive top: a fixed cap clips the modal bin when seeds concentrate
    # (e.g. growth_sequential g_positive puts 60% of seeds in one bin).
    plt.ylim([0.0, max(0.5, 1.15 * float(shares.max()))])
    plt.legend()
    # Fewer x ticks: the default packs 7-digit labels tight enough to collide
    # with the y-axis "0.0" at the corner.
    plt.locator_params(axis="x", nbins=5)
    plt.title(r"$g$ approximation: $\hat{g}$")
    plt.xlabel(r"$\hat{g} = e^\phi - 1$")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def fig_g_pp_error(results_df, path):
    g = float(results_df["g"].iloc[0])
    g_hat = np.expm1(results_df["rescale_weight"].to_numpy())
    diff = g_hat - g
    pad = 0.15 * (diff.max() - diff.min())
    xs = np.linspace(diff.min() - pad, diff.max() + pad, 300)
    style()
    plt.plot(
        xs,
        gaussian_kde(diff)(xs),
        "C0",
        linewidth=1.8,
        label=r"$\hat{g} - g$: density",
    )
    plt.axvline(0.0, color="red", linestyle="dashed", label="Zero error")
    plt.legend()
    plt.title(r"$g$ approximation: error density, $\hat{g} - g$")
    plt.xlabel(r"$\hat{g} - g$")
    plt.ylabel("Density")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()
