from __future__ import annotations

import datetime
import json
import math
import os
import pathlib
import platform
import subprocess

import jsonargparse
import pandas as pd

from growth_baseline import SHOOTING_EULER_SSQ
from replication.utilities import QUANTILES

# Collect every number embedded in the paper into a single authoritative JSON,
# .results/all_results.json (the successor of the paper's tex_parameter_map.csv).
# Selection and rounding to copy/paste form happen HERE and only here: the paper must
# never post-process these values, and a number missing from this file is added here
# rather than computed downstream. Keep it selective -- only values the paper text
# actually cites (parameters, architecture/config, and headline error statistics);
# cross-seed statistics are medians (key suffix _median). Runs as the final step of
# generate_all_results.sh / .ps1 and fails loudly on any missing input.


# Round to n significant digits; None/NaN/inf become None and are pruned from the output.
def sig(x, n=3):
    if x is None or not math.isfinite(x):
        return None
    if x == 0.0:
        return 0
    return round(float(x), n - 1 - math.floor(math.log10(abs(x))))


# Error magnitudes below 0.001 as a LaTeX-ready string, e.g. "1.11 \times 10^{-4}" for
# math mode; larger values stay plain rounded numbers. This is the single place that
# decides how the paper renders scientific notation -- swap the format string here.
def sci(x, n=3):
    x = sig(x, n)
    if x is None or x == 0 or abs(x) >= 0.001:
        return x
    exp = math.floor(math.log10(abs(x)))
    mantissa = round(x / 10**exp, n - 1)
    if mantissa == int(mantissa):
        mantissa = int(mantissa)
    return f"{mantissa} \\times 10^{{{exp}}}"


# The median of an ensemble stats dict; a column that save_experiment collapsed to a
# constant scalar is already the value.
def med(block):
    return block["median"] if isinstance(block, dict) else block


# sci() for clean-power thresholds: a unit mantissa is dropped so 1e-14 renders as
# "10^{-14}" (the paper never prints "1 \times 10^{-14}").
def sci_threshold(x, n=3):
    s = sci(x, n)
    if isinstance(s, str) and s.startswith("1 \\times "):
        return s[len("1 \\times ") :]
    return s


# A natural-log magnitude as a base-10 exponent rounded TOWARD ZERO (one decimal),
# so a printed power of ten is a true upper bound for a negative exponent: the paper
# says "the largest values are approximately 10^{x}", and truncation guarantees
# 10^{x} >= the actual value (-8.577 -> -8.5, never -8.6).
def log10_trunc(ln_x, decimals=1):
    if ln_x is None or not math.isfinite(ln_x):
        return None
    scale = 10**decimals
    return math.trunc(ln_x / math.log(10) * scale) / scale


# Cross-seed median of a test_df column at chosen times t. A requested t missing from
# the data would silently yield NaN (pruned), so fail loudly.
def at_t(df, col, ts, n=3):
    missing = [t for t in ts if not (df["t"] == t).any()]
    if missing:
        raise ValueError(f"t values {missing} not present in test_df")
    return {str(t): sci(df.loc[df["t"] == t, col].median(), n) for t in ts}


# Prose-cited summaries of a relative-error column, in PERCENT: the per-date
# cross-seed median and 90th percentile, reduced to the max over a date range.
# Backs "the median error is below X% from t >= a" style sentences with exact
# numbers (the strict literal-JSON rule for figure-adjacent prose is an open
# author decision; these entries make either resolution possible).
def rel_error_pct_stats(df, col, t_from=None, t_to=None):
    g = df.groupby("t")[col]
    med_pct = g.median() * 100
    q90_pct = g.quantile(0.9) * 100
    window = med_pct.index >= 0
    if t_from is not None:
        window &= med_pct.index >= t_from
    if t_to is not None:
        window &= med_pct.index <= t_to
    return {
        "median_pct_max": sig(float(med_pct[window].max()), 2),
        "q90_pct_max": sig(float(q90_pct[window].max()), 2),
    }



# Butterfly basin outcome counts over the k_0 grid (one row per IC), mirroring
# fig_butterfly_trajectories: correct basin / wrong basin / did not converge.
def basin_counts(out, stem):
    df = pd.read_parquet(out / f"{stem}_results.parquet")
    n_total = int(len(df))
    n_correct = int(df["basin_correct"].sum())
    n_wrong = int(df["false_positive"].sum())
    return {
        "k_0_grid": {
            "min": sig(df["k_0"].min()),
            "max": sig(df["k_0"].max()),
            "n": int(df["k_0"].nunique()),
        },
        "n_total": n_total,
        "n_correct": n_correct,
        "n_wrong": n_wrong,
        "n_failed": n_total - n_correct - n_wrong,
    }


def load(out, name):
    # Plain json.load: the ensemble JSONs contain bare NaN, which it accepts.
    return json.loads((out / f"{name}.json").read_text())


# Recursive output cleanup: drop None values (unavailable numbers) and print integral
# floats as integers (epochs 2 and z_0 = 1, not 2.0 and 1.0).
def clean(x):
    if isinstance(x, dict):
        d = {k: clean(v) for k, v in x.items()}
        return {k: v for k, v in d.items() if v is not None}
    if isinstance(x, list):
        return [clean(v) for v in x]
    if isinstance(x, float) and x.is_integer():
        return int(x)
    return x


def machine_info():
    info = {
        "system": platform.system(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
    }
    if platform.system() == "Darwin":
        brand = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True
        ).stdout.strip()
        if brand:
            info["processor"] = brand
    elif platform.processor():
        info["processor"] = platform.processor()
    try:
        info["ram_gb"] = round(
            os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
        )
    except (AttributeError, ValueError, OSError):
        pass
    # Copy/pasteable one-liner, e.g. "Apple M4 Max with 16 CPUs and 64 GB of RAM".
    summary = info.get("processor", f"{info['system']} {info['machine']}")
    summary += f" with {info['cpu_count']} CPUs"
    if "ram_gb" in info:
        summary += f" and {info['ram_gb']} GB of RAM"
    info["summary"] = summary
    return info


def asset_pricing_sequential(out):
    prefix = "asset_pricing_sequential"
    hp = load(out, f"{prefix}_g0_hyperparameters")
    g0 = load(out, f"{prefix}_g0")

    # Headline error medians shared by every experiment; per-experiment extras are
    # added at the callsites below.
    def errors(j, name, ts=()):
        block = {
            "frac_accepted": sig(j["frac_accepted"]),
            "test_mean_abs_price_rel_error_median": sci(
                med(j["test_mean_abs_price_rel_error"])
            ),
            "interpolation_mean_abs_price_rel_error_median": sci(
                med(j["interpolation_mean_abs_price_rel_error"])
            ),
            "test_euler_mean_abs_median": sci(med(j["test_euler_mean_abs"])),
            "interpolation_euler_mean_abs_median": sci(
                med(j["interpolation_euler_mean_abs"])
            ),
        }
        if ts:
            td = pd.read_parquet(out / f"{prefix}_{name}_test_df.parquet")
            block["p_abs_rel_error_at_t_median"] = at_t(td, "p_abs_rel_error", ts)
        return block

    grid_1 = load(out, f"{prefix}_g0_grid_1")
    grid_2 = load(out, f"{prefix}_g0_grid_2")
    t_max_9 = load(out, f"{prefix}_g0_t_max_9")
    t_max_14 = load(out, f"{prefix}_g0_t_max_14")
    gp = load(out, f"{prefix}_g_positive")
    gp_lin = load(out, f"{prefix}_g_positive_linear_scaling")

    # Non-flagship experiments list only what differs from g0 plus their errors.
    experiments = {
        "g0": {
            "parameters": {
                "beta": g0["beta"],
                "g": g0["g"],
                "c": g0["c"],
                "y_0": g0["y_0"],
            },
            "data": {
                "num_train_t": int(g0["num_train_t"]),
                "train_T": int(g0["train_T"]),
                "test_T": int(g0["test_T"]),
            },
            "overparameterization_ratio": sig(
                g0["total_params"] / g0["num_train_t"], 2
            ),
            **errors(g0, "g0", ts=(29, 49)),
            "prose_stats": {
                # "median relative errors up to t = 10 are below ..." and
                # "the 90th percentile remains below ... over the entire horizon".
                "to_t10": rel_error_pct_stats(
                    pd.read_parquet(out / f"{prefix}_g0_test_df.parquet"),
                    "p_abs_rel_error",
                    t_to=10,
                ),
                "full_horizon": rel_error_pct_stats(
                    pd.read_parquet(out / f"{prefix}_g0_test_df.parquet"),
                    "p_abs_rel_error",
                ),
            },
            "bubble_mse_median": sci(med(g0["bubble_mse"])),
            "train_time_median": sig(med(g0["train_time"])),
            "steps_median": sig(med(g0["steps"])),
        },
        "g0_grid_1": {
            "train_t_values": load(out, f"{prefix}_g0_grid_1_hyperparameters")[
                "data_set"
            ]["train_t_extra_points"],
            "num_train_t": int(grid_1["num_train_t"]),
            "overparameterization_ratio": sig(
                grid_1["total_params"] / grid_1["num_train_t"], 2
            ),
            **errors(grid_1, "g0_grid_1"),
        },
        "g0_grid_2": {
            "train_t_values": load(out, f"{prefix}_g0_grid_2_hyperparameters")[
                "data_set"
            ]["train_t_extra_points"],
            "num_train_t": int(grid_2["num_train_t"]),
            "overparameterization_ratio": sig(
                grid_2["total_params"] / grid_2["num_train_t"], 2
            ),
            **errors(grid_2, "g0_grid_2"),
        },
        "g0_t_max_9": {
            "train_T": int(t_max_9["train_T"]),
            "test_T": int(t_max_9["test_T"]),
            **errors(t_max_9, "g0_t_max_9", ts=(9, 17)),
        },
        "g0_t_max_14": {
            "train_T": int(t_max_14["train_T"]),
            "test_T": int(t_max_14["test_T"]),
            **errors(t_max_14, "g0_t_max_14", ts=(14, 23)),
        },
        "g_positive": {
            "parameters": {"g": gp["g"], "c": gp["c"]},
            "learned_g_median": sig(med(gp["learned_g"]), 4),
            **errors(gp, "g_positive", ts=(29, 49)),
            "prose_stats": {
                # "the 90th percentile is roughly ... at t = 30" and "... at the end".
                "to_t30": rel_error_pct_stats(
                    pd.read_parquet(out / f"{prefix}_g_positive_test_df.parquet"),
                    "p_abs_rel_error",
                    t_to=30,
                ),
                "full_horizon": rel_error_pct_stats(
                    pd.read_parquet(out / f"{prefix}_g_positive_test_df.parquet"),
                    "p_abs_rel_error",
                ),
            },
        },
        "g_positive_linear_scaling": {
            **errors(gp_lin, "g_positive_linear_scaling", ts=(29, 49)),
        },
    }
    return {
        "architecture": {
            "mlp_depth": hp["hc_set"]["mlp_depth"],
            "mlp_width": hp["hc_set"]["mlp_width"],
            "hidden_activation": hp["hc_set"]["hidden_activation"],
            "last_activation": hp["hc_set"]["last_activation"],
            "total_params": int(g0["total_params"]),
        },
        "stopping": {
            "train_loss_threshold": hp["stop_set"]["train_loss_threshold"],
            "max_steps": hp["stop_set"]["max_steps"],
        },
        "n_seeds": g0["n_seeds"],
        "experiments": experiments,
    }


def growth_sequential(out):
    prefix = "growth_sequential"
    hp = load(out, f"{prefix}_g0_hyperparameters")
    g0 = load(out, f"{prefix}_g0")

    def errors(j, name, ts=()):
        block = {
            "frac_accepted": sig(j["frac_accepted"]),
            "test_mean_abs_k_rel_error_median": sci(
                med(j["test_mean_abs_k_rel_error"])
            ),
            "test_mean_abs_c_rel_error_median": sci(
                med(j["test_mean_abs_c_rel_error"])
            ),
            "interpolation_mean_abs_k_rel_error_median": sci(
                med(j["interpolation_mean_abs_k_rel_error"])
            ),
            "test_euler_mean_abs_median": sci(med(j["test_euler_mean_abs"])),
            "interpolation_euler_mean_abs_median": sci(
                med(j["interpolation_euler_mean_abs"])
            ),
        }
        if ts:
            td = pd.read_parquet(out / f"{prefix}_{name}_test_df.parquet")
            block["k_abs_rel_error_at_t_median"] = at_t(td, "k_abs_rel_error", ts)
            block["c_abs_rel_error_at_t_median"] = at_t(td, "c_abs_rel_error", ts)
        return block

    def steady_state(j):
        return {
            "kappa_ss": sig(j["kappa_ss"], 4),
            "c_tilde_ss": sig(j["c_tilde_ss"], 4),
            "mpk_ss": sig(j["mpk_ss"], 4),
        }

    grid_1 = load(out, f"{prefix}_g0_grid_1")
    grid_2 = load(out, f"{prefix}_g0_grid_2")
    t_max_9 = load(out, f"{prefix}_g0_t_max_9")
    t_max_14 = load(out, f"{prefix}_g0_t_max_14")
    small_k0 = load(out, f"{prefix}_g0_small_k_0")
    gp = load(out, f"{prefix}_g_positive")
    gp_lin = load(out, f"{prefix}_g_positive_linear_scaling")

    experiments = {
        "g0": {
            "parameters": {
                "beta": g0["beta"],
                "alpha": sig(g0["alpha"], 6),
                "delta": g0["delta"],
                "g": g0["g"],
                "sigma": g0["sigma"],
                "k_0": g0["k_0"],
                "z_0": g0["z_0"],
            },
            "steady_state": steady_state(g0),
            "data": {
                "num_train_t": int(g0["num_train_t"]),
                "train_T": int(g0["train_T"]),
                "test_T": int(g0["test_T"]),
            },
            # The shooting comparator: horizon and the Euler SSQ at which it stops.
            "benchmark": {
                "shooting_T": hp["data_set"]["baseline_T"],
                "shooting_euler_ssq": sci_threshold(SHOOTING_EULER_SSQ),
            },
            "overparameterization_ratio": sig(
                g0["total_params"] / g0["num_train_t"], 2
            ),
            **errors(g0, "g0", ts=(29, 50)),
            "prose_stats": {
                # "for t >= 30, the relative error grows slowly, with a median
                # error below ...%" and the extrapolation 90th-percentile bound.
                "from_t30": rel_error_pct_stats(
                    pd.read_parquet(out / f"{prefix}_g0_test_df.parquet"),
                    "k_abs_rel_error",
                    t_from=30,
                ),
            },
            "train_time_median": sig(med(g0["train_time"])),
            "steps_median": sig(med(g0["steps"])),
        },
        "g0_grid_1": {
            "train_t_values": load(out, f"{prefix}_g0_grid_1_hyperparameters")[
                "data_set"
            ]["train_t_extra_points"],
            "num_train_t": int(grid_1["num_train_t"]),
            "overparameterization_ratio": sig(
                grid_1["total_params"] / grid_1["num_train_t"], 2
            ),
            **errors(grid_1, "g0_grid_1"),
        },
        "g0_grid_2": {
            "train_t_values": load(out, f"{prefix}_g0_grid_2_hyperparameters")[
                "data_set"
            ]["train_t_extra_points"],
            "num_train_t": int(grid_2["num_train_t"]),
            "overparameterization_ratio": sig(
                grid_2["total_params"] / grid_2["num_train_t"], 2
            ),
            **errors(grid_2, "g0_grid_2"),
        },
        "g0_t_max_9": {
            "train_T": int(t_max_9["train_T"]),
            "test_T": int(t_max_9["test_T"]),
            **errors(t_max_9, "g0_t_max_9", ts=(9, 20)),
        },
        "g0_t_max_14": {
            "train_T": int(t_max_14["train_T"]),
            "test_T": int(t_max_14["test_T"]),
            **errors(t_max_14, "g0_t_max_14", ts=(14, 25)),
        },
        "g0_small_k_0": {
            "k_0": small_k0["k_0"],
            **errors(small_k0, "g0_small_k_0", ts=(29, 50)),
        },
        "g_positive": {
            "parameters": {"g": gp["g"]},
            "steady_state": steady_state(gp),
            "learned_g_median": sig(med(gp["learned_g"]), 4),
            **errors(gp, "g_positive", ts=(29, 50)),
            "prose_stats": {
                # BGP medians at t = 50, in percent (the text's "~0.03% capital,
                # ~0.001% consumption").
                "k_median_pct_at_t50": sig(
                    float(
                        pd.read_parquet(out / f"{prefix}_g_positive_test_df.parquet")
                        .pipe(lambda d: d.loc[d["t"] == 50, "k_abs_rel_error"])
                        .median()
                    )
                    * 100,
                    2,
                ),
                "c_median_pct_at_t50": sig(
                    float(
                        pd.read_parquet(out / f"{prefix}_g_positive_test_df.parquet")
                        .pipe(lambda d: d.loc[d["t"] == 50, "c_abs_rel_error"])
                        .median()
                    )
                    * 100,
                    2,
                ),
            },
            "train_time_median": sig(med(gp["train_time"])),
        },
        "g_positive_linear_scaling": {
            **errors(gp_lin, "g_positive_linear_scaling", ts=(29, 50)),
        },
    }

    def butterfly(name):
        j = load(out, f"{prefix}_{name}")
        return {
            "train_time_median": sig(med(j["train_time"])),
            "steady_states": {
                "kappa_ss_low": sig(j["kappa_ss_low"], 4),
                "kappa_ss_high": sig(j["kappa_ss_high"], 4),
                "kappa_thr": sig(j["kappa_thr"], 6),
            },
            **basin_counts(out, f"{prefix}_{name}"),
        }

    return {
        "architecture": {
            "mlp_depth": hp["hc_set"]["mlp_depth"],
            "mlp_width": hp["hc_set"]["mlp_width"],
            "hidden_activation": hp["hc_set"]["hidden_activation"],
            "last_activation": hp["hc_set"]["last_activation"],
            "total_params": int(g0["total_params"]),
        },
        "stopping": {
            "train_loss_threshold": hp["stop_set"]["train_loss_threshold"],
            "max_steps": hp["stop_set"]["max_steps"],
        },
        "n_seeds": g0["n_seeds"],
        "experiments": experiments,
        "butterfly": {
            "parameters": load(out, f"{prefix}_butterfly_g0_hyperparameters")[
                "butterfly"
            ],
            "g0": butterfly("butterfly_g0"),
        },
    }


def growth_recursive(out):
    prefix = "growth_recursive"
    hp = load(out, f"{prefix}_g0_hyperparameters")
    g0 = load(out, f"{prefix}_g0")

    def errors(j):
        return {
            "frac_accepted": sig(j["frac_accepted"]),
            "test_mean_abs_k_rel_error_median": sci(
                med(j["test_mean_abs_k_rel_error"])
            ),
            "test_euler_mean_abs_median": sci(med(j["test_euler_mean_abs"])),
            "max_log_tvc_residual_median": sig(med(j["max_log_tvc_residual"]), 4),
            # Base-10 display sibling: the paper prints powers of ten, not nats.
            "max_log10_tvc_residual_median": log10_trunc(
                med(j["max_log_tvc_residual"])
            ),
        }

    gp = load(out, f"{prefix}_g_positive")
    gen = load(out, f"{prefix}_generalization")
    gen_ic = load(out, f"{prefix}_generalization_hyperparameters")["initial_conditions"]

    experiments = {
        "g0": {
            "parameters": {
                "beta": g0["beta"],
                "alpha": sig(g0["alpha"], 6),
                "delta": g0["delta"],
                "g": g0["g"],
                "sigma": g0["sigma"],
                "k_0": g0["k_0"],
                "z_0": g0["z_0"],
            },
            "steady_state": {
                "kappa_ss": sig(g0["kappa_ss"], 4),
                "c_tilde_ss": sig(g0["c_tilde_ss"], 4),
            },
            "data": {
                "train_T": int(g0["train_T"]),
                "test_T": int(g0["test_T"]),
                "tvc_T": hp["data_set"]["tvc_T"],
            },
            "benchmark": {"shooting_T": hp["data_set"]["baseline_T"]},
            **errors(g0),
            "train_time_median": sig(med(g0["train_time"])),
            "steps_median": sig(med(g0["steps"])),
        },
        "g_positive": {
            "parameters": {"g": gp["g"]},
            "steady_state": {
                "kappa_ss": sig(gp["kappa_ss"], 4),
                "c_tilde_ss": sig(gp["c_tilde_ss"], 4),
            },
            **errors(gp),
        },
        "generalization": {
            "train_k_0": gen_ic["k_0"],
            "test_k_0": gen_ic["test_k_0"],
            **errors(gen),
        },
    }

    return {
        "architecture": {
            "mlp_depth": hp["hc_set"]["mlp_depth"],
            "mlp_width": hp["hc_set"]["mlp_width"],
            "hidden_activation": hp["hc_set"]["hidden_activation"],
            "total_params": int(g0["total_params"]),
        },
        "stopping": {
            "train_loss_threshold": hp["stop_set"]["train_loss_threshold"],
            "max_steps": hp["stop_set"]["max_steps"],
        },
        "n_seeds": g0["n_seeds"],
        "experiments": experiments,
    }


def mv2020_rbc_discrete(out):
    prefix = "mv2020_rbc_discrete"
    hp = load(out, f"{prefix}_stochastic_hyperparameters")
    stoch = load(out, f"{prefix}_stochastic")

    # Worst-date accuracy vs the FiPIt reference: at each date, the median across
    # trajectories of the absolute RELATIVE error (the text's eps_lambda / eps_q --
    # distinct from the absolute-error matlab_q_abs_* stats), then the max over
    # dates. Out-of-grid dates (NaN reference) are excluded, as in the text.
    td = pd.read_parquet(out / f"{prefix}_stochastic_test_df.parquet")
    td = td.dropna(subset=["q_matlab", "lam_matlab"])
    rel = td.assign(
        lam_rel=((td["lam"] - td["lam_matlab"]) / td["lam_matlab"]).abs(),
        q_rel=((td["q"] - td["q_matlab"]) / td["q_matlab"]).abs(),
    ).groupby("t")
    lambda_rel_median_max = rel["lam_rel"].median().max()
    q_rel_median_max = rel["q_rel"].median().max()

    # Per-date share of trajectories on which the DNN attains a smaller absolute
    # Euler residual than the reference policy; the text says the share "stays
    # above one half at nearly every date for both assets", so store the fraction
    # of dates clearing one half.
    beats = td.assign(
        beats_b=td["euler_b"].abs() < td["euler_b_matlab"].abs(),
        beats_k=td["euler_k"].abs() < td["euler_k_matlab"].abs(),
    ).groupby("t")[["beats_b", "beats_k"]].mean()
    frac_dates_beating_ref = {
        "bond": sig(float((beats["beats_b"] > 0.5).mean()), 3),
        "capital": sig(float((beats["beats_k"] > 0.5).mean()), 3),
    }

    def det(name):
        j = load(out, f"{prefix}_{name}")
        return {
            "b_0": j["b_0"],
            "b_T": sig(j["b_T"], 5),
            "k_T": sig(j["k_T"], 5),
            "c_tilde_T": sig(j["c_tilde_T"], 5),
            "c_tilde_var": sci(j["c_tilde_var"], 2),
            "test_euler_mean_abs": sci(j["test_euler_mean_abs"]),
            "log_b_tvc": sig(j["log_b_tvc"], 4),
            "log_k_tvc": sig(j["log_k_tvc"], 4),
            "log10_b_tvc": log10_trunc(j["log_b_tvc"]),
            "log10_k_tvc": log10_trunc(j["log_k_tvc"]),
        }

    # Annuity check across the three deterministic bond ICs: the observed terminal
    # composite-consumption gap vs the theoretical annuity gap (1-beta) b_0 / (1+tau).
    cred = load(out, f"{prefix}_det_creditor")
    neut = load(out, f"{prefix}_det_neutral")
    debt = load(out, f"{prefix}_det_debtor")
    annuity_check = {
        "creditor_minus_neutral": sig(cred["c_tilde_T"] - neut["c_tilde_T"], 4),
        "theory_creditor": sig(cred["c_tilde_annuity_diff"], 4),
        "debtor_minus_neutral": sig(debt["c_tilde_T"] - neut["c_tilde_T"], 4),
        "theory_debtor": sig(debt["c_tilde_annuity_diff"], 4),
        # Absolute measurement-vs-theory gaps at full precision (the text's
        # "agree to within 10^{-5} before rounding").
        "creditor_gap_error": sci(
            abs(
                (cred["c_tilde_T"] - neut["c_tilde_T"])
                - cred["c_tilde_annuity_diff"]
            ),
            2,
        ),
        "debtor_gap_error": sci(
            abs(
                (debt["c_tilde_T"] - neut["c_tilde_T"]) - debt["c_tilde_annuity_diff"]
            ),
            2,
        ),
    }

    # Deterministic transition facts the text cites: the common financing shift
    # b_T - b_0 (uniform 2 dp so the equality is visible) and the worst deviation
    # of terminal capital from the closed-form steady state, in percent.
    b_shift = {
        name: round(j["b_T"] - j["b_0"], 2)
        for name, j in (("creditor", cred), ("neutral", neut), ("debtor", debt))
    }
    k_T_max_pct_dev = sig(
        max(abs(j["k_T"] - stoch["k_ss"]) / stoch["k_ss"] for j in (cred, neut, debt))
        * 100,
        2,
    )

    return {
        "parameters": {**hp["parameters"], "k_0": hp["initial_conditions"]["k_0"]},
        "steady_state": {
            "k_ss": sig(stoch["k_ss"], 6),
            "mpk_ss": sig(stoch["mpk_ss"], 4),
        },
        "architecture": {
            "mlp_depth": hp["hc_set"]["mlp_depth"],
            "mlp_width": hp["hc_set"]["mlp_width"],
            "hidden_activation": hp["hc_set"]["hidden_activation"],
            "total_params": int(stoch["total_params"]),
        },
        "data": {
            "train_T": hp["data_set"]["train_T"],
            "tvc_T": hp["data_set"]["tvc_T"],
            "num_train_trajectories": hp["data_set"]["num_train_trajectories"],
            "test_T": hp["data_set"]["test_T"],
            # Two Euler residuals (capital and bonds) per trajectory-period.
            "num_train_residuals": 2
            * hp["data_set"]["num_train_trajectories"]
            * hp["data_set"]["train_T"],
            # The paper counts chain states from 1; s_idx0 is 0-based.
            "chain_start_state": hp["data_set"]["s_idx0"] + 1,
        },
        "algorithm": {
            "steps_per_epoch": hp["stop_set"]["steps_per_epoch"],
            "max_epochs": hp["stop_set"]["max_epochs"],
            "num_attempts": hp["stop_set"]["num_attempts"],
        },
        "stopping": {
            "train_loss_threshold": hp["stop_set"]["train_loss_threshold"],
            "test_euler_mean_abs_threshold": hp["stop_set"][
                "test_euler_mean_abs_threshold"
            ],
            # LaTeX-ready display siblings for the prose.
            "train_loss_threshold_display": sci_threshold(
                hp["stop_set"]["train_loss_threshold"]
            ),
            "test_euler_mean_abs_threshold_display": sci_threshold(
                hp["stop_set"]["test_euler_mean_abs_threshold"]
            ),
        },
        "stochastic": {
            "b_0": stoch["b_0"],
            "num_test_trajectories": hp["data_set"]["num_test_trajectories"],
            "test_euler_mean_abs": sci(stoch["test_euler_mean_abs"]),
            "log_b_tvc": sig(stoch["log_b_tvc"], 4),
            "log_k_tvc": sig(stoch["log_k_tvc"], 4),
            "log10_b_tvc": log10_trunc(stoch["log_b_tvc"]),
            "log10_k_tvc": log10_trunc(stoch["log_k_tvc"]),
            "train_time": sig(stoch["train_time"]),
            "epochs": sig(stoch["epochs"]),
            "matlab": {
                "coverage": sig(stoch["matlab_coverage"], 4),
                "q_abs_mean": sci(stoch["matlab_q_abs_mean"]),
                "q_abs_max": sci(stoch["matlab_q_abs_max"]),
                "lambda_rel_mean": sci(stoch["matlab_lambda_rel_mean"]),
                "lambda_rel_max": sci(stoch["matlab_lambda_rel_max"]),
                "resid_mean_ours": sci(stoch["matlab_resid_mean_ours"]),
                "resid_mean_ref": sci(stoch["matlab_resid_mean_ref"]),
                "ref_ratio": sig(stoch["matlab_ref_ratio"]),
                # Two significant digits to match the printed prose ("2.4 x 10^-4").
                "lambda_rel_median_max": sci(lambda_rel_median_max, 2),
                "q_rel_median_max": sci(q_rel_median_max, 2),
                "frac_dates_beating_ref": frac_dates_beating_ref,
            },
        },
        "deterministic": {
            "num_train_trajectories": load(
                out, f"{prefix}_det_neutral_hyperparameters"
            )["data_set"]["num_train_trajectories"],
            "train_loss_threshold": load(out, f"{prefix}_det_neutral_hyperparameters")[
                "stop_set"
            ]["train_loss_threshold"],
            "train_loss_threshold_display": sci_threshold(
                load(out, f"{prefix}_det_neutral_hyperparameters")["stop_set"][
                    "train_loss_threshold"
                ]
            ),
            "creditor": det("det_creditor"),
            "neutral": det("det_neutral"),
            "debtor": det("det_debtor"),
            "annuity_check": annuity_check,
            "b_shift": b_shift,
            "k_T_max_pct_dev": k_T_max_pct_dev,
        },
    }


def mv2020_rbc_continuous(out):
    prefix = "mv2020_rbc_continuous"
    hp = load(out, f"{prefix}_stochastic_hyperparameters")
    stoch = load(out, f"{prefix}_stochastic")
    p = hp["parameters"]
    return {
        "parameters": {**p, "k_0": hp["initial_conditions"]["k_0"]},
        # Calibration-table display roundings (full precision stays in "parameters"):
        # the table prints these six at fewer digits than the underlying MV2020 values.
        "parameters_display": {
            "delta": sig(p["delta"], 2),
            "gamma": sig(p["gamma"], 4),
            "alpha": sig(p["alpha"], 4),
            "eta": sig(p["eta"], 4),
            "tau": sig(p["tau"], 4),
            "R_bar": sig(p["R_bar"], 4),
        },
        "architecture": {
            "mlp_depth": hp["hc_set"]["mlp_depth"],
            "mlp_width": hp["hc_set"]["mlp_width"],
            "hidden_activation": hp["hc_set"]["hidden_activation"],
            "total_params": int(stoch["total_params"]),
        },
        "data": {
            "train_T": hp["data_set"]["train_T"],
            "tvc_T": hp["data_set"]["tvc_T"],
            "num_train_trajectories": hp["data_set"]["num_train_trajectories"],
            "test_T": hp["data_set"]["test_T"],
            "num_test_trajectories": hp["data_set"]["num_test_trajectories"],
        },
        "algorithm": {
            "steps_per_epoch": hp["stop_set"]["steps_per_epoch"],
            "max_epochs": hp["stop_set"]["max_epochs"],
            "num_attempts": hp["stop_set"]["num_attempts"],
        },
        "stopping": {
            "train_loss_threshold": hp["stop_set"]["train_loss_threshold"],
            "test_euler_mean_abs_threshold": hp["stop_set"][
                "test_euler_mean_abs_threshold"
            ],
            "train_loss_threshold_display": sci_threshold(
                hp["stop_set"]["train_loss_threshold"]
            ),
            "test_euler_mean_abs_threshold_display": sci_threshold(
                hp["stop_set"]["test_euler_mean_abs_threshold"]
            ),
        },
        "stochastic": {
            "b_0": stoch["b_0"],
            "test_euler_mean_abs": sci(stoch["test_euler_mean_abs"]),
            "log_b_tvc": sig(stoch["log_b_tvc"], 4),
            "log_k_tvc": sig(stoch["log_k_tvc"], 4),
            "log10_b_tvc": log10_trunc(stoch["log_b_tvc"]),
            "log10_k_tvc": log10_trunc(stoch["log_k_tvc"]),
            "train_time": sig(stoch["train_time"]),
            "epochs": sig(stoch["epochs"]),
        },
        # Alternative initial bond positions (supplementary): only the starting
        # positions are cited in the text.
        "stochastic_neutral": {
            "b_0": load(out, f"{prefix}_stochastic_neutral")["b_0"],
        },
        "stochastic_creditor": {
            "b_0": load(out, f"{prefix}_stochastic_creditor")["b_0"],
        },
        "robustness": robustness_sweep(out, prefix),
    }


# The deep-parameter robustness sweep: the ten robust_* bundles behind the
# supplementary table. The text cites the calibration count, the per-calibration
# test paths, whether every calibration passed the acceptance criteria, and the
# nearest-integer steady-state capital of the three calibrations named in prose.
def robustness_sweep(out, prefix):
    names = sorted(
        p.stem[len(f"{prefix}_robust_") :]
        for p in out.glob(f"{prefix}_robust_*.json")
        if not p.stem.endswith("_hyperparameters")
    )
    if not names:
        raise FileNotFoundError(f"no {prefix}_robust_* bundles in {out}")
    runs = {n: load(out, f"{prefix}_robust_{n}") for n in names}
    num_test = {
        load(out, f"{prefix}_robust_{n}_hyperparameters")["data_set"][
            "num_test_trajectories"
        ]
        for n in names
    }
    if len(num_test) != 1:
        raise ValueError(f"num_test_trajectories differs across bundles: {num_test}")
    return {
        "n_calibrations": len(names),
        "num_test_trajectories": num_test.pop(),
        "all_accepted": all(runs[n]["frac_accepted"] == 1.0 for n in names),
        "k_ss": {
            "baseline": round(runs["baseline"]["k_ss"]),
            "patient": round(runs["patient"]["k_ss"]),
            "impatient": round(runs["impatient"]["k_ss"]),
        },
    }


# `machine` describes the hardware that GENERATED the data when it differs from the
# machine running this collection (e.g. a cluster GPU node); collection provenance is
# kept alongside it.
def collect(output_dir: str = ".results", machine: str | None = None):
    out = pathlib.Path(output_dir)
    machine_meta = (
        {"description": machine, "collected_on": machine_info()}
        if machine
        else machine_info()
    )
    payload = clean(
        {
            "_meta": {
                "description": (
                    "Authoritative source for every number embedded in the paper "
                    "(the successor of tex_parameter_map.csv): each value is "
                    "selected and rounded to copy/paste form here "
                    "(replication/collect_json.py) and must never be recomputed or "
                    "re-rounded downstream. Cross-seed statistics are medians "
                    "(suffix _median); error magnitudes below 0.001 are LaTeX "
                    "math-mode strings from sci()."
                ),
                "generated": datetime.datetime.now()
                .astimezone()
                .isoformat(timespec="seconds"),
                "machine": machine_meta,
                "output_dir": output_dir,
                "use_float64": load(out, "asset_pricing_sequential_g0")["use_float64"],
                # The shaded fan bands in the figures (the paper's low/high quantiles).
                "band_quantiles": [int(100 * QUANTILES[0]), int(100 * QUANTILES[-1])],
            },
            "asset_pricing_sequential": asset_pricing_sequential(out),
            "growth_sequential": growth_sequential(out),
            "growth_recursive": growth_recursive(out),
            "mv2020_rbc_discrete": mv2020_rbc_discrete(out),
            "mv2020_rbc_continuous": mv2020_rbc_continuous(out),
        }
    )
    # allow_nan=False guarantees the output is strict JSON (any NaN raises here).
    (out / "all_results.json").write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n"
    )
    print(f"wrote {out / 'all_results.json'}")


if __name__ == "__main__":
    jsonargparse.CLI(collect)
