from __future__ import annotations

import json
import math
import pathlib

import jsonargparse
import pandas as pd

# Collect every number embedded in the paper into a single authoritative JSON,
# .results/all_results.json. Selection and rounding to copy/paste significant digits
# happen HERE and only here: the paper must never post-process these values. Runs as
# the final step of generate_all_results.sh / .ps1, after all data and figure scripts,
# and fails loudly on any missing input.


# Round to n significant digits; None/NaN/inf become None and are pruned from the output.
def sig(x, n=3):
    if x is None or not math.isfinite(x):
        return None
    if x == 0.0:
        return 0.0
    return round(float(x), n - 1 - math.floor(math.log10(abs(x))))


# {median, q10, q90} from an ensemble stats dict (drop mean/std); a column that
# save_experiment collapsed to a constant scalar is just rounded.
def stats(block, n=3):
    if isinstance(block, dict):
        return {k: sig(block[k], n) for k in ("median", "q10", "q90")}
    return sig(block, n)


# Cross-seed {median, q10, q90} of a test_df column at chosen times t. A requested t
# missing from the data would silently yield NaN quantiles (pruned), so fail loudly.
def at_t(df, col, ts, n=3):
    missing = [t for t in ts if not (df["t"] == t).any()]
    if missing:
        raise ValueError(f"t values {missing} not present in test_df")
    return {
        str(t): {
            "median": sig(df.loc[df["t"] == t, col].median(), n),
            "q10": sig(df.loc[df["t"] == t, col].quantile(0.1), n),
            "q90": sig(df.loc[df["t"] == t, col].quantile(0.9), n),
        }
        for t in ts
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


# Drop None values (unavailable / NaN numbers) so the output is strict JSON.
def prune(x):
    if isinstance(x, dict):
        d = {k: prune(v) for k, v in x.items()}
        return {k: v for k, v in d.items() if v is not None}
    return x


def asset_pricing_sequential(out):
    prefix = "asset_pricing_sequential"
    hp = load(out, f"{prefix}_g0_hyperparameters")
    g0 = load(out, f"{prefix}_g0")

    def exp(name, ts=()):
        j = load(out, f"{prefix}_{name}")
        data_set = load(out, f"{prefix}_{name}_hyperparameters")["data_set"]
        errors_at_t = None
        if ts:
            td = pd.read_parquet(out / f"{prefix}_{name}_test_df.parquet")
            errors_at_t = {"p_abs_rel_error": at_t(td, "p_abs_rel_error", ts)}
        return {
            "parameters": {
                "beta": j["beta"],
                "g": j["g"],
                "c": j["c"],
                "y_0": j["y_0"],
            },
            "data": {
                "num_train_t": int(j["num_train_t"]),
                "train_T": int(j["train_T"]),
                "test_T": int(j["test_T"]),
                "test_tvc_T": int(j["test_tvc_T"]),
                "train_t_values": data_set["train_t_extra_points"],
            },
            "overparameterization_ratio": sig(j["total_params"] / j["num_train_t"], 2),
            "frac_accepted": sig(j["frac_accepted"], 3),
            "errors": {
                "test_mean_abs_price_rel_error": stats(
                    j["test_mean_abs_price_rel_error"], 3
                ),
                "test_euler_mean_abs": stats(j["test_euler_mean_abs"], 3),
                "interpolation_mean_abs_price_rel_error": stats(
                    j["interpolation_mean_abs_price_rel_error"], 3
                ),
                "interpolation_euler_mean_abs": stats(
                    j["interpolation_euler_mean_abs"], 3
                ),
                "bubble_mse": stats(j["bubble_mse"], 3),
                "transversality_residual": stats(j["transversality_residual"], 3),
            },
            "errors_at_t": errors_at_t,
            "timing": {
                "train_time": stats(j["train_time"], 3),
                "epochs": stats(j["epochs"], 3),
            },
        }

    gp = load(out, f"{prefix}_g_positive")
    experiments = {
        "g0": exp("g0", ts=(10, 29, 49)),
        "g0_grid_1": exp("g0_grid_1"),
        "g0_grid_2": exp("g0_grid_2"),
        "g0_t_max_9": exp("g0_t_max_9", ts=(9, 17)),
        "g0_t_max_14": exp("g0_t_max_14", ts=(14, 23)),
        "g_positive": {
            **exp("g_positive", ts=(29, 49)),
            "learned_g": stats(gp["learned_g"], 3),
            "rescale_rel_error": stats(gp["rescale_rel_error"], 3),
        },
        "g_positive_linear_scaling": exp("g_positive_linear_scaling", ts=(29, 49)),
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
            "max_epochs": hp["stop_set"]["max_epochs"],
            "max_train_time": hp["stop_set"]["max_train_time"],
        },
        "n_seeds": g0["n_seeds"],
        "experiments": experiments,
    }


def growth_sequential(out):
    prefix = "growth_sequential"
    hp = load(out, f"{prefix}_g0_hyperparameters")
    g0 = load(out, f"{prefix}_g0")

    def exp(name, ts=()):
        j = load(out, f"{prefix}_{name}")
        data_set = load(out, f"{prefix}_{name}_hyperparameters")["data_set"]
        errors_at_t = None
        if ts:
            td = pd.read_parquet(out / f"{prefix}_{name}_test_df.parquet")
            errors_at_t = {
                "k_abs_rel_error": at_t(td, "k_abs_rel_error", ts),
                "c_abs_rel_error": at_t(td, "c_abs_rel_error", ts),
            }
        return {
            "parameters": {
                "beta": j["beta"],
                "alpha": sig(j["alpha"], 6),
                "delta": j["delta"],
                "g": j["g"],
                "sigma": j["sigma"],
                "k_0": j["k_0"],
                "z_0": j["z_0"],
            },
            "steady_state": {
                "kappa_ss": sig(j["kappa_ss"], 4),
                "c_tilde_ss": sig(j["c_tilde_ss"], 4),
                "mpk_ss": sig(j["mpk_ss"], 4),
            },
            "data": {
                "num_train_t": int(j["num_train_t"]),
                "train_T": int(j["train_T"]),
                "test_T": int(j["test_T"]),
                "test_tvc_T": int(j["test_tvc_T"]),
                "train_t_values": data_set["train_t_extra_points"],
            },
            "overparameterization_ratio": sig(j["total_params"] / j["num_train_t"], 2),
            "frac_accepted": sig(j["frac_accepted"], 3),
            "errors": {
                "test_mean_abs_k_rel_error": stats(j["test_mean_abs_k_rel_error"], 3),
                "test_mean_abs_c_rel_error": stats(j["test_mean_abs_c_rel_error"], 3),
                "test_euler_mean_abs": stats(j["test_euler_mean_abs"], 3),
                "interpolation_mean_abs_k_rel_error": stats(
                    j["interpolation_mean_abs_k_rel_error"], 3
                ),
                "interpolation_mean_abs_c_rel_error": stats(
                    j["interpolation_mean_abs_c_rel_error"], 3
                ),
                "interpolation_euler_mean_abs": stats(
                    j["interpolation_euler_mean_abs"], 3
                ),
                "log_tvc_residual": stats(j["log_tvc_residual"], 4),
            },
            "errors_at_t": errors_at_t,
            "timing": {
                "train_time": stats(j["train_time"], 3),
                "epochs": stats(j["epochs"], 3),
            },
        }

    gp = load(out, f"{prefix}_g_positive")
    experiments = {
        "g0": exp("g0", ts=(10, 29, 50)),
        "g0_grid_1": exp("g0_grid_1"),
        "g0_grid_2": exp("g0_grid_2"),
        "g0_t_max_9": exp("g0_t_max_9", ts=(9, 20)),
        "g0_t_max_14": exp("g0_t_max_14", ts=(14, 25)),
        "g0_small_k_0": exp("g0_small_k_0", ts=(10, 29, 50)),
        "g_positive": {
            **exp("g_positive", ts=(29, 50)),
            "learned_g": stats(gp["learned_g"], 3),
            "rescale_rel_error": stats(gp["rescale_rel_error"], 3),
        },
        "g_positive_linear_scaling": exp("g_positive_linear_scaling", ts=(29, 50)),
    }

    def butterfly(name):
        j = load(out, f"{prefix}_{name}")
        return {
            "steady_states": {
                "kappa_ss_low": sig(j["kappa_ss_low"], 4),
                "kappa_ss_high": sig(j["kappa_ss_high"], 4),
                "c_tilde_ss_low": sig(j["c_tilde_ss_low"], 4),
                "c_tilde_ss_high": sig(j["c_tilde_ss_high"], 4),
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
            "max_epochs": hp["stop_set"]["max_epochs"],
            "max_train_time": hp["stop_set"]["max_train_time"],
        },
        "n_seeds": g0["n_seeds"],
        "experiments": experiments,
        "butterfly": {
            "parameters": load(out, f"{prefix}_butterfly_g0_hyperparameters")[
                "butterfly"
            ],
            "g0": butterfly("butterfly_g0"),
            "g_positive": butterfly("butterfly_g_positive"),
        },
    }


def growth_recursive(out):
    prefix = "growth_recursive"
    hp = load(out, f"{prefix}_g0_hyperparameters")
    g0 = load(out, f"{prefix}_g0")

    def exp(name):
        j = load(out, f"{prefix}_{name}")
        return {
            "parameters": {
                "beta": j["beta"],
                "alpha": sig(j["alpha"], 6),
                "delta": j["delta"],
                "g": j["g"],
                "sigma": j["sigma"],
                # Absent for generalization (its k_0 is the training list below).
                "k_0": j.get("k_0"),
                "z_0": j["z_0"],
            },
            "steady_state": {
                "kappa_ss": sig(j["kappa_ss"], 4),
                "c_tilde_ss": sig(j["c_tilde_ss"], 4),
                "mpk_ss": sig(j["mpk_ss"], 4),
            },
            "data": {"train_T": int(j["train_T"]), "test_T": int(j["test_T"])},
            "frac_accepted": sig(j["frac_accepted"], 3),
            "errors": {
                "test_mean_abs_k_rel_error": stats(j["test_mean_abs_k_rel_error"], 3),
                "test_euler_mean_abs": stats(j["test_euler_mean_abs"], 3),
                "max_log_tvc_residual": stats(j["max_log_tvc_residual"], 4),
            },
            "timing": {
                "train_time": stats(j["train_time"], 3),
                "epochs": stats(j["epochs"], 3),
            },
        }

    gen_ic = load(out, f"{prefix}_generalization_hyperparameters")["initial_conditions"]
    experiments = {
        "g0": exp("g0"),
        "g_positive": exp("g_positive"),
        "generalization": {
            **exp("generalization"),
            "train_k_0": gen_ic["k_0"],
            "test_k_0": gen_ic["test_k_0"],
        },
    }

    bf_hp = load(out, f"{prefix}_butterfly_g0_hyperparameters")
    bf_g0 = load(out, f"{prefix}_butterfly_g0")

    def butterfly(name):
        j = load(out, f"{prefix}_{name}")
        return {
            "steady_states": {
                "kappa_ss_low": sig(j["kappa_ss_low"], 4),
                "kappa_ss_high": sig(j["kappa_ss_high"], 4),
                "c_tilde_ss_low": sig(j["c_tilde_ss_low"], 4),
                "c_tilde_ss_high": sig(j["c_tilde_ss_high"], 4),
                "kappa_thr": sig(j["kappa_thr"], 6),
            },
            **basin_counts(out, f"{prefix}_{name}"),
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
            "max_epochs": hp["stop_set"]["max_epochs"],
            "max_train_time": hp["stop_set"]["max_train_time"],
        },
        "n_seeds": g0["n_seeds"],
        "experiments": experiments,
        "butterfly": {
            "parameters": bf_hp["butterfly"],
            "architecture": {
                "mlp_depth": bf_hp["hc_set"]["mlp_depth"],
                "mlp_width": bf_hp["hc_set"]["mlp_width"],
                "hidden_activation": bf_hp["hc_set"]["hidden_activation"],
                "total_params": int(bf_g0["total_params"]),
            },
            "g0": butterfly("butterfly_g0"),
            "g_positive": butterfly("butterfly_g_positive"),
        },
    }


def mv2020_rbc_discrete(out):
    prefix = "mv2020_rbc_discrete"
    hp = load(out, f"{prefix}_stochastic_hyperparameters")
    stoch = load(out, f"{prefix}_stochastic")

    def errors_timing(j):
        return {
            "errors": {
                "test_euler_mean_abs": stats(j["test_euler_mean_abs"], 3),
                "log_b_tvc": stats(j["log_b_tvc"], 4),
                "log_k_tvc": stats(j["log_k_tvc"], 4),
            },
            "timing": {
                "train_time": stats(j["train_time"], 3),
                "epochs": stats(j["epochs"], 3),
            },
        }

    def det(name):
        j = load(out, f"{prefix}_{name}")
        return {
            "b_0": j["b_0"],
            "b_T": sig(j["b_T"], 5),
            "k_T": sig(j["k_T"], 5),
            "c_tilde_T": sig(j["c_tilde_T"], 5),
            "c_tilde_var": sig(j["c_tilde_var"], 2),
            **errors_timing(j),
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
    }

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
            "train_tvc_T": hp["data_set"]["train_tvc_T"],
            "num_train_trajectories": hp["data_set"]["num_train_trajectories"],
            "test_T": hp["data_set"]["test_T"],
        },
        "stopping": {
            "val_euler_mse_threshold": hp["stop_set"]["val_euler_mse_threshold"],
            "test_euler_mean_abs_threshold": hp["stop_set"][
                "test_euler_mean_abs_threshold"
            ],
            "log_b_tvc_threshold": hp["stop_set"]["log_b_tvc_threshold"],
            "log_k_tvc_threshold": hp["stop_set"]["log_k_tvc_threshold"],
            "max_epochs": hp["stop_set"]["max_epochs"],
            "max_train_time": hp["stop_set"]["max_train_time"],
        },
        "stochastic": {
            "b_0": stoch["b_0"],
            "num_test_trajectories": hp["data_set"]["num_test_trajectories"],
            **errors_timing(stoch),
            "matlab": {
                "coverage": sig(stoch["matlab_coverage"], 4),
                "q_abs_mean": sig(stoch["matlab_q_abs_mean"], 3),
                "q_abs_max": sig(stoch["matlab_q_abs_max"], 3),
                "lambda_rel_mean": sig(stoch["matlab_lambda_rel_mean"], 3),
                "lambda_rel_max": sig(stoch["matlab_lambda_rel_max"], 3),
                "resid_mean_ours": sig(stoch["matlab_resid_mean_ours"], 3),
                "resid_mean_ref": sig(stoch["matlab_resid_mean_ref"], 3),
                "ref_ratio": sig(stoch["matlab_ref_ratio"], 3),
            },
        },
        "deterministic": {
            "val_euler_mse_threshold": load(
                out, f"{prefix}_det_neutral_hyperparameters"
            )["stop_set"]["val_euler_mse_threshold"],
            "creditor": det("det_creditor"),
            "neutral": det("det_neutral"),
            "debtor": det("det_debtor"),
            "annuity_check": annuity_check,
        },
    }


def mv2020_rbc_continuous(out):
    prefix = "mv2020_rbc_continuous"
    hp = load(out, f"{prefix}_stochastic_hyperparameters")
    stoch = load(out, f"{prefix}_stochastic")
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
            "train_tvc_T": hp["data_set"]["train_tvc_T"],
            "num_train_trajectories": hp["data_set"]["num_train_trajectories"],
            "test_T": hp["data_set"]["test_T"],
            "num_test_trajectories": hp["data_set"]["num_test_trajectories"],
        },
        "stopping": {
            "val_euler_mse_threshold": hp["stop_set"]["val_euler_mse_threshold"],
            "test_euler_mean_abs_threshold": hp["stop_set"][
                "test_euler_mean_abs_threshold"
            ],
            "log_b_tvc_threshold": hp["stop_set"]["log_b_tvc_threshold"],
            "log_k_tvc_threshold": hp["stop_set"]["log_k_tvc_threshold"],
            "max_epochs": hp["stop_set"]["max_epochs"],
            "max_train_time": hp["stop_set"]["max_train_time"],
        },
        "stochastic": {
            "b_0": stoch["b_0"],
            "errors": {
                "test_euler_mean_abs": stats(stoch["test_euler_mean_abs"], 3),
                "log_b_tvc": stats(stoch["log_b_tvc"], 4),
                "log_k_tvc": stats(stoch["log_k_tvc"], 4),
            },
            "timing": {
                "train_time": stats(stoch["train_time"], 3),
                "epochs": stats(stoch["epochs"], 3),
            },
        },
    }


def collect(output_dir: str = ".results"):
    out = pathlib.Path(output_dir)
    payload = prune(
        {
            "_meta": {
                "description": (
                    "Authoritative source for every number embedded in the paper: "
                    "each is selected and rounded to copy/paste significant digits "
                    "here (replication/collect_json.py) and must never be "
                    "recomputed or re-rounded downstream."
                ),
                "output_dir": output_dir,
                "use_float64": load(out, "asset_pricing_sequential_g0")["use_float64"],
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
