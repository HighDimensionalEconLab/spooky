from __future__ import annotations

import json
import pathlib

import jsonargparse
import pandas as pd


def ensemble(func, n_seeds, start_seed=0, options=None):
    # Run `func` (a jsonargparse-compatible experiment returning (results_dict,
    # extra_dict)) over the seeds start_seed .. start_seed + n_seeds - 1, forcing
    # an explicit seed into each call so the ensemble is reproducible. `options`
    # is a JSON-compatible dict of overrides (nested dataclass args allowed).
    #
    # Returns:
    #   results_df: one row per seed (seeds 0.. for the default start_seed) with
    #               the scalar results plus a "seed" column.
    #   frames:     dict mapping each DataFrame key in extra_dict to the per-seed
    #               frames concatenated, with a "seed" column added.
    options = options or {}
    parser = jsonargparse.ArgumentParser(exit_on_error=False)
    parser.add_function_arguments(func)

    rows = []
    frames: dict[str, list[pd.DataFrame]] = {}
    for seed in range(start_seed, start_seed + n_seeds):
        cfg = parser.parse_object({**options, "seed": seed})
        results, extra = func(**parser.instantiate(cfg).as_dict())
        rows.append({**results, "seed": seed})
        for key, value in extra.items():
            if isinstance(value, pd.DataFrame):
                frames.setdefault(key, []).append(value.assign(seed=seed))

    results_df = pd.DataFrame(rows)
    frames_df = {key: pd.concat(dfs, ignore_index=True) for key, dfs in frames.items()}
    return results_df, frames_df


def summary_stats(series):
    # median / mean / std / 10th / 90th percentile across seeds (q10..q90 is the
    # "chain width" reported in the paper).
    return {
        "median": float(series.median()),
        "mean": float(series.mean()),
        "std": float(series.std()),
        "q10": float(series.quantile(0.1)),
        "q90": float(series.quantile(0.9)),
    }


# Per-seed result columns aggregated into the experiment JSON (those present are used).
SUMMARY_METRICS = [
    "interpolation_abs_relative_price_error",
    "test_abs_relative_price_error",
    "interpolation_euler_mean_abs",
    "test_euler_mean_abs",
    "interpolation_bubble_mse",
    "bubble_mse",
    "transversality_residual",
    "epochs",
    "train_time",
    "learned_g",
    "rescale_weight",
    "rescale_rel_error",
    "rescale_bias",
]


def save_experiment(name, results_df, frames, output_dir, meta):
    # Write the per-seed dataframes as parquet and a JSON of the scalar summary
    # statistics (the paper numbers + stopping criteria). All files are named
    # asset_pricing_sequential_<name>* so they sort together.
    out = pathlib.Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    prefix = f"asset_pricing_sequential_{name}"
    results_df.to_parquet(out / f"{prefix}_results.parquet")
    for key, df in frames.items():
        df.to_parquet(out / f"{prefix}_{key}.parquet")

    scalars = {
        "experiment": name,
        **meta,
        "n_accepted": int(results_df["solution_accepted"].sum()),
        "frac_accepted": float(results_df["solution_accepted"].mean()),
        **{
            m: summary_stats(results_df[m])
            for m in SUMMARY_METRICS
            if m in results_df.columns
        },
    }
    (out / f"{prefix}.json").write_text(json.dumps(scalars, indent=2))
