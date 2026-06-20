from __future__ import annotations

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
