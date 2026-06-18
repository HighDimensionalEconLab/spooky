import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")  # headless backend for all figure scripts (set before pyplot)


# Dump a results dict to <out_dir>/results.json, coercing numpy scalars/bools/arrays
# (the solvers return a mix of python and numpy values).
def save_results_json(results, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    def coerce(o):
        if isinstance(o, np.bool_):
            return bool(o)
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(f"not JSON serializable: {type(o)}")

    with open(out_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2, default=coerce)


# Point matplotlib at a portable ffmpeg from the imageio-ffmpeg pip package (no
# system install), falling back to a system ffmpeg on the PATH.
def setup_ffmpeg():
    try:
        import imageio_ffmpeg

        matplotlib.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        matplotlib.rcParams["animation.ffmpeg_path"] = "ffmpeg"


# Low-alpha per-trajectory lines for one column, used by both the static plots and
# make_movie. steps=True draws step functions (the discrete chain's visited shock
# levels); hline adds a dashed reference line; label tags only the first line so a
# legend shows one entry per group.
def draw_paths(ax, df, col, color=None, steps=False, hline=None, label=None):
    color = "C0" if color is None else color
    first = True
    for _, g in df.groupby("trajectory"):
        g = g.sort_values("t")
        ax.plot(
            g["t"],
            g[col],
            color=color,
            alpha=0.25,
            drawstyle="steps-post" if steps else "default",
            label=label if first else None,
        )
        first = False
    if hline is not None:
        ax.axhline(hline, color="k", linestyle="--", linewidth=1.0, alpha=0.7)


# Near-square (rows, cols) for n panels: cols = ceil(sqrt(n)), rows = ceil(n/cols).
def grid_dims(n):
    ncols = int(np.ceil(np.sqrt(n)))
    nrows = int(np.ceil(n / ncols))
    return nrows, ncols


# Static square-grid figure: one subplot per panel laid out near-square. groups is a
# list of (label, color, df); panels a list of {col, label, hline?, steps?}. A legend
# (one entry per group) is drawn when there is more than one group.
def plot_static(groups, panels, out_path, title=None):
    import matplotlib.pyplot as plt

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nrows, ncols = grid_dims(len(panels))
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(4.2 * ncols, 3.4 * nrows), squeeze=False
    )
    flat = axes.ravel()
    multi = len(groups) > 1
    for ax, panel in zip(flat, panels):
        for label, color, df in groups:
            draw_paths(
                ax,
                df,
                panel["col"],
                color=color,
                steps=panel.get("steps", False),
                hline=panel.get("hline"),
                label=label if multi else None,
            )
        ax.set_xlabel("t")
        ax.set_ylabel(panel.get("label", panel["col"]))
    if multi:
        leg = flat[0].legend(fontsize=8)
        for lh in leg.legend_handles:
            lh.set_alpha(1.0)
    for ax in flat[len(panels) :]:
        ax.set_visible(False)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


# One shared multi-panel MP4 animated over training steps, panels laid out in a
# near-square grid. groups is a list of (label, color, df); each df is a per-step
# recorder DataFrame with a "frame" column (or a static one, treated as a single
# frame). panels is a list of {col, label, hline?, steps?}. Limits are fixed
# (anchored on the converged final frame) so the panes don't jump; uneven groups
# clamp to their last frame.
def make_movie(groups, panels, out_path, fps=12):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter, FuncAnimation

    setup_ffmpeg()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    def n_frames_of(df):
        return int(df["frame"].max()) + 1 if "frame" in df.columns else 1

    n_frames = max(n_frames_of(df) for _, _, df in groups)
    multi = len(groups) > 1

    def final_frame(df):
        if "frame" in df.columns:
            return df[df["frame"] == int(df["frame"].max())]
        return df

    # Fixed y/x limits per panel, anchored on the converged (final) frame so the
    # panes don't jump yet stay readable -- the untrained early transients (which
    # blow b far off the manifold) clip in from off-screen as the policy converges,
    # instead of dominating a global min/max range.
    ylims, xlims = [], []
    for panel in panels:
        vals = np.concatenate(
            [final_frame(df)[panel["col"]].to_numpy() for _, _, df in groups]
        )
        lo, hi = float(np.nanmin(vals)), float(np.nanmax(vals))
        if panel.get("hline") is not None:
            lo, hi = min(lo, panel["hline"]), max(hi, panel["hline"])
        pad = 0.15 * (hi - lo) if hi > lo else (abs(hi) * 0.15 + 1.0)
        ylims.append((lo - pad, hi + pad))
        tvals = np.concatenate([df["t"].to_numpy() for _, _, df in groups])
        xlims.append((float(tvals.min()), float(tvals.max())))

    n = len(panels)
    nrows, ncols = grid_dims(n)
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(4.2 * ncols, 3.4 * nrows), squeeze=False
    )
    flat = axes.ravel()
    panel_axes = flat[:n]
    for ax in flat[n:]:
        ax.set_visible(False)

    def render(frame_idx):
        for ax, panel, ylim, xlim in zip(panel_axes, panels, ylims, xlims):
            ax.clear()
            for label, color, df in groups:
                if "frame" in df.columns:
                    sub = df[df["frame"] == min(frame_idx, int(df["frame"].max()))]
                else:
                    sub = df
                draw_paths(
                    ax,
                    sub,
                    panel["col"],
                    color=color,
                    steps=panel.get("steps", False),
                    hline=panel.get("hline"),
                    label=label if multi else None,
                )
            ax.set_ylim(*ylim)
            ax.set_xlim(*xlim)
            ax.set_xlabel("t")
            ax.set_ylabel(panel.get("label", panel["col"]))
        if multi:
            leg = panel_axes[0].legend(loc="upper right", fontsize=8)
            for lh in leg.legend_handles:
                lh.set_alpha(1.0)
        return []

    anim = FuncAnimation(fig, render, frames=n_frames, blit=False)
    anim.save(str(out_path), writer=FFMpegWriter(fps=fps))
    plt.close(fig)
