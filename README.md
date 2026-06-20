# spooky

**Spooky Boundaries at a Distance: Inductive Bias and Dynamic Macroeconomic Models**

Examples:

1.  `mv_red_rbc_2020.py`, the
unconstrained (RBC) Mendoza–Villalvazo (RED 2020) small open economy
  - Solves the original paper's $\mathbb{R}^2 \times 2^3$ parameterization.
  - Generates solutions from paper's matlab code, and compares the policy error to our implementation
2. `mv_red_2020_rbc_continuous.py`, continuous state version of the
unconstrained (RBC) Mendoza–Villalvazo (RED 2020) small open economy
  - Solves the continuouis version of the model wwith $\mathbb{R}^2 \times \mathbb{R}^3$ instead of $\mathbb{R}^2 \times 2^3$.
  - The continuous process for the exogenous state variables is derived from the paper's original AR(1) processes.
3. `growth_sequential.py`, deterministic sequence-space optimal-growth example
  - Solves directly for the time path `t -> k_t` with fixed Euler time indices.
  - Supports contiguous training grids, sparse training grids, positive TFP growth,
    and the butterfly production variant.
4. `asset_pricing_sequential.py`, deterministic sequence-space asset-pricing example
  - Solves directly for the time path `t -> p_t` with fixed pricing-equation time
    indices.
  - Reports the closed-form fundamental price, bubble, relative price error, and
    transversality diagnostic.


, solved
with the gram-form Levenberg–Marquardt optimizer from
[`nlls-gram`](https://pypi.org/project/nlls-gram/)

## Replication

1. (Optional): Run matlab scripts to regenerate the MV RED 2020 reference solutions.
2. (Optinoal):  `uv sync` to install dependences, then activation of the local `.venv`, or prepend all python calls with `uv run`
3. Discrete RBC:    `uv run python mv_red_2020_rbc.py`
4. Continuous RBC:  `uv run python mv_red_2020_rbc_continuous.py`

Reference MATLAB solutions live in `mv_red_2020_reference/` (the originals under
`original_matlab_code/`); the discrete run compares against
`param_sets/mv2020_rbc_default`.

### Generating figures

The scripts in `figures/` run a solver with default arguments, save a
`results.json`, and produce comparable trajectory figures. With `--movie` they
also render a training-step MP4 (a portable ffmpeg ships via the
`imageio-ffmpeg` dependency, so no system install is needed).

```
uv run python figures/mv_red_2020_rbc_figures.py              # trajectories + shocks figures + results.json
uv run python figures/mv_red_2020_rbc_figures.py --movie      # + training-step MP4
uv run python figures/mv_red_2020_rbc_continuous_figures.py [--movie]
uv run python figures/mv_red_2020_rbc_deterministic_figures.py [--movie]   # 3 cases; k/b/c/mpk.mp4
uv run python figures/growth_sequential_figures.py            # sequence-space growth trajectories + errors
uv run python figures/growth_sequential_figures.py --movie    # + training-step MP4
uv run python figures/growth_sequential_figures.py --train_t_values=0,1,2,4,6,8,12,16,20,24,29
uv run python figures/growth_sequential_figures.py --g=0.02 --k_0=0.5
uv run python figures/growth_sequential_figures.py --a=0.5 --b_1=3.0 --b_2=2.5 --k_0=0.5
uv run python figures/growth_sequential_figures.py --optimizer=adam
uv run python figures/asset_pricing_sequential_figures.py
uv run python figures/asset_pricing_sequential_figures.py --movie
uv run python figures/asset_pricing_sequential_figures.py --train_t_values=0,1,2,4,6,8,12,16,20,24,29
uv run python figures/asset_pricing_sequential_figures.py --g=0.02 --c=0.0
uv run python figures/asset_pricing_sequential_figures.py --optimizer=adam
```

The stochastic scripts split the static figures into a square `trajectories.png`
(the economic variables `k`, `b`, `c`, `MPK`, with `MPK` carrying a dashed
reference at its steady state `1/β − 1 + δ`) and a square `shocks.png` (the three
shocks); the training-step MP4 lays all of them out in one square grid. The
deterministic script writes one figure/movie per variable (`k`, `b`, `c`, `mpk`)
overlaying the three cases. Outputs land in `.results/<name>/`; `--movie` adds the
videos.

## License

MIT
