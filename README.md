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

## Exploring the models

Self-contained driver notebooks for every example — the sequence-space and
recursive growth models, the asset-pricing example, and the discrete and
continuous MV (RED 2020) RBC — live under `notebooks/` (see
[`notebooks/README.md`](notebooks/README.md)). Each runs a solver with default
arguments, plots the standard diagnostics (trajectory fans, shocks, policy /
error panels), and embeds a short inline training video.

The paper's replication figures are produced by the replication pipeline (see
[`replication/README.md`](replication/README.md)).

## License

MIT
