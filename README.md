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

## License

MIT
