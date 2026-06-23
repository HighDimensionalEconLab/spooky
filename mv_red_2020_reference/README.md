# MATLAB FiPIT reference

Reference solution for the `mv_red_2020` RBC example, computed with the
Mendoza–Villalvazo (RED 2020) FiPIT MATLAB code. The discrete RBC solve
(`mv_red_2020_rbc.py`) compares its trained policy against this on the visited
states.

- `mv2020_rbc_reference.npz` — the committed reference (RBC case, `pKappa = 1.1`,
  non-binding collateral constraint). Holds only the 7 arrays the comparison uses
  (`k_grid`, `b_grid`, `prod_grid`, `intrate_gross_grid`, `price_grid`, `q`,
  `lambda_grid`), in the repo's Python shock order. Loadable with plain `numpy`.
- `export.py` — extracts that `.npz` from a MATLAB FiPIT `.mat` solution.
- `regenerate_reference.sh` — end-to-end regeneration (download → solve → extract).

## We do not redistribute the RED code

The Mendoza–Villalvazo (RED 2020) FiPIT package is **not** licensed for
redistribution, so it is not committed here (`original_matlab_code/` is
git-ignored). It is downloaded on demand from the journal archive (Review of
Economic Dynamics, Computer Codes 19-424) by the regeneration script. Cite:
Mendoza & Villalvazo (2020), "FiPIt: A simple, fast global method for solving
models with two endogenous states & occasionally binding constraints", *Review of
Economic Dynamics* 37.

## Regenerating the reference (needs MATLAB + internet)

```bash
bash mv_red_2020_reference/regenerate_reference.sh
```

It downloads the RED package, applies two edits to the downloaded `mainFiPItNew.m`
(a portable MFiles path, and `pKappa = 1.1` for the RBC case), runs it headless in
MATLAB, and rebuilds `mv2020_rbc_reference.npz`. Set `MATLAB_BIN` to override the
MATLAB executable (default: `/Applications/MATLAB_R2026a.app/bin/matlab`, else
`matlab` on `PATH`).
