# Reference parameter sets

Committed FiPIT exports for the two default Mendoza–Villalvazo (RED 2020)
cases (`grids.npz` / `values.npz` / `metadata.json`), loadable from Python with
plain `numpy` and no MATLAB. The `mv_red_2020_rbc.py` solve compares against
`mv2020_rbc_default`.

- `mv2020_rbc_default` — unconstrained / RBC case (`pKappa = 1.1`)
- `mv2020_ss_default` — sudden-stop case (`pKappa = 0.2`)

See `../README.md` for regenerating these from MATLAB `.mat` files via
`export.py`.
