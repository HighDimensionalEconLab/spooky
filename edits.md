# Edits

Changes on this branch affecting the paper and its replication.

- `mv2020_rbc_reference/regenerate_reference.sh` now wipes the work dir and requires
  the journal's baseline RBC solver `Table2a2bCol1/mainFiPIt_RBC_2.m`, so a fresh
  download is the only source of files and a missing solver fails loudly.
- Regenerated `mv2020_rbc_reference.npz` on that solver's 60-point capital grid. The
  reference Euler residual mean falls to 2.77e-5 from 3.17e-5 and `matlab.ref_ratio`
  moves 0.157 -> 0.179; the discrete solve itself is unchanged.
- Top-level README: full replication is ~10 minutes cold / ~7 warm, not ~8 / ~5.
- `replication/README.md` no longer lists the non-core extras run by
  `generate_extra_results.sh`.
- Updated notebooks to match the current solvers and replication settings.
