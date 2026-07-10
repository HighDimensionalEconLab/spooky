# Edits

Running list of planned/flagged edits from the figure review.

1. **Remove the butterfly example with positive growth** — DONE 2026-07-08: the
   `growth_sequential_butterfly_g_positive` experiment and its figure are removed
   from the replication driver and figures script; `butterfly_g0` (200 ICs) stays.
   Context for the removal: with the 3×32 network it landed at 43 correct / 3
   wrong / 4 non-converged of 50 ICs.
2. **Butterfly recursive is not needed** — DONE 2026-07-08: fully removed from the
   replication pipeline (`butterfly_grid` + `--butterfly` flag deleted from
   `replication/growth_recursive.py`, `fig_butterfly_trajectories` + flag deleted
   from `replication/growth_recursive_figures.py`, flags dropped from
   `generate_all_results.sh`/`.ps1`, stale `.results` files removed). The core
   solver's dormant kinked-production support stays (shared model machinery, only
   active if a/b_1/b_2 are passed; no paper experiment passes them).
3. **Remove the recursive policy-function plots** — DONE 2026-07-08: `fig_policy`
   and the `g0_policy` / `g_positive_policy` PDFs removed from
   `replication/growth_recursive_figures.py`. The `*_policy_df.parquet` data is
   still written by the driver (data only, no figure).
4. **Paper text: recursive BGP hypothesis class changed** — the working-paper draft
   (spooky-boundaries.pdf, BGP recursive section) describes the policy network as

   $$k'_\theta(k, z) \equiv z \cdot \mathrm{NN}\!\left(\tfrac{k}{z},\, z;\, \theta\right),$$

   i.e. two inputs, with $z$ retained so homogeneity is only encouraged. The code
   now implements the exactly homothetic (univariate) variant flagged in the
   draft's footnote:

   $$k'_\theta(k, z) \equiv z \cdot k_{\mathrm{scale}} \cdot
   \mathrm{softplus}\!\left(\mathrm{NN}\!\left(\tfrac{\kappa - \kappa_0}{\kappa_0};\,
   \theta\right)\right), \qquad \kappa = \tfrac{k}{z},\quad
   \kappa_0 = \tfrac{k_0}{z_0},$$

   so the single input is the detrended state normalized by the initial condition
   only (no steady-state or solution information), and homogeneity of degree one in
   $(z, k)$ holds exactly by construction. The revised text needs to replace the
   two-input description with this one.
5. **Fix the asset-pricing notebooks** — TODO: the three notebooks
   (`notebooks/asset_pricing_sequential.qmd`, `_annotated.qmd`, `_lm_annotated.qmd`)
   still mention transversality/TVC, which was removed from the solver and results
   on 2026-07-08 (they may break on render if they read `transversality_residual`),
   and still use the old `\hat{p}` notation instead of `p_theta`. Re-render after
   fixing (`uv run quarto render notebooks`).
6. **[PRIORITY] MV across ~10 parameter sets (editor's core demand)** — TODO: solve
   the MV model under ~10 ex-ante reasonable structural parameterizations with the
   same method and hyperparameters, no per-run tuning ("effortlessly"), and report
   acceptance / Euler / TVC-confirmation across all of them. Motivation (editor's
   email 12/12/2025): MV has no steady state, so grid-based methods can't be set up
   reliably when parameters move the ergodic distribution. Infrastructure (ensemble
   runner + certification tables) is already in place.
7. **Hard initial conditions (R1)** — TODO: add deliberately challenging ICs to the
   IC figure(s), including cases where the method degrades; show failures honestly
   rather than only successes.
8. **Network-size comparison (R2)** — TODO: systematic width/depth sweep
   (e.g. 3×8 → 4×128): accuracy, convergence, stability by size, to quantify the
   marginal benefit of overparameterization. Partial pieces exist (3×32 vs 4×128
   equivalence; the two-input ablation).
9. **Minimum-norm quantification (R2)** — TODO/consider: report solution norms and
   contrast against TVC-violating solutions (e.g. from the weak-inductive-bias
   two-input variant) to make the minimum-norm mechanism measurable.
