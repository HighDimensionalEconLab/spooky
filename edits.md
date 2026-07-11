# Edits

Running list of planned/flagged edits from the figure review.

1. **Paper text: recursive BGP hypothesis class changed** — the working-paper draft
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
2. **Fix the asset-pricing notebooks** — TODO: the three notebooks
   (`notebooks/asset_pricing_sequential.qmd`, `_annotated.qmd`, `_lm_annotated.qmd`)
   still mention transversality/TVC, which was removed from the solver and results
   on 2026-07-08 (they may break on render if they read `transversality_residual`),
   and still use the old `\hat{p}` notation instead of `p_theta`. Re-render after
   fixing (`uv run quarto render notebooks`).
3. **Hard initial conditions (R1)** — TODO: add deliberately challenging ICs to the
   IC figure(s), including cases where the method degrades; show failures honestly
   rather than only successes.
4. **Network-size comparison (R2)** — TODO: systematic width/depth sweep
   (e.g. 3×8 → 4×128): accuracy, convergence, stability by size, to quantify the
   marginal benefit of overparameterization. Partial pieces exist (3×32 vs 4×128
   equivalence; the two-input ablation).
5. **Minimum-norm quantification (R2)** — TODO/consider: report solution norms and
   contrast against TVC-violating solutions (e.g. from the weak-inductive-bias
   two-input variant) to make the minimum-norm mechanism measurable.
6. **`mv2020_rbc_discrete_tvc.py`** — keep for now (decided 2026-07-11): the
   TVC-enforcing variant of the discrete MV solver (no-Ponzi penalty row in the
   loss + exact-TVC acceptance gate), counterpart to the main solver where TVC
   holds without enforcement. Revisit whether the paper needs it before
   submission.
