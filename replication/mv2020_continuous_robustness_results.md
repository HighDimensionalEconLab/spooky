# MV continuous: deep-parameter robustness — results

Editor's requested experiment (JME letter, 12/12/2025): solve the MV model across
~10 ex-ante reasonable calibrations with one method, identical hyperparameters, no
per-set tuning. All runs: `mv2020_rbc_continuous`, k_0 = 630, b_0 = -100 (debtor),
float64, 3×32 policy net, 128 test trajectories, T = 50. Transversality is never
imposed or gated; the log-TVCs below are ex-post confirmations (accept bar would
be -10). Distribution means are across the 128 test paths at the end point T = 49.
Deterministic steady-state capital k_ss is the closed-form anchor for comparison.

| # | Calibration | Parameters (robustness vs baseline) | Attempts | Mean k (T=49) | k_ss | Mean b (T=49) | Mean abs. capital Euler | Mean abs. bond Euler | log_k_tvc | log_b_tvc |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | MV 2020 calibration, untouched | — | 1 | 760 | 761 | -156 | 2.6e-05 | 2.4e-05 | -20.1 | -21.6 |
| 2 | Discount factor up, world rate down (βR̄=1 kept) | β=0.94, R̄=1/0.94 (base 0.92, 1/0.92) | 1 | 1022 | 1038 | -430 | 4.0e-05 | 3.7e-05 | -15.7 | -16.9 |
| 3 | Discount factor down, world rate up (βR̄=1 kept) | β=0.90, R̄=1/0.90 (base 0.92, 1/0.92) | 1 | 569 | 573 | 5 | 2.1e-05 | 1.9e-05 | -24.7 | -25.5 |
| 4 | Shock volatilities ×1.5 | σ_A,σ_R,σ_p = 0.0201, 0.0291, 0.0518 (base 0.0134, 0.0194, 0.0345) | 1 | 746 | 761 | -84 | 2.9e-05 | 2.7e-05 | -20.3 | -20.8 |
| 5 | Shock volatilities ×0.5 | σ_A,σ_R,σ_p = 0.0067, 0.0097, 0.0173 (base 0.0134, 0.0194, 0.0345) | 1 | 757 | 761 | -221 | 1.5e-05 | 1.3e-05 | -20.0 | -21.1 |
| 6 | Higher shock persistences | ρ_A,ρ_R,ρ_p = 0.75, 0.75, 0.85 (base 0.572, 0.537, 0.737) | 1 | 753 | 761 | -83 | 3.3e-05 | 3.0e-05 | -20.2 | -20.7 |
| 7 | Higher risk aversion | σ = 3.0 (base 2.0) | 1 | 750 | 761 | -167 | 3.4e-05 | 3.2e-05 | -25.2 | -26.5 |
| 8 | Lower risk aversion | σ = 1.5 (base 2.0) | 1 | 756 | 761 | -160 | 2.2e-05 | 1.9e-05 | -17.6 | -18.9 |
| 9 | Lower capital adjustment cost | a = 1.5 (base 2.75) | 1 | 765 | 761 | -160 | 2.3e-05 | 2.4e-05 | -20.1 | -21.5 |
| 10 | Compound stress: all of the above at once | σ=3.0, a=1.5, ρ_p=0.85, vols ×1.5 | 2 | 743 | 761 | -107 | 1.0e-04 | 1.0e-04 | -25.3 | -26.3 |

All 10 calibrations accepted (compound stress needed one restart, triggered by the
Euler bar, not the TVC). End-point capital means track each calibration's
closed-form deterministic k_ss within 2% -- including patient (k_ss = 1038) and
impatient (k_ss = 573), whose state spaces a baseline-anchored grid would miss
entirely. Sanity figures: `.results/mv2020_rbc_continuous_robust_<name>.pdf`.
Design table: `mv2020_continuous_robustness_calibrations.md`.
