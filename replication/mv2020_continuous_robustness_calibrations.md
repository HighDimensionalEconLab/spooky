# MV continuous: deep-parameter robustness calibrations

The editor's core revision demand (JME, 12/12/2025): solve the Mendoza–Villalvazo
model across ~10 ex-ante reasonable parameter sets with the same method and
hyperparameters, no per-set tuning — the model has no steady state, so grid-based
methods cannot be set up reliably when parameters move the ergodic distribution.

All runs: `mv2020_rbc_continuous`, k_0 = 630, b_0 = -100, float64, 3×32 policy net,
128 test trajectories, identical stopping criteria, TVC recorded as confirmation
only (`reject_tvc_violations = false`). Everything not listed stays at MV 2020
baseline values (omega = 1.8461, phi = 0.2579, delta = 0.0880, alpha = 0.5924,
eta = 0.1022, gamma = 0.3054, tau = 0.1686, A_bar = 6.982, p_bar = 1.028,
corr_AR = -0.67).

| # | Description | Robustness value | Baseline value |
|---|---|---|---|
| 1 | Baseline (MV 2020, untouched) | — | — |
| 2 | Patient: discount factor β (with R̄ = 1/β) | 0.94 (R̄ ≈ 1.0638) | 0.92 (R̄ ≈ 1.0870) |
| 3 | Impatient: discount factor β (with R̄ = 1/β) | 0.90 (R̄ ≈ 1.1111) | 0.92 (R̄ ≈ 1.0870) |
| 4 | High shock volatilities σ_A, σ_R, σ_p (×1.5) | 0.0201, 0.0291, 0.0518 | 0.0134, 0.0194, 0.0345 |
| 5 | Low shock volatilities σ_A, σ_R, σ_p (×0.5) | 0.0067, 0.0097, 0.0173 | 0.0134, 0.0194, 0.0345 |
| 6 | High shock persistences ρ_A, ρ_R, ρ_p | 0.75, 0.75, 0.85 | 0.572, 0.537, 0.737 |
| 7 | High risk aversion σ | 3.0 | 2.0 |
| 8 | Lower risk aversion σ | 1.5 | 2.0 |
| 9 | Cheap investment: capital adjustment cost a | 1.5 | 2.75 |
| 10 | Compound stress: σ, a, ρ_p, shock vols | 3.0, 1.5, 0.85, vols ×1.5 | 2.0, 2.75, 0.737, baseline vols |
| (11) | βR̄ ≠ 1 probe: R̄ alone (opt-in, not part of the 10) | 1.075 (βR̄ ≈ 0.989) | 1.0870 (βR̄ = 1) |

Sets 2–3 move the ergodic *location* along the βR̄ = 1 manifold; 4–6 and 9 move the
*spread*; 7–8 shift the bond distribution via precautionary savings; 10 compounds
them. Set 11 deliberately breaks the annuity structure the architecture's identity
init relies on — boundary-mapping, reported separately if run.

Runner: `replication/mv2020_rbc_continuous_deep_parameters_robustness.py`.
