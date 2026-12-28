# E5 — controlled risk sensitivity, DMSFA v4 (validation only)

Same model initializer, TRAIN, disjoint SELECTION/CERTIFICATION, simulated resource budget and training seed at each risk.
This is an **isolated selector-policy sensitivity test**, not a multi-round FL experiment or original Eq18 proof.

| Risk rho | Required Macro-F1 | Clients | Selected features | Certified Macro-F1 | Quality successes | Simulated budget violations |
|---:|---:|---:|---:|---:|---:|---:|
| 0.2 | 0.54 | 10 | 29.00 | 0.40987 | 0/10 | 0 |
| 0.5 | 0.60 | 10 | 29.00 | 0.40987 | 0/10 | 0 |
| 0.8 | 0.66 | 10 | 29.00 | 0.40987 | 0/10 | 0 |

**Selected mask transitions across adjacent risk levels:** 0/20 client transitions.

A risk-varying target is not itself evidence of risk-responsive feature masks or achieved minimum sufficiency.
Risk inputs were supplied experimentally; no real-world risk estimator was trained.
Resource budgets are simulated, not physical CPU/RAM/energy/network measurements.
No held-out TEST data used. No Fed-FeRe or ≥10% claim.
