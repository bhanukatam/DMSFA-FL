# E10 — client-count scalability with v4 federated engine (VALIDATION ONLY)

Requested **5 seeds × 3 client counts**; complete matched seed groups: **5/5**.
Seeds: [42, 123, 456, 789, 2026]; client counts: [5, 10, 20]; non-IID Dirichlet alpha=0.3, 2 rounds, 2 local epochs, 6 selector candidates.
Missing arms: `[]`.

| Client count | Matched seeds | Fixed global-validation client-mask Macro-F1 | Mean features | Train JS divergence (bits) | Host wall time (s) | Simulated violations | Quality successes |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 5 | 0.36142 | 28.60 | 0.29857 | 105.24 | 0 | 0 |
| 10 | 5 | 0.35159 | 28.06 | 0.34051 | 108.16 | 0 | 0 |
| 20 | 5 | 0.29966 | 28.24 | 0.39256 | 111.41 | 0 | 0 |

## Paired seed-wise change in final-round Macro-F1

| Comparison | Mean difference | 95% t-CI (n ≥ 2; exploratory) |
|---|---:|---|
| 10 vs 5 clients | -0.00982 | [-0.05140, +0.03175] |
| 20 vs 5 clients | -0.06176 | [-0.13754, +0.01402] |
| 20 vs 10 clients | -0.05193 | [-0.10160, -0.00227] |

## Complete-seed per-arm results

| Seed | Clients | Macro-F1 | Mean features | JS divergence |
|---:|---:|---:|---:|---:|
| 42 | 5 | 0.37355 | 28.00 | 0.29327 |
| 42 | 10 | 0.36944 | 28.10 | 0.29771 |
| 42 | 20 | 0.32472 | 28.45 | 0.40545 |
| 123 | 5 | 0.33010 | 29.00 | 0.29584 |
| 123 | 10 | 0.35504 | 27.50 | 0.36438 |
| 123 | 20 | 0.36165 | 27.80 | 0.37288 |
| 456 | 5 | 0.32332 | 28.40 | 0.32530 |
| 456 | 10 | 0.34184 | 28.90 | 0.36064 |
| 456 | 20 | 0.24870 | 27.85 | 0.39884 |
| 789 | 5 | 0.37881 | 29.00 | 0.30062 |
| 789 | 10 | 0.32863 | 27.10 | 0.33322 |
| 789 | 20 | 0.24295 | 28.30 | 0.40488 |
| 2026 | 5 | 0.40131 | 28.60 | 0.27782 |
| 2026 | 10 | 0.36302 | 28.70 | 0.34660 |
| 2026 | 20 | 0.32028 | 28.80 | 0.38076 |

## Scope and interpretation

- All comparisons use the **same original TRAIN and global validation set, scaler and initial global MLP within each seed**, verified using E8 manifests. Only the capacity-balanced non-IID partition client count changes.
- **Non-IID label divergence can change with client count.** Consequently a detection-quality difference cannot be attributed solely to the number of clients; statistical heterogeneity and per-client sample sizes are also changing.
- Fixed global-validation client-mask Macro-F1 is the principal comparable result; union-mask Macro-F1 is an optimistic reference, not evidence of deployable client-local quality.
- Timing is wall-clock on the host machine, with candidate retraining and local validation; it is not device-level CPU/energy or a network-latency measurement. Client-count experiments do not simulate real network contention.
- The existing E8 engine handles TRAIN and validation only; **held-out TEST is never read**. No original Eq18 guarantee, fully faithful Fed-FeRe comparison or ≥10% improvement is established.
- This short protocol is an **exploratory scalability study**; do not conflate it with a separately registered 5-round 3-epoch 12-candidate benchmark.
- E8 10-client fallback reused: `[{"seed": 42, "clients": 10, "path": "DMSFA_Experiments/Experiment_08/Results/IID_nonIID_v4/seed42_2r_2e_cand6_alpha0.3_clients10/noniid"}]`.
- Do not label the requested multi-seed study complete unless all seed groups are complete.
