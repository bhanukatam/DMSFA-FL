# E8 — IID vs non-IID five-seed matched-protocol validation

- Requested seeds: [42, 123, 456, 789, 2026]; **complete pairs: 5/5**.
- Missing arms: [].

| Metric | IID mean | non-IID mean | Difference (non-IID minus IID) |
|---|---:|---:|---:|
| mean_global_validation_client_mask_f1 | 0.52071 | 0.41810 | -0.10262 |
| global_union_macro_f1 | 0.53580 | 0.44279 | -0.09301 |
| mean_independent_local_certification_macro_f1 | 0.51737 | 0.38863 | -0.12874 |
| mean_client_features | 27.56000 | 27.62000 | +0.06000 |
| mean_train_js_divergence_bits | 0.00196 | 0.34051 | +0.33855 |
| mean_train_classes | 33.58000 | 25.54000 | -8.04000 |

- Simulated budget violations: IID **0**, non-IID **0**.
- Absolute quality passes: IID **1**, non-IID **0**.
- Paired difference in fixed-global-validation client-mask F1: **-0.10262**, 95% t-CI **[-0.12156, -0.08367]** (n=5 seeds; exploratory).

**Interpretation:** Both regimes use the same raw TRAIN, train/local-validation pool split, scaler, global validation and model initializer within each seed. Their local selection and certification populations differ by design. Prefer fixed global-validation client-mask F1 for cross-regime quality comparison; the global union is an optimistic deployment reference.
Partitioning here is capacity-balanced Dirichlet label-skew, not naturally observed IoT deployment heterogeneity.
No held-out TEST access. Not an original Eq18 proof or a faithful Fed-FeRe comparison.
**Do not call the E8 five-seed study complete unless all requested paired arms are complete.**
