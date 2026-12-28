# E9 — mask-aware versus dense aggregation: E12 v4 supporting analysis

**Matched completed seeds:** 5/5 ([42, 123, 456, 789, 2026]).
**Protocol:** 5 rounds, 3 local epochs, 12 candidates; same v4 model and masked 39-input tensors; validation only.

| Arm | Final local-cert Macro-F1 | Global union F1 (optimistic) | Mean features | Method wall s | Quality successes (all rounds) | Simulated violations |
|---|---:|---:|---:|---:|---:|---:|
| `full` | 0.45539 | 0.47927 | 27.46 | 620.2 | 0 | 0 |
| `no_mask_aware` | 0.45468 | 0.47781 | 27.46 | 627.4 | 0 | 0 |

**Mask-aware (`full`) − dense FedAvg (`no_mask_aware`) paired final Macro-F1:** +0.00071; exploratory 95% t-CI [-0.00183, +0.00325].
Paired differences by seed: 42: +0.00133, 123: +0.00106, 456: -0.00069, 789: -0.00174, 2026: +0.00359.

Feature masks differed between the two regimes in **119/250** matching client-rounds. Since global states diverge, downstream masks may also diverge: do not interpret the paired effect as an isolated one-step aggregator weight effect.

**Implementation comparison:** `full` uses v4 input-row mask-aware FC1 parameter aggregation while `no_mask_aware` uses ordinary same-dimensional sample-weighted FedAvg. Both retain masked local inputs and dense, shape-compatible 39-input MLP state tensors; there is no averaging of incompatible tensor shapes.

**Not yet a complete official E9 study:** E12 does not log the aggregation operator’s isolated execution time or actual serialized per-round upload/download volumes. Whole-method wall time is not isolated aggregation time. No measured network traffic or energy. Communication benefits must not be claimed from this report. The design also does not include a distinct third aggregation baseline beyond the two E12 arms.

Held-out TEST untouched. No original Eq18 proof and no Fed-FeRe head-to-head in E9.

### Output files
- `E9_final_seed_metrics.csv` and `E9_round_metrics.csv` — matched endpoint and convergence metrics
- `E9_mask_differences.csv` — descriptive same-round mask differences
- `E9_cert_macro_f1_by_round.png` — convergence plot

### Missing requested data
None.
