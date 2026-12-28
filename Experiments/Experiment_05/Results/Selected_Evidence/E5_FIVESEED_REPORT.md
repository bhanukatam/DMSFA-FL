# E5 controlled-risk study — aggregation

Complete seeds: **5/5** — [42, 123, 456, 789, 2026]
Missing seeds: **[]**

| Supplied risk | Target | Client cases | Mean features | Client certification Macro-F1 | Target successes | Budget violations |
|---:|---:|---:|---:|---:|---:|---:|
| 0.2 | 0.54 | 50 | 29.90 | 0.41747 | 0 | 0 |
| 0.5 | 0.60 | 50 | 29.90 | 0.41747 | 0 | 0 |
| 0.8 | 0.66 | 50 | 29.90 | 0.41747 | 0 | 0 |

Mask transitions changed: **0/100**.
Fixed initial global model, single local training snapshot, no federation aggregation.
No held-out TEST use. Supplied risk is not a trained risk estimator.
This experiment does not prove original Eq18 minimum sufficient quality or original Fig-1 risk estimator.
Five-seed report should only be called complete if all requested seeds are complete.
