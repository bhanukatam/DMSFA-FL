# E6 — controlled simulated resource shock, v4 (VALIDATION ONLY)

Complete matched seeds: **5/5**; requested: [42, 123, 456, 789, 2026]; missing arms: **0**.
Simulated availability multiplied by **0.55×** during rounds **3–4** in shock arms; control arms use original E12 schedule.
5 FL rounds, 3 local epochs, 12 candidate trainings; risk schedule unchanged. TEST never read.

| Arm | Final independent local-cert Macro-F1 | Final mean features | Method host wall s | Quality successes across rounds | Simulated budget violations |
|---|---:|---:|---:|---:|---:|
| dynamic_control | 0.45539 | 27.46 | 615.6 | 0 | 0 |
| dynamic_shock | 0.45185 | 27.46 | 618.4 | 0 | 0 |
| static_control | 0.36866 | 13.20 | 164.5 | 0 | 0 |
| static_shock | 0.36866 | 13.20 | 161.8 | 0 | 0 |

**Matched dynamic shock minus control**, final local certification Macro-F1: -0.00355; CI [-0.00704, -0.00005] (exploratory).
**Matched static shock minus control**, final Macro-F1: +0.00000; CI [+0.00000, +0.00000] (exploratory).
**Difference of paired changes** (dynamic minus static): -0.00355; CI [-0.00704, -0.00005] (exploratory).

Immediate shock-onset selected-mask divergence, dynamic shock vs control: **50/50 client cases**.
At shock onset, dynamic shock − dynamic control mean selected features: **-12.14**.
At first recovery round, dynamic shock − dynamic control mean selected features: **+0.00**.
Pre-shock matched masks across shock/control arms: **identical** (difference records: 0).

## Round-by-round response
| Round | Dynamic control F1 | Dynamic shock F1 | Control features | Shock features | Client masks different at same round |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.41747 | 0.41747 | 29.90 | 29.90 | 0/50 |
| 2 | 0.43293 | 0.43293 | 28.22 | 28.22 | 0/50 |
| 3 | 0.44089 | 0.37053 | 26.54 | 14.40 | 50/50 |
| 4 | 0.43183 | 0.36874 | 24.00 | 13.20 | 50/50 |
| 5 | 0.45539 | 0.45185 | 27.46 | 27.46 | 32/50 |

## Interpretation boundaries
- This is a controlled **simulated resource shock**: CPU, memory, energy, bandwidth input fractions are changed together; no physical client or real resource measurements.
- The original E12 v4 feature selector, MLP, loss, risk schedule, local training and mask-aware aggregation are reused unchanged. Only simulated resource inputs are altered.
- Both static arms select their first-round masks under an intentionally conservative **known future shocked-budget minimum** and freeze them. This is an oracle static comparator; it is not a deployment-realistic forecasting method.
- The dynamic-vs-static comparison remains a **policy package** comparison; selected feature counts, training costs and global model trajectories differ.
- Paired shocked-vs-control changes within each strategy are stronger intervention evidence, but neither validates Eq18 mathematical optimality nor guarantees absolute quality.
- Mask switching does not itself establish that the quality target is met or that physical switching overhead is low. Method wall time includes all selector retraining.
- This study uses federation and independent client certification; the held-out TEST is never accessed. No original Fed-FeRe/≥10% claim.
