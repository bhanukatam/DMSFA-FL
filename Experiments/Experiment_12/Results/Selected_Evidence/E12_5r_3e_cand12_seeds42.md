# E12 — controlled v4 ablation results (5r_3e_cand12_seeds42)

**Completed variants:** 6 / 6. All variants executed.
**Interpretation:** exploratory validation; not final TEST and not original Eq(18) theoretical minimum-sufficiency validation.

## Means of independently certified client-local results

| variant            |   seeds |   local_f1 |   worst_client_f1 |   global_union_f1 |   mean_features |   violations |   quality_successes |   wall_seconds |
|:-------------------|--------:|-----------:|------------------:|------------------:|----------------:|-------------:|--------------------:|---------------:|
| full               |       1 |    0.45569 |           0.38635 |           0.47377 |            27.5 |            0 |                   0 |        595.358 |
| no_resource        |       1 |    0.46313 |           0.43276 |           0.47814 |            39   |           50 |                   0 |        167.233 |
| no_risk            |       1 |    0.45569 |           0.38635 |           0.47377 |            27.5 |            0 |                   0 |        597.107 |
| no_dynamic         |       1 |    0.43556 |           0.36084 |           0.46681 |            24.2 |            0 |                   0 |        160.568 |
| no_mask_aware      |       1 |    0.45435 |           0.38647 |           0.47174 |            27.5 |            0 |                   0 |        627.126 |
| no_cost_preference |       1 |    0.45569 |           0.38635 |           0.47377 |            27.5 |            0 |                   0 |        613.264 |

The full method is re-run under exactly this protocol; historical v4 results with different candidate budgets or round counts are not used as a control.

## Paired change from full DMSFA-FL v4 (ablation − full)

| Ablation | Paired seeds | Mean Δ Macro-F1 | Student-t 95% CI (absolute Δ) |
|---|---:|---:|---|
| no_resource | 1 | +0.00745 | not available (fewer than 2 seeds) |
| no_risk | 1 | +0.00000 | not available (fewer than 2 seeds) |
| no_dynamic | 1 | -0.02012 | not available (fewer than 2 seeds) |
| no_mask_aware | 1 | -0.00133 | not available (fewer than 2 seeds) |
| no_cost_preference | 1 | +0.00000 | not available (fewer than 2 seeds) |

### Missing or unfinished

None for requested seeds.

### Key constraints and caveats

- All arms use identical initial model architecture, training split, local training seeds, loss and certification protocol.
- `no_resource` allows infeasible masks intentionally; original resource-policy violations are separately counted.
- `no_risk` uses a fixed neutral selection risk 0.5; independent certification still checks original risk-dependent thresholds.
- `no_dynamic` has favorable advance knowledge of the simulated minimum resource cap over the fixed horizon; its mask stays fixed.
- `no_mask_aware` uses valid full-dimension dense FedAvg with masked client inputs.
- `no_cost_preference` removes only v4 feature-cost regularization. It is NOT full removal of the manuscript’s Eq(18) minimum-sufficiency search.
- Five separate matched seeds (and uncertainty intervals) should be included before causal statistical claims.
- The held-out test dataset is not accessed. Absolute quality thresholds must be reported even when none are satisfied.
- Physical IoT inference/network/energy overhead remains outside this experiment.
