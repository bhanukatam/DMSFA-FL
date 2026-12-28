# E7 — binary and original multiclass, v4 vs full-feature FedAvg (VALIDATION ONLY)

- Requested seeds: `[42, 123, 456, 789, 2026]`; **complete four-arm groups 5/5**.
- Missing arms: `[]`.

- Methods: `dmsfa` uses the **unchanged E12 v4** selector and mask-aware aggregation; `full_fedavg` uses all 39 inputs, no selector, ordinary FedAvg, and may violate simulated client caps.
- Binary: `BENIGN` versus `ATTACK` (all other original source labels). Multiclass: original source labels, no grouping or merging.
- Exact same original client train/validation split, fitted scaler and shared input/hidden initialization across tasks and methods within each seed; binary 2-output and multiclass original-class output heads are necessarily different.
- **Never directly compare binary and multiclass Macro-F1 as an effect size:** they solve different tasks.
- Macro-F1 is the unweighted mean of fixed-global-validation per-client-mask Macro-F1, with a fixed complete class inventory for each task. Union-mask metrics are not primary.

| Task | Method | Mean mask Macro-F1 | Seed SD | Accuracy | Macro precision | Macro recall | Weighted F1 | Balanced accuracy | Mean features | Host wall time (s) | Budget violations | Quality successes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| binary | dmsfa | 0.63868 | 0.01110 | 0.96329 | 0.66896 | 0.63045 | 0.95727 | 0.63045 | 24.78 | 603.06 | 0 | 129 |
| binary | full_fedavg | 0.68373 | 0.01815 | 0.96574 | 0.75121 | 0.65127 | 0.96158 | 0.65127 | 39.00 | 50.66 | 250 | 130 |
| multiclass | dmsfa | 0.45686 | 0.00186 | 0.55442 | 0.53211 | 0.50268 | 0.50795 | 0.50268 | 27.46 | 633.19 | 0 | 0 |
| multiclass | full_fedavg | 0.48476 | 0.00638 | 0.57722 | 0.56333 | 0.52581 | 0.53574 | 0.52581 | 39.00 | 51.66 | 250 | 0 |

## Within-task paired comparisons

| Task | DMSFA − full-feature FedAvg Macro-F1 | Exploratory paired 95% CI |
|---|---:|---|
| binary | -0.04504 | [-0.06475, -0.02534] |
| multiclass | -0.02791 | [-0.03444, -0.02137] |

## Binary detection errors

| Method | False-positive rate (benign mistaken for attack) | False-negative rate (attacks missed as benign) |
|---|---:|---:|
| dmsfa | 0.72728 | 0.01181 |
| full_fedavg | 0.68672 | 0.01074 |

## Lowest-recall original multiclass attack labels (DMSFA, exploratory)

| Original attack label | Mean recall | Mean F1 | Mean global-validation support |
|---|---:|---:|---:|
| `DDOS-TCP_FLOOD` | 0.00052 | 0.00104 | 1339.0 |
| `UPLOADING_ATTACK` | 0.00111 | 0.00220 | 180.0 |
| `MIRAI-GREIP_FLOOD` | 0.00930 | 0.01830 | 1499.0 |
| `DOS-SYN_FLOOD` | 0.01201 | 0.02359 | 1411.0 |
| `RECON-OSSCAN` | 0.02537 | 0.03941 | 1491.0 |
| `BACKDOOR_MALWARE` | 0.03284 | 0.04356 | 461.0 |
| `COMMANDINJECTION` | 0.08740 | 0.15153 | 773.0 |
| `RECON-PINGSWEEP` | 0.14512 | 0.14261 | 324.0 |

**Critical controls:** Labels are mapped only after original-class local validation is split into disjoint selection and certification data. No held-out TEST data is read. Global validation is reporting only, not hyperparameter tuning or model selection.
**Limitations:** Binary and multiclass have different objective/loss/head dimensions. Full-feature FedAvg avoids costly feature-selection search and is not resource-feasible by design. This is not a Fed-FeRe comparison, original Eq18 proof, physical resource saving, or final held-out TEST claim.
**Do not claim the five-seed study complete unless all requested four-arm seed groups are present and verified.**
