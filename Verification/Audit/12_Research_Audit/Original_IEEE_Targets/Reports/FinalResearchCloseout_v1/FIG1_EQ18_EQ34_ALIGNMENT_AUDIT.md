# Figure 1 / Eq. 18 / Eq. 34 — DMSFA-FL current-v4 code alignment audit

**Scope:** read-only source inspection against the supplied Q1 manuscript. This is a static structural audit, **not** independent mathematical verification, a code correctness proof or a new experiment. No TRAIN/validation/TEST data are opened.

**Manuscript:** Original user-uploaded DMSFA-FL Q1 manuscript (PDF), Fig. 1, Eq. 3/6/17/18/19/34/40/41; PDF SHA-256 `ffc296a54434f44de7cb2644859d6d1f23c634d97cd76cafede328517c62c8d1`.
**Local PDF:** not supplied.

**Code checks found:** 19/19; source checks are patterns anchored to the files/lines below, **not** pass/fail for manuscript compliance.

## Main scientific verdict

1. **Fig. 1 topology has recognizable software components:** client preprocessing, simulated resource/risk inputs, dynamic selector, masked local MLP training, mask-aware FC1 aggregation and round-to-round global model updates. The resource monitor and risk estimator are **synthetic schedules**, not operational IoT sensors.
2. **Eq. (18) NOT satisfied by the E12 v4 selection policy:** the manuscript specifies **minimize C(S)** subject to **F1(S) ≥ target**, modeled budget and cardinality bounds. `quality_first_formulation.py` instead maximizes a score containing F1, cost penalty and risk-weighted quality-deficit penalty. It can return `quality_deficient_resource_feasible_quality_first` and a model update even when the hard quality condition fails.
3. **Eq. (34) is present only in a different selector:** `dmsfa_core.select_retrained()` ranks candidate additions by retrained marginal quality gain divided by feature cost. E12 explicitly imports and invokes `select_quality_first_retrained()`, **not** that Eq. (34) selector. The Eq. (34) branch is bounded and does not prove global optimality or infeasibility.
4. **The generic main runner has three formulations:** `original`, `revised` and `quality_first`; the CLI default is `revised`. E12 overrides that choice and calls the quality-first implementation directly. A grep showing both imports in main does **not** imply both are used in E12.
5. **No hardware resource guarantee or original Fed-FeRe advantage:** default feature cost 1.0, synthetic capacities/risk, dense tensors and unmeasured network/energy must stay separate from physical performance claims.

## Source-linked evidence ledger

| Manuscript/code issue | Source location | Audit classification |
|---|---|---|
| Fig. 1 — local data preprocessing | `DMSFA_Experiments/Shared_Code/DMSFA_FL_Main_v4_ResourceFair/run_dmsfa_fl.py:64` | **IMPLEMENTED_STRUCTURE** — Client validation is partitioned before selector/certification; actual raw IoT traffic acquisition is not deployed. |
| Fig. 1 / Eq. 3 — client resources | `DMSFA_Experiments/Shared_Code/DMSFA_FL_Main_v4_ResourceFair/dmsfa_core.py:105` | **PROXY_ONLY** — Resource availability is deterministic simulated CPU/memory/energy/bandwidth, not sensed device measurements. |
| Fig. 1 — operational attack risk | `DMSFA_Experiments/Shared_Code/DMSFA_FL_Main_v4_ResourceFair/dmsfa_core.py:115` | **PROXY_ONLY** — Risk is a deterministic synthetic schedule, not an operational detector calibrated on observed traffic. |
| Eq. 6 — required risk-dependent quality | `DMSFA_Experiments/Shared_Code/DMSFA_FL_Main_v4_ResourceFair/dmsfa_core.py:132` | **FORMULA_PRESENT** — Q_req=risk*(Qmax-Qmin)+Qmin exists; E5 showed no mask response to tested risk changes. |
| Eq. 17 — budget constraint | `DMSFA_Experiments/Shared_Code/DMSFA_FL_Main_v4_ResourceFair/quality_first_formulation.py:79` | **MODELED_HARD_BUDGET** — Candidate cost is checked against a scalar modeled budget, not measured hardware limits. |
| Eq. 18 — hard quality feasibility | `DMSFA_Experiments/Shared_Code/DMSFA_FL_Main_v4_ResourceFair/quality_first_formulation.py:144` | **NOT_ENFORCED** — Soft-selector can return an update/mask marked quality_deficient when F1 < target; this is not an Eq. 18 satisfying solution. |
| Eq. 18 — minimum processing cost | `DMSFA_Experiments/Shared_Code/DMSFA_FL_Main_v4_ResourceFair/quality_first_formulation.py:22` | **OBJECTIVE_MISMATCH** — Quality-first utility with cost and deficit penalties is not argmin modeled cost over quality-sufficient feasible masks. |
| Eq. 19 — Kmin/Kmax cardinality | `DMSFA_Experiments/Shared_Code/DMSFA_FL_Main_v4_ResourceFair/quality_first_formulation.py:79` | **IMPLEMENTED_STRUCTURE** — Cardinality checked for evaluated candidates; does not ensure detection quality. |
| Eq. 34 — marginal gain per cost | `DMSFA_Experiments/Shared_Code/DMSFA_FL_Main_v4_ResourceFair/dmsfa_core.py:299` | **ALTERNATE_ONLY** — The legacy bounded select_retrained applies gain/cost, not the selector directly invoked by E12. |
| E12 actual selector call | `DMSFA_Experiments/Experiment_12/Code/run_e12_ablation.py:94` | **USES_SOFT_SELECTOR** — E12 all six arms invoke quality-first retrained selector. |
| Fig. 1 — local IDS training | `DMSFA_Experiments/Shared_Code/DMSFA_FL_Main_v4_ResourceFair/dmsfa_core.py:162` | **IMPLEMENTED_STRUCTURE** — Dense MLP uses multiplication-masked 39-input tensors, not dimension-pruned inference. |
| Fig. 1 / Eq. 40–41 — mask-aware aggregation | `DMSFA_Experiments/Shared_Code/DMSFA_FL_Main_v4_ResourceFair/dmsfa_core.py:197` | **IMPLEMENTED_STRUCTURE** — FC1 columns aggregated only across clients selecting the feature; shared tensors still aggregated densely. |
| Fig. 1 — iterative global model | `DMSFA_Experiments/Experiment_12/Code/run_e12_ablation.py:180` | **IMPLEMENTED_STRUCTURE** — E12 has actual federated rounds with state aggregation. |
| Independent local certification | `DMSFA_Experiments/Experiment_12/Code/run_e12_ablation.py:108` | **IMPLEMENTED_STRUCTURE** — Certification uses the client X_cert split; report is validation only. |
| E12 declares Eq18 limitation | `DMSFA_Experiments/Experiment_12/Code/run_e12_ablation.py:167` | **EXPLICITLY_DISCLOSED** — E12 manuscript-alignment limitation is already acknowledged in run metadata. |
| Main runner selector branch | `DMSFA_Experiments/Shared_Code/DMSFA_FL_Main_v4_ResourceFair/run_dmsfa_fl.py:331` | **ALTERNATE_AVAILABLE** — Main runner supports alternate Eq34 bounded selector via original formulation branch. |
| Main runner default configuration | `DMSFA_Experiments/Shared_Code/DMSFA_FL_Main_v4_ResourceFair/run_dmsfa_fl.py:506` | **DEFAULT_IS_REVISED** — Calling main without --formulation does not use the original Eq34 branch or v4 quality_first branch. |
| Feature-cost calibration | `DMSFA_Experiments/Shared_Code/DMSFA_FL_Main_v4_ResourceFair/dmsfa_core.py:122` | **PROXY_ONLY** — Default feature costs are 1.0 each absent calibration: selecting fewer is not proven physical resource savings. |
| E12 data loading | `DMSFA_Experiments/Experiment_12/Code/run_e12_ablation.py:148` | **VALIDATION_DESIGN** — E12 calls shared TRAIN/validation loader; held-out TEST not used by the shown E12 read_data path. |

## Proposed next action (not executed)

Freeze a *separate* manuscript-aligned research branch; preserve existing v4/E1–E12 artifacts unchanged. Implement and test a constrained feasible-first selector: if any evaluated candidate meets target and modeled budget, choose lowest-cost among them; otherwise label the bounded search **quality-unmet / not proven infeasible**. Apply Eq. (34) rank to marginal gain per cost where appropriate, with deterministic tie-breaking, cost-calibration records and independent certification. Test with tiny exhaustively enumerable synthetic tasks before large FL runs.

Do **not** automatically label any mask “minimum-sufficient” just because it passed the hard threshold: bounded greedy search does not establish the global minimum over the full feasible set.

## Outstanding manual checks

Check actual model update ordering against Fig. 1; audit manifest/code hashes for all saved runs; review full risk-policy semantics, per-stage resource accounting, mask-aware numerical aggregation and classifier seed control; compare Eq. (18) and Eq. (34) against the exact version of the manuscript used for submission. None of these are certified by text-pattern matching.

## Evidence guardrails

- E12 quality-target successes: **0** in the completed five-seed study; zero successes ≠ proven global infeasibility.
- E5 observed no risk-responsive mask changes under its tested conditions.
- Fig. 1 architectural similarity does not establish mathematical/physical fidelity.
- Existing E2 “Fed-FeRe-style” MLP and sequence-length-one GRU are **not** verified reproductions of original Fed-FeRe.
- No completed run, checkpoint, training script, model state or original paper was modified.
