# DMSFA-FL — current-v4 12-experiment scientific evidence audit

**Audit scope:** local saved Markdown reports only. Read-only source and SHA-256 checks. This script never loads the training, validation or held-out TEST datasets, imports training code, or runs an experiment. The report does **not** independently verify source-code correctness, statistics, or the mathematical Eq. (18) implementation.

**Source reports present:** 12/12 experiment categories (E1 v4 evidence is reused from E12 rather than independent E1 training; E9 needs two complementary source reports). **Presence is not scientific completeness.**

**E9 complementary CPU operator report:** FOUND (`DMSFA_Experiments/Experiment_09/Reports/OperatorMicrobenchmark_v4/E9_OPERATOR_REPORT.md`). This is distinct from the five-seed E12 E9 ablation report.

| Experiment | Evidence classification from current project | Primary source |
|---|---|---|
| E01 | CURRENT-v4 FIVE-SEED VALIDATION SUPPORTING; FINAL TEST AND BASELINES PENDING | FOUND |
| E02 | PARTIAL / HEAD-TO-HEAD GOAL NOT MET | FOUND |
| E03 | VALIDATION FIVE-SEED, TARGET INFEASIBLE | FOUND |
| E04 | VALIDATION FIVE-SEED, SIMULATED RESOURCES | FOUND |
| E05 | VALIDATION FIVE-SEED, NO RISK MASK RESPONSE | FOUND |
| E06 | RESOURCE-SHOCK FIVE-SEED COMPLETE; RISK SHOCK MISSING | FOUND |
| E07 | VALIDATION FIVE-SEED, IMPORTANT QUALITY FAILURES | FOUND |
| E08 | FIVE-SEED IID/NON-IID COMPLETE; BASELINES MISSING | FOUND |
| E09 | FIVE-SEED ABLATION + OFFLINE OPERATOR BENCHMARK; INCONCLUSIVE BENEFIT | FOUND |
| E10 | FIVE-SEED SHORT-PROTOCOL EXPLORATORY COMPLETE | FOUND |
| E11 | FIVE-SEED HOST/INFERENCE + OFFLINE CODEC, DEPLOYMENT PARTIAL | FOUND |
| E12 | SIX-ARM FIVE-SEED VALIDATION; EQUALITY/RISK/QUALITY LIMITATIONS | FOUND |

## Full official-objective gap ledger

- **E01:** Current v4 five-seed E12 full-arm local-certification report is verified; historical v3 is separate. No independent E1 repetition, final TEST or faithful original Fed-FeRe baseline; absolute quality target unmet.
- **E02:** FFS, BFE and GA under one fair protocol not verified; same-MLP Fed-FeRe-style adaptation is not original GRU Fed-FeRe. ≥10% relative gain unproven.
- **E03:** Bounded K grid found no quality-target-feasible candidate; no proof of minimal sufficiency or final TEST.
- **E04:** Capacity inputs are proxy profiles; client CPU/peak RAM/energy are not physically measured.
- **E05:** Risk targets vary, but selected masks and F1 did not change across tested risk levels; 0/150 quality passes.
- **E06:** Resource shock verified with simulated budget; no independently controlled risk shock, physical switching overhead or Eq18 guarantee.
- **E07:** Both tasks trail full-feature FedAvg, benign false alarms high, rare attack recall low; final TEST pending.
- **E08:** Controlled IID vs label-skew comparison ran; official centralized, local-only and FedAvg baselines not included.
- **E09:** Macro-F1 advantage CI crosses zero; operator slower on synthetic CPU input; no actual saved wire traffic or deployed sparse codec.
- **E10:** 2r/2e/6-candidate protocol, non-IID skew changes with client count; physical network and joint resource-profile scaling not established.
- **E11:** No measured device energy, on-wire bytes, stage-resolved client peak RAM or deployed sparse-model advantage.
- **E12:** 0 Eq18 quality-target successes; no-risk identical; no-cost-preference is not full minimum-sufficiency removal; sensitivity grid not all jointly verified.

## E12 strict ablation completeness check

- Expected 5 seeds × 6 variants = **30 distinct runs**.
- Exact five-seed CSV: `DMSFA_Experiments/Experiment_12/Reports/ControlledAblation_v4/E12_5r_3e_cand12_seeds42-123-456-789-2026.csv`.
- Found: **True**; records: **30**; exact six-arm 5×6 coverage: **True**.
- Missing arms: none.

## Sources still needing verification or authoritative path

None; all configured primary sources found.

## Publication gates — still open

1. Original manuscript Figure 1, Eq. (18), Eq. (34), quality/resource/risk semantics and code must be audited line-by-line; do not silently substitute a redesigned architecture.
2. Original base paper Fed-FeRe (temporal GRU) has **not** been faithfully reproduced with matched data/protocol. The target ≥10% **relative** improvement in paired Macro-F1 remains unproven.
3. Official E2 FFS/BFE/GA and E8 centralized/local-only/FedAvg comparisons need explicit verified evidence; E6 controlled risk shocks and E12 true minimum-sufficiency ablation remain gaps.
4. E3 and E12 cannot claim a minimum feature set satisfying absolute risk-dependent quality when quality targets are not met. E5 no-risk response is an important negative result.
5. Five-seed validation is not final held-out TEST performance. Earlier historical studies already exposed a test set, so a genuinely independent final evaluation needs documented provenance and a frozen protocol.
6. Physical peak RAM, energy, actual serialized/transmitted bytes, and embedded deployment must not be inferred from proxy budgets, offline codecs or host MPS timing. E9 operator CPU microbenchmark is not end-to-end network speed.
7. Report negative findings and confidence intervals; no E6 switching improvement should be called free of search overhead, and no E7 96% binary accuracy should hide benign false-positive failures.

**Audit verdict: NOT YET PAPER-READY for all original SCI claims.** Some five-seed experiment protocols have complete executed arms, but several official scientific objectives and deployment measurements remain unmet. No rerun is initiated by this audit.
