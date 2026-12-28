#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
PY=.venv/bin/python
if [[ ! -x "$PY" ]]; then PY=python3; fi
C=DMSFA_Experiments/Experiment_01/Code
printf '\n===== E1 CURRENT-v4 E12-REUSE EVIDENCE AND AUDIT RECONCILIATION =====\n'
"$PY" "$C/test_e1_v4_reconciliation.py"
"$PY" "$C/reconcile_e1_v4_from_e12.py" --root .
"$PY" "$C/patch_e1_audit_mapping.py" --root .
# Rerun existing read-only 12-experiment audit, retaining its own tests.
bash DMSFA_Experiments/00_IEEE_Targets/Code/RUN_FINAL_12_EXPERIMENT_AUDIT.sh
printf '\n===== E1 V4 REPORT =====\n'
cat DMSFA_Experiments/Experiment_01/Reports/Current_v4_From_E12/E1_V4_VALIDATION_REPORT.md
