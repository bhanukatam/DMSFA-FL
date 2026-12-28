#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
PY=.venv/bin/python
if [[ ! -x "$PY" ]]; then PY=python3; fi
CODE=DMSFA_Experiments/00_IEEE_Targets/Code
printf '\n===== EQ18 ONE CLIENT, ONE ROUND: VALIDATION ONLY =====\n'
"$PY" "$CODE/test_eq18_constrained_selector_v1.py"
"$PY" "$CODE/test_eq18_single_client_integration.py"
"$PY" "$CODE/test_eq18_end_to_end_fixture.py"
"$PY" "$CODE/run_eq18_single_client_integration.py" \
  --seed 42 --client-id 0 --round-index 0 --state-source fresh \
  --epochs 2 --candidate-trainings 6 --resume
cat DMSFA_Experiments/00_IEEE_Targets/Results/Eq18SingleClient_v1/seed42_client0_round1_fresh_2e_cand6/EQ18_SINGLE_CLIENT_REPORT.md
