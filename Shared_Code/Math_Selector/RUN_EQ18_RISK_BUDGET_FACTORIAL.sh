#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
PY="$ROOT/.venv/bin/python"
[[ -x "$PY" ]] || PY="python3"
CODE="DMSFA_Experiments/00_IEEE_Targets/Code"
echo '===== SYNTHETIC RISK vs BUDGET FACTORIAL SAFEGUARDS ====='
"$PY" "$CODE/test_eq18_risk_budget_factorial_v1.py"
echo '===== REAL 2x2 FACTORIAL ON SAVED E12 GLOBAL ====='
"$PY" "$CODE/run_eq18_risk_budget_factorial_v1.py" \
  --seed 42 --client-ids 0,1 --state-source e12_final \
  --epochs 2 --candidate-trainings 6 --quality-min 0.40 --quality-max 0.60 \
  --run-name seed42_clients0-1_frozen_e12_2e_cand6 --resume
cat 'DMSFA_Experiments/00_IEEE_Targets/Results/Eq18RiskBudgetFactorial_v1/seed42_clients0-1_frozen_e12_2e_cand6/EQ18_FACTORIAL_REPORT.md'
