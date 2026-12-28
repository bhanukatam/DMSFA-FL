#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
PY=.venv/bin/python
if [[ ! -x "$PY" ]]; then PY=python3; fi
for f in \
  DMSFA_Experiments/00_IEEE_Targets/Code/eq18_constrained_selector_v1.py \
  DMSFA_Experiments/00_IEEE_Targets/Code/run_eq18_single_client_integration.py \
  DMSFA_Experiments/Shared_Code/DMSFA_FL_Main_v4_ResourceFair/dmsfa_core.py; do
  if [[ ! -f "$f" ]]; then echo "Missing required earlier module: $f" >&2; exit 2; fi
done
printf '\n===== SYNTHETIC MULTICLIENT GATE + AGGREGATION CHECK =====\n'
"$PY" DMSFA_Experiments/00_IEEE_Targets/Code/test_eq18_multiclient_one_round.py
printf '\n===== REAL CICIoT2023: TWO CLIENTS, ONE FROZEN GLOBAL, ONE ROUND =====\n'
"$PY" DMSFA_Experiments/00_IEEE_Targets/Code/run_eq18_multiclient_one_round.py \
  --seed 42 --client-ids 0,1 --round-index 0 --state-source e12_final \
  --epochs 2 --candidate-trainings 6 --quality-min 0.40 --quality-max 0.60 \
  --run-name seed42_clients0-1_e12_final_relaxed_2e_cand6 --resume
OUT=DMSFA_Experiments/00_IEEE_Targets/Results/Eq18MultiClientOneRound_v1/seed42_clients0-1_e12_final_relaxed_2e_cand6
printf '\n===== TWO-CLIENT RESULTS =====\n'
cat "$OUT/EQ18_MULTICLIENT_REPORT.md"
