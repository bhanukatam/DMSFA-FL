#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
PY=.venv/bin/python
if [[ ! -x "$PY" ]]; then PY=python3; fi
CODE=DMSFA_Experiments/Experiment_08/Code
printf '\n===== E8 v4 IID vs non-IID PILOT: 2 rounds, 2 epochs, 6 candidates =====\n'
"$PY" "$CODE/test_e8_iid_noniid_v4.py"
for regime in iid noniid; do
  "$PY" "$CODE/run_e8_iid_noniid_v4.py" --regime "$regime" --seed 42 --rounds 2 --epochs 2 --candidate-trainings 6 --resume
 done
"$PY" "$CODE/aggregate_e8_iid_noniid_v4.py" --rounds 2 --epochs 2 --candidate-trainings 6 --seeds 42 \
  --output DMSFA_Experiments/Experiment_08/Results/IID_nonIID_v4/Aggregate_Pilot
