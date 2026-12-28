#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
PY=.venv/bin/python
if [[ ! -x "$PY" ]]; then PY=python3; fi
CODE=DMSFA_Experiments/Experiment_10/Code
printf '\n===== E10 seed-42 5/10/20 pilot consolidation — NO TRAINING =====\n'
"$PY" "$CODE/test_e10_scalability_v4.py"
"$PY" "$CODE/aggregate_e10_scalability_v4.py" \
  --seeds 42 --rounds 2 --epochs 2 --candidate-trainings 6 \
  --output DMSFA_Experiments/Experiment_10/Results/Scalability_v4/Aggregate_Pilot
