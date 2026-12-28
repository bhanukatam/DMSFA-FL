#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
PY="${PYTHON:-.venv/bin/python}"
CODE="DMSFA_Experiments/Experiment_07/Code"
ROOT="DMSFA_Experiments/Experiment_07/Results/FocalTrainingPilot_v1"
"$PY" "$CODE/test_e7_focal_training_v1.py"
for LOSS in balanced focal; do
  for METHOD in dmsfa full_fedavg; do
    "$PY" "$CODE/e7_focal_training_pilot_v1.py" \
      --loss "$LOSS" --method "$METHOD" \
      --seed 42 --rounds 2 --epochs 2 --candidate-trainings 6 \
      --clients 10 --device auto --resume
  done
done
"$PY" "$CODE/summarize_e7_focal_pilot_v1.py" --root "$ROOT" --seed 42 --rounds 2 --epochs 2 --candidate-trainings 6 --clients 10
