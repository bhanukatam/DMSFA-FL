#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
PY="${PYTHON:-.venv/bin/python}"
SCRIPT=DMSFA_Experiments/Experiment_07/Code/e7_class_prior_calibration_v1.py
for seed in 42 123 456 789 2026; do
  "$PY" "$SCRIPT" --seed "$seed" --resume
done
"$PY" "$SCRIPT" --aggregate-seeds 42 123 456 789 2026
cat DMSFA_Experiments/Experiment_07/Results/SavedModelCalibration_v1/Aggregate_5Seeds/E7_CALIBRATION_5SEED_REPORT.md
