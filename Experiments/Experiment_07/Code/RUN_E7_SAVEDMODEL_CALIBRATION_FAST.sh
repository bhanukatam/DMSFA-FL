#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
PY="${PYTHON:-.venv/bin/python}"
SCRIPT=DMSFA_Experiments/Experiment_07/Code/e7_class_prior_calibration_v1.py
"$PY" "$SCRIPT" --seed 42 --resume
cat DMSFA_Experiments/Experiment_07/Results/SavedModelCalibration_v1/seed42_matched_originalE7_5r3e12c/E7_CALIBRATION_REPORT.md
