#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
PY="${PYTHON:-.venv/bin/python}"
CODE="DMSFA_Experiments/Experiment_07/Code"
for SEED in 42 123 456 789 2026; do
  "$PY" "$CODE/e7_model_aligned_mask_refinement_v1.py" --seed "$SEED" --swaps 2 --remove-pool 5 --add-pool 8 --resume
done
"$PY" "$CODE/aggregate_e7_model_aligned_refinement_v1.py"
