#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
PY="${PYTHON:-.venv/bin/python}"
CODE="DMSFA_Experiments/Experiment_07/Code"
echo '==== GLOBAL-ALIGNED MASK REFINEMENT: saved E7, seed42, NO NEW FL TRAINING ===='
"$PY" "$CODE/test_e7_model_aligned_mask_refinement_v1.py"
"$PY" "$CODE/e7_model_aligned_mask_refinement_v1.py" --seed 42 --swaps 2 --remove-pool 5 --add-pool 8 --resume
