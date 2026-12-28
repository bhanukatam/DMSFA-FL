#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
PY="${PYTHON:-.venv/bin/python}"
CODE=DMSFA_Experiments/Experiment_07/Code
ROOT=DMSFA_Experiments/Experiment_07/Results/BinaryMulticlass_v4
echo '===== E7 BINARY/MULTICLASS v4 SEED-42 PILOT (2 rounds, 2 epochs, 6 candidates) ====='
"$PY" "$CODE/test_e7_binary_multiclass_v4.py"
for task in binary multiclass; do
  for method in dmsfa full_fedavg; do
    "$PY" "$CODE/run_e7_binary_multiclass_v4.py" --task "$task" --method "$method" \
      --seed 42 --clients 10 --rounds 2 --epochs 2 --candidate-trainings 6 --resume
  done
done
"$PY" "$CODE/aggregate_e7_binary_multiclass_v4.py" \
  --root "$ROOT" --rounds 2 --epochs 2 --candidate-trainings 6 --clients 10 --seeds 42 \
  --output "$ROOT/Aggregate_Pilot"
