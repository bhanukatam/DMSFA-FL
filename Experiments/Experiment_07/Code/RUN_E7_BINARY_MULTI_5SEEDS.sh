#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
PY="${PYTHON:-.venv/bin/python}"
CODE=DMSFA_Experiments/Experiment_07/Code
ROOT=DMSFA_Experiments/Experiment_07/Results/BinaryMulticlass_v4
echo '===== E7 BINARY/MULTICLASS v4 5-SEED FEDERATED STUDY (5r, 3e, cand12) ====='
for seed in 42 123 456 789 2026; do
  for task in binary multiclass; do
    for method in dmsfa full_fedavg; do
      "$PY" "$CODE/run_e7_binary_multiclass_v4.py" --task "$task" --method "$method" \
        --seed "$seed" --clients 10 --rounds 5 --epochs 3 --candidate-trainings 12 --resume
    done
  done
done
"$PY" "$CODE/aggregate_e7_binary_multiclass_v4.py" --root "$ROOT" \
  --rounds 5 --epochs 3 --candidate-trainings 12 --clients 10 \
  --seeds 42 123 456 789 2026 --output "$ROOT/Aggregate_5Seeds"
