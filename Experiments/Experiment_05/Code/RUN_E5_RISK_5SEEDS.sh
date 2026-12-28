#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
PYTHON="${PYTHON:-python3}"
echo '===== E5 V4 CONTROLLED RISK FIVE-SEED STUDY ====='
for seed in 42 123 456 789 2026; do
  "$PYTHON" DMSFA_Experiments/Experiment_05/Code/run_e5_controlled_risk.py \
    --seed "$seed" --epochs 3 --candidate-trainings 12 --resume
done
"$PYTHON" DMSFA_Experiments/Experiment_05/Code/aggregate_e5_controlled_risk.py
