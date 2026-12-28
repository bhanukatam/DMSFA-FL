#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
PYTHON="${PYTHON:-python3}"
echo '===== E4 V4 CONTROLLED RESOURCE PROFILES — FIVE SEEDS ====='
for seed in 42 123 456 789 2026; do
  echo "===== E4 SEED ${seed} ====="
  "$PYTHON" DMSFA_Experiments/Experiment_04/Code/run_e4_resource_profiles_v4.py \
    --seed "$seed" --state-source v4_final --epochs 3 --candidate-trainings 12 --resume
done
"$PYTHON" DMSFA_Experiments/Experiment_04/Code/aggregate_e4_resource_profiles_v4.py
