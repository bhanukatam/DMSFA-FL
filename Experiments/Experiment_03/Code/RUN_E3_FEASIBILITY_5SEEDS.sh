#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
PYTHON="${PYTHON:-python3}"
echo '===== E3 V4 BOUNDED FEASIBILITY FIVE-SEED REPLICATION ====='
for seed in 42 123 456 789 2026; do
  "$PYTHON" DMSFA_Experiments/Experiment_03/Code/run_e3_feasibility_v4.py \
    --seed "$seed" --state-source v4_final --epochs 3 --candidate-trainings 12 --resume
done
"$PYTHON" DMSFA_Experiments/Experiment_03/Code/aggregate_e3_feasibility_v4.py
