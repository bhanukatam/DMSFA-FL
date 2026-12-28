#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../../"
echo '===== E6 CONTROLLED SHOCK FIVE-SEED FULL v4 (5r 3e cand12) ====='
RUN=DMSFA_Experiments/Experiment_06/Code/run_e6_shock_v4.py
for SEED in 42 123 456 789 2026; do
  for ARM in dynamic_control dynamic_shock static_control static_shock; do
    echo "===== E6 seed=$SEED arm=$ARM ====="
    python3 "$RUN" --arm "$ARM" --seed "$SEED" --rounds 5 --epochs 3 \
      --candidate-trainings 12 --shock-start 3 --shock-end 4 --shock-factor .55 \
      --starting-features 23 --device auto --resume
  done
done
python3 DMSFA_Experiments/Experiment_06/Code/aggregate_e6_shock_v4.py \
  --seeds 42 123 456 789 2026 --rounds 5 --epochs 3 --candidate-trainings 12 \
  --shock-start 3 --shock-end 4 --shock-factor .55 \
  --report-dir DMSFA_Experiments/Experiment_06/Results/ControlledShock_v4/Aggregate_5Seeds
