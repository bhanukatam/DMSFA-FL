#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../../"
echo '===== E6 SIMULATED RESOURCE SHOCK, SEED 42, 3r 2e cand6 ====='
python3 DMSFA_Experiments/Experiment_06/Code/test_e6_shock_v4.py
RUN=DMSFA_Experiments/Experiment_06/Code/run_e6_shock_v4.py
for ARM in dynamic_control dynamic_shock static_control static_shock; do
  echo "===== E6 seed42 $ARM ====="
  python3 "$RUN" --arm "$ARM" --seed 42 --rounds 3 --epochs 2 \
    --candidate-trainings 6 --shock-start 2 --shock-end 2 --shock-factor .55 \
    --starting-features 23 --device auto --resume
done
python3 DMSFA_Experiments/Experiment_06/Code/aggregate_e6_shock_v4.py \
  --seeds 42 --rounds 3 --epochs 2 --candidate-trainings 6 \
  --shock-start 2 --shock-end 2 --shock-factor .55 \
  --report-dir DMSFA_Experiments/Experiment_06/Results/ControlledShock_v4/Aggregate_Pilot
