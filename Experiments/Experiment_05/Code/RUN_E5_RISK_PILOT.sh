#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
PYTHON="${PYTHON:-python3}"
echo '===== E5 V4 CONTROLLED RISK PILOT ====='
echo 'Simulated resource profiles; risks 0.2, 0.5, 0.8; no FL aggregation; held-out TEST untouched.'
"$PYTHON" DMSFA_Experiments/Experiment_05/Code/test_e5_controlled_risk.py
"$PYTHON" DMSFA_Experiments/Experiment_05/Code/run_e5_controlled_risk.py \
  --seed 42 --epochs 3 --candidate-trainings 12 --resume
"$PYTHON" DMSFA_Experiments/Experiment_05/Code/aggregate_e5_controlled_risk.py
