#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
PYTHON="${PYTHON:-python3}"
echo '===== E3 V4 BOUNDED MINIMUM-SUFFICIENCY PILOT ====='
echo 'Same saved 5-round v4 MLP checkpoint; fixed-K grid; TRAIN/SELECTION/CERT only; TEST untouched.'
"$PYTHON" DMSFA_Experiments/Experiment_03/Code/test_e3_feasibility_v4.py
"$PYTHON" DMSFA_Experiments/Experiment_03/Code/run_e3_feasibility_v4.py \
  --seed 42 --state-source v4_final --epochs 3 --candidate-trainings 12 --resume
"$PYTHON" DMSFA_Experiments/Experiment_03/Code/aggregate_e3_feasibility_v4.py
