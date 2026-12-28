#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
PYTHON="${PYTHON:-python3}"
RUNNER="DMSFA_Experiments/Experiment_02/Code/run_fedfere_gru_snapshot.py"
REPORTER="DMSFA_Experiments/Experiment_02/Code/aggregate_fedfere_gru_snapshot.py"
echo '===== PAPER-INSPIRED SNAPSHOT GRU PILOT ====='
echo 'NOT paper reproduction. One time step. CICIoT2023 TRAIN/SELECTION/CERT only.'
"$PYTHON" DMSFA_Experiments/Experiment_02/Code/test_fedfere_gru_snapshot.py
"$PYTHON" "$RUNNER" --mode global_budget_cap --seed 42 \
  --rounds 5 --epochs 3 --gru-hidden 256 --gru-layers 2 \
  --threshold-quantile 0.30 --with-reference --resume
"$PYTHON" "$REPORTER" --seeds 42
