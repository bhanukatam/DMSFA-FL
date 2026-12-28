#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
PYTHON="${PYTHON:-python3}"
RUNNER="DMSFA_Experiments/Experiment_02/Code/run_fedfere_gru_snapshot.py"
REPORTER="DMSFA_Experiments/Experiment_02/Code/aggregate_fedfere_gru_snapshot.py"
echo '===== 5 SEED EXPLORATORY ONE-STEP GRU ====='
for SEED in 42 123 456 789 2026; do
  "$PYTHON" "$RUNNER" --mode global_budget_cap --seed "$SEED" \
    --rounds 5 --epochs 3 --gru-hidden 256 --gru-layers 2 \
    --threshold-quantile 0.30 --with-reference --resume
done
"$PYTHON" "$REPORTER"
