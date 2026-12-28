#!/usr/bin/env bash
# Five-round matched six-arm v4 ablation, seed 42 by default. Separate from fast pilot.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/../../../"
SEED="${E12_SEED:-42}"
RUNNER="DMSFA_Experiments/Experiment_12/Code/run_e12_ablation.py"
for VARIANT in full no_resource no_risk no_dynamic no_mask_aware no_cost_preference; do
  echo "===== E12 FULL $VARIANT seed $SEED ====="
  python3 "$RUNNER" --variant "$VARIANT" --seed "$SEED" \
    --rounds 5 --epochs 3 --candidate-trainings 12 \
    --starting-features 23 --candidate-batch 3 --loss balanced \
    --device auto --resume
 done
python3 DMSFA_Experiments/Experiment_12/Code/aggregate_e12.py \
  --rounds 5 --epochs 3 --candidate-trainings 12 --seeds "$SEED"
