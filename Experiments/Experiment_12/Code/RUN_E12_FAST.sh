#!/usr/bin/env bash
# Short controlled six-arm E12 pilot; NOT publication-scale E12 evidence.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/../../../"
SEED="${E12_SEED:-42}"
ROUNDS="${E12_ROUNDS:-2}"
EPOCHS="${E12_EPOCHS:-2}"
CAND="${E12_CANDIDATES:-6}"
RUNNER="DMSFA_Experiments/Experiment_12/Code/run_e12_ablation.py"
for VARIANT in full no_resource no_risk no_dynamic no_mask_aware no_cost_preference; do
  echo "===== E12 $VARIANT ====="
  python3 "$RUNNER" --variant "$VARIANT" --seed "$SEED" \
    --rounds "$ROUNDS" --epochs "$EPOCHS" --candidate-trainings "$CAND" \
    --starting-features 23 --candidate-batch 3 --loss balanced \
    --device auto --resume
 done
python3 DMSFA_Experiments/Experiment_12/Code/aggregate_e12.py \
   --rounds "$ROUNDS" --epochs "$EPOCHS" --candidate-trainings "$CAND" --seeds "$SEED"
