#!/usr/bin/env bash
set -euo pipefail
# Optional, AFTER seed42 full result. Skip completed trials and preserve files.
ROOT="DMSFA_Experiments"
RUNNER="$ROOT/Shared_Code/DMSFA_FL_Main_v5_ResourceSwap/run_dmsfa_fl.py"
OUT="$ROOT/Experiment_02/Results/ResourceSwap_v5"
for SEED in 123 456 789 2026; do
  TAG="E2_v5_full_s${SEED}"
  DIR="$OUT/seed${SEED}_5r_3e_balanced_DMSFA_quality_first_v4_V5_RESOURCE_SWAP_${TAG}"
  if [[ -f "$DIR/RUN_COMPLETE.txt" ]]; then
    echo "Skipping already completed seed $SEED: $DIR"
  elif [[ -e "$DIR" ]]; then
    echo "ERROR: Seed $SEED output exists but is incomplete; inspect it manually: $DIR" >&2
    exit 1
  else
    python3 "$RUNNER" \
      --v5-e2 --seed "$SEED" --rounds 5 --epochs 3 --loss balanced \
      --baseline-features 28 --candidate-trainings 12 --candidate-batch 3 \
      --starting-features 23 --rf-trees 40 --rf-max-depth 16 --rf-min-leaf 2 \
      --qf-w-cost 0.005 --qf-w-deficit 0.75 \
      --output-root "$OUT" --run-tag "$TAG"
  fi
  python3 "$ROOT/Experiment_02/Code/e2_v5_scorecard.py" --results "$DIR"
done
