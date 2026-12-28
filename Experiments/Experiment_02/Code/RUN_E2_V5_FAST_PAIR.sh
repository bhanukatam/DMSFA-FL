#!/usr/bin/env bash
set -euo pipefail
# Run in DMSFA-FL project root with .venv active.
ROOT="DMSFA_Experiments"
RUNNER="$ROOT/Shared_Code/DMSFA_FL_Main_v5_ResourceSwap/run_dmsfa_fl.py"
OUT="$ROOT/Experiment_02/Results/ResourceSwap_v5"
TAG="E2_v5_fast_s42"
DIR="$OUT/seed42_2r_2e_balanced_DMSFA_quality_first_v4_V5_RESOURCE_SWAP_${TAG}"
python3 "$RUNNER" \
  --v5-e2 --seed 42 --rounds 2 --epochs 2 --loss balanced \
  --baseline-features 28 --candidate-trainings 12 --candidate-batch 3 \
  --starting-features 23 --rf-trees 40 --rf-max-depth 16 --rf-min-leaf 2 \
  --qf-w-cost 0.005 --qf-w-deficit 0.75 \
  --output-root "$OUT" --run-tag "$TAG"
python3 "$ROOT/Experiment_02/Code/e2_v5_scorecard.py" --results "$DIR"
