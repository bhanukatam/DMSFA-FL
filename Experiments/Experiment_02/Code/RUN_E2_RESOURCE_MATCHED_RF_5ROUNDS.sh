#!/usr/bin/env bash
set -euo pipefail
# Run from DMSFA-FL project root with .venv activated.
ROOT="DMSFA_Experiments"
RUNNER="$ROOT/Shared_Code/DMSFA_FL_Main_v4_ResourceFair/run_dmsfa_fl.py"
OUT="$ROOT/Experiment_02/Results/ResourceMatched_RF_v4"
TAG="E2_RF_budget_vs_v4_s42"
DIR="$OUT/seed42_5r_3e_balanced_DMSFA_quality_first_v4_RESOURCE_FAIR_${TAG}"
python3 "$RUNNER" \
  --resource-fair-only --seed 42 --rounds 5 --epochs 3 --loss balanced \
  --baseline-features 28 --candidate-trainings 12 --candidate-batch 3 \
  --starting-features 23 --rf-trees 40 --rf-max-depth 16 --rf-min-leaf 2 \
  --qf-w-cost 0.005 --qf-w-deficit 0.75 \
  --output-root "$OUT" --run-tag "$TAG"
python3 "$ROOT/Experiment_02/Code/e2_resource_fair_scorecard.py" --results "$DIR"
