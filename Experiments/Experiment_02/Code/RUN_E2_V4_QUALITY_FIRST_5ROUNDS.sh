#!/bin/bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
python3 DMSFA_Experiments/Shared_Code/DMSFA_FL_Main_v4/run_dmsfa_fl.py \
  --all-e2 --compare-quality-first --seed 42 --rounds 5 --epochs 3 \
  --loss balanced --baseline-features 24 --wrapper-evals 90 \
  --rf-trees 40 --rf-max-depth 16 --rf-min-leaf 2 \
  --candidate-trainings 12 --candidate-batch 3 --starting-features 23 \
  --qf-w-cost 0.005 --qf-w-deficit 0.75 \
  --run-tag E2_v4_qualityfirst_s42

python3 DMSFA_Experiments/Experiment_02/Code/e2_v4_quality_first_scorecard.py \
  --results "DMSFA_Experiments/Experiment_02/Results/QualityFirst_v4/seed42_5r_3e_balanced_allE2_quality_first_v4_pairedQualityFirst_E2_v4_qualityfirst_s42"
