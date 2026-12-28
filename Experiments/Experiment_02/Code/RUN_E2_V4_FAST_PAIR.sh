#!/bin/bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
python3 DMSFA_Experiments/Shared_Code/DMSFA_FL_Main_v4/run_dmsfa_fl.py \
  --compare-quality-first --seed 42 --rounds 2 --epochs 2 \
  --loss balanced --candidate-trainings 12 --candidate-batch 3 \
  --starting-features 23 --qf-w-cost 0.005 --qf-w-deficit 0.75 \
  --output-root DMSFA_Experiments/Experiment_02/Results/QualityFirst_v4 \
  --run-tag v3_vs_v4_fast_pair_s42
