#!/bin/bash
# Run from anywhere; exits without overwriting previous results.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
python3 DMSFA_Experiments/Shared_Code/DMSFA_FL_Main_v3/run_dmsfa_fl.py \
  --all-e1 --compare-formulations --seed 42 --rounds 2 --epochs 2 \
  --loss balanced --candidate-trainings 12 --candidate-batch 3 \
  --starting-features 23 --baseline-features 20 \
  --run-tag E1_v3_paired_seed42_smoke
python3 DMSFA_Experiments/Shared_Code/DMSFA_FL_Main_v3/summarize_results.py --experiment 1
