#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
PYTHON="${PYTHON:-python3}"
echo '===== E4 V4 CONTROLLED RESOURCE PROFILES — SEED 42 ====='
echo 'R1–R4 simulated CPU/memory/energy/bandwidth; frozen E12 checkpoint, independent CERT, held-out TEST untouched.'
"$PYTHON" DMSFA_Experiments/Experiment_04/Code/test_e4_resource_profiles_v4.py
"$PYTHON" DMSFA_Experiments/Experiment_04/Code/run_e4_resource_profiles_v4.py \
  --seed 42 --state-source v4_final --epochs 3 --candidate-trainings 12 --resume
"$PYTHON" DMSFA_Experiments/Experiment_04/Code/aggregate_e4_resource_profiles_v4.py
