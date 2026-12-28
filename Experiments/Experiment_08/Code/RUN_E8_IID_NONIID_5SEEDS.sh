#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
PY=.venv/bin/python
if [[ ! -x "$PY" ]]; then PY=python3; fi
CODE=DMSFA_Experiments/Experiment_08/Code
printf '\n===== E8 v4 IID vs non-IID 5-SEED FEDERATED STUDY =====\n'
for seed in 42 123 456 789 2026; do
  for regime in iid noniid; do
    echo "===== E8 seed=$seed regime=$regime ====="
    "$PY" "$CODE/run_e8_iid_noniid_v4.py" --regime "$regime" --seed "$seed" \
      --rounds 5 --epochs 3 --candidate-trainings 12 --resume
  done
 done
"$PY" "$CODE/aggregate_e8_iid_noniid_v4.py"
