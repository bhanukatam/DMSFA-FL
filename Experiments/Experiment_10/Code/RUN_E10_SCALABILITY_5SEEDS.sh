#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
PY=.venv/bin/python
if [[ ! -x "$PY" ]]; then PY=python3; fi
CODE=DMSFA_Experiments/Experiment_10/Code
E8CODE=DMSFA_Experiments/Experiment_08/Code
OUTROOT=DMSFA_Experiments/Experiment_10/Results/Scalability_v4
E8ROOT=DMSFA_Experiments/Experiment_08/Results/IID_nonIID_v4
printf '\n===== E10 5 SEEDS × 5/10/20 CLIENTS — 2r 2e cand6 nonIID α=0.3 =====\n'
"$PY" "$CODE/test_e10_scalability_v4.py"
for seed in 42 123 456 789 2026; do
  for n in 5 10 20; do
    path="$OUTROOT/seed${seed}_2r_2e_cand6_alpha0.3_clients${n}/noniid"
    fallback="$E8ROOT/seed${seed}_2r_2e_cand6_alpha0.3_clients10/noniid"
    if [[ "$n" == 10 && ! -d "$path" && -f "$fallback/RUN_COMPLETE.txt" ]]; then
      echo "REUSE matching completed E8 10-client arm: $fallback"
      continue
    fi
    echo "===== E10 seed=$seed clients=$n ====="
    "$PY" "$E8CODE/run_e8_iid_noniid_v4.py" \
      --regime noniid --clients "$n" --seed "$seed" \
      --rounds 2 --epochs 2 --candidate-trainings 6 --alpha 0.3 \
      --output-root "$OUTROOT" --resume
  done
done
"$PY" "$CODE/aggregate_e10_scalability_v4.py" \
  --rounds 2 --epochs 2 --candidate-trainings 6 \
  --output "$OUTROOT/Aggregate_5Seeds"
