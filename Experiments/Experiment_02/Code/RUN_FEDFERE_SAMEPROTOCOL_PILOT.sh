#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
echo '===== SAME-PROTOCOL FEDFERE-STYLE PILOT ====='
echo 'Validation only. Same E12 MLP/backbone; not original paper GRU.'
python3 DMSFA_Experiments/Experiment_02/Code/test_fedfere_sameprotocol.py
for MODE in chi2_count_matched global_budget_cap native_threshold; do
  echo "===== seed42 $MODE ====="
  python3 DMSFA_Experiments/Experiment_02/Code/run_fedfere_sameprotocol.py \
    --mode "$MODE" --seed 42 --rounds 5 --epochs 3 \
    --batch-size 64 --learning-rate .001 --loss balanced \
    --device auto --resume --with-reference
done
python3 DMSFA_Experiments/Experiment_02/Code/aggregate_fedfere_sameprotocol.py \
  --seeds 42
printf '\nREPORT: %s\n' 'DMSFA_Experiments/Experiment_02/Reports/FedFeRe_SameProtocol_MLP/FEDFERE_SAMEPROTOCOL_REPORT.md'
