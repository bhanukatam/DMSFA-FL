#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
echo '===== SAME-PROTOCOL FEDFERE-STYLE 5-SEED BENCHMARK ====='
echo 'TRAIN, client SELECTION and independent client CERTIFICATION only. TEST untouched.'
for SEED in 42 123 456 789 2026; do
  for MODE in chi2_count_matched global_budget_cap native_threshold; do
    echo "===== $MODE seed=$SEED ====="
    python3 DMSFA_Experiments/Experiment_02/Code/run_fedfere_sameprotocol.py \
      --mode "$MODE" --seed "$SEED" --rounds 5 --epochs 3 \
      --batch-size 64 --learning-rate .001 --loss balanced \
      --device auto --resume --with-reference
  done
done
python3 DMSFA_Experiments/Experiment_02/Code/aggregate_fedfere_sameprotocol.py \
  --seeds 42 123 456 789 2026
printf '\nREPORT: %s\n' 'DMSFA_Experiments/Experiment_02/Reports/FedFeRe_SameProtocol_MLP/FEDFERE_SAMEPROTOCOL_REPORT.md'
