#!/usr/bin/env bash
set -euo pipefail
python3 DMSFA_Experiments/Experiment_11/Code/measure_e11_serialized_payload.py --self-test
python3 DMSFA_Experiments/Experiment_11/Code/measure_e11_serialized_payload.py \
  --runs-root DMSFA_Experiments/Experiment_02/Results/ResourceMatched_RF_v4 \
  --seeds 42 123 456 789 2026 --rounds 5 \
  --output-dir DMSFA_Experiments/Experiment_11/Results/SerializedPayload_v4
