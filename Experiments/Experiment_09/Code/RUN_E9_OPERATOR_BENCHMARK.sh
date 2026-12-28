#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../../"
echo '===== E9 READ-ONLY AGGREGATION OPERATOR MICROBENCHMARK ====='
.venv/bin/python DMSFA_Experiments/Experiment_09/Code/test_e9_operator_benchmark.py
.venv/bin/python DMSFA_Experiments/Experiment_09/Code/benchmark_e9_operators_v4.py --resume
