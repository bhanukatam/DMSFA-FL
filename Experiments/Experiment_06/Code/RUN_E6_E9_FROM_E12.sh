#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
echo "===== E6/E9 READ-ONLY REUSE OF EXISTING FIVE-SEED E12 ====="
.venv/bin/python DMSFA_Experiments/Experiment_06/Code/test_e6_e9_from_e12.py
.venv/bin/python DMSFA_Experiments/Experiment_06/Code/aggregate_e6_e9_from_e12.py --strict
echo "===== E6 REPORT ====="
cat DMSFA_Experiments/Experiment_06/Reports/E12_v4_Supporting/E6_SUPPORTING_REPORT.md
echo "===== E9 REPORT ====="
cat DMSFA_Experiments/Experiment_09/Reports/E12_v4_Supporting/E9_SUPPORTING_REPORT.md
