#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../../"
PY=.venv/bin/python
if [[ ! -x "$PY" ]]; then PY=python3; fi
"$PY" DMSFA_Experiments/00_IEEE_Targets/Code/run_30min_quality_feasibility.py \
  --seed 42 --clients 0,1 --epoch-grid 3,9,18 \
  --run-name seed42_clients01_e3-9-18_frozenE12 --resume
cat DMSFA_Experiments/00_IEEE_Targets/Results/RapidQualityFeasibility_v1/seed42_clients01_e3-9-18_frozenE12/30_MIN_SPRINT_REPORT.md
