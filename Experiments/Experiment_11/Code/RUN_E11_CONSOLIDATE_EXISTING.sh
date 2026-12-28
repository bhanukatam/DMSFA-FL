#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
PY=.venv/bin/python
if [[ ! -x "$PY" ]]; then PY=python3; fi
"$PY" DMSFA_Experiments/Experiment_11/Code/test_e11_consolidate_v4.py
"$PY" DMSFA_Experiments/Experiment_11/Code/consolidate_e11_evidence_v4.py
