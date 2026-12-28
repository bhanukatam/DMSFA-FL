#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
PY=.venv/bin/python
if [[ ! -x "$PY" ]]; then PY=python3; fi
"$PY" DMSFA_Experiments/00_IEEE_Targets/Code/test_fig1_eq18_eq34_v4.py
"$PY" DMSFA_Experiments/00_IEEE_Targets/Code/audit_fig1_eq18_eq34_v4.py --root .
