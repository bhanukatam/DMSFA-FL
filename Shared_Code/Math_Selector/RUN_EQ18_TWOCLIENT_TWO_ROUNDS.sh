#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
PY="$ROOT/.venv/bin/python"
if [[ ! -x "$PY" ]]; then PY="python3"; fi
RUNNER="DMSFA_Experiments/00_IEEE_Targets/Code/run_eq18_multiround_pilot.py"
TEST="DMSFA_Experiments/00_IEEE_Targets/Code/test_eq18_multiround_pilot.py"
BASE="DMSFA_Experiments/00_IEEE_Targets/Results/Eq18MultiRound_v1"

echo '===== VERIFY MULTI-ROUND GATING ON SYNTHETIC 39-FEATURE DATA ====='
"$PY" "$TEST"

echo '===== CURRENT ORIGINAL QUALITY RANGE (0.50–0.70), TWO ROUNDS ====='
"$PY" "$RUNNER" \
  --seed 42 --client-ids 0,1 --state-source e12_final \
  --round-index 0 --rounds 2 --epochs 2 --candidate-trainings 6 \
  --quality-min 0.50 --quality-max 0.70 \
  --run-name seed42_clients0-1_original_2rounds_2e_cand6 --resume

echo '===== RELAXED DIAGNOSTIC QUALITY RANGE (0.40–0.60), TWO ROUNDS ====='
"$PY" "$RUNNER" \
  --seed 42 --client-ids 0,1 --state-source e12_final \
  --round-index 0 --rounds 2 --epochs 2 --candidate-trainings 6 \
  --quality-min 0.40 --quality-max 0.60 \
  --run-name seed42_clients0-1_relaxed_2rounds_2e_cand6 --resume

echo '===== ORIGINAL-QUALITY POLICY REPORT ====='
cat "$BASE/seed42_clients0-1_original_2rounds_2e_cand6/EQ18_MULTIRound_REPORT.md"
echo '===== RELAXED-QUALITY DIAGNOSTIC REPORT ====='
cat "$BASE/seed42_clients0-1_relaxed_2rounds_2e_cand6/EQ18_MULTIRound_REPORT.md"

echo 'VALIDATION ONLY; no held-out TEST accessed; E1-E12 source results unchanged.'
