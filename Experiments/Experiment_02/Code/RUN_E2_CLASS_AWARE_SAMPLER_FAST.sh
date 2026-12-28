#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
ROOT="DMSFA_Experiments"
RUNNER="$ROOT/Shared_Code/DMSFA_FL_ClassAware_SamplerPilot/run_dmsfa_fl.py"
OUT="$ROOT/Experiment_02/Results/ClassAware_SamplerPilot"
CTRL="$ROOT/Experiment_02/Results/ClassAware_Pilot/seed42_2r_2e_balanced_DMSFA_quality_first_v4_CLASS_AWARE_PILOT_E2_classaware_seed42_balanced"
ALT="$OUT/seed42_2r_2e_sqrt_sampler_DMSFA_quality_first_v4_CLASS_AWARE_PILOT_E2_sampler_seed42"
REPORT="$ROOT/Experiment_02/Reports/ClassAware_SamplerPilot/seed42_fast"
if [[ ! -f "$CTRL/RUN_COMPLETE.txt" ]]; then
    echo "Missing completed balanced control at $CTRL. Preserve/recover original run; do not silently change comparison." >&2
    exit 1
fi
mkdir -p "$OUT" "$REPORT"
if [[ -f "$ALT/RUN_COMPLETE.txt" ]]; then
    echo "Sampler pilot already completed; reusing $ALT"
elif [[ -e "$ALT" ]]; then
    echo "ERROR: sampler run folder exists but is incomplete. Refusing overwrite: $ALT" >&2
    exit 1
else
    python3 "$RUNNER" \
        --class-aware-only --seed 42 --rounds 2 --epochs 2 \
        --loss sqrt_sampler --baseline-features 28 \
        --candidate-trainings 12 --candidate-batch 3 --starting-features 23 \
        --rf-trees 40 --rf-max-depth 16 --rf-min-leaf 2 \
        --qf-w-cost 0.005 --qf-w-deficit 0.75 \
        --output-root "$OUT" --run-tag E2_sampler_seed42
fi
python3 "$ROOT/Experiment_02/Code/e2_classaware_sampler_report.py" \
  --balanced "$CTRL" --sampler "$ALT" --out "$REPORT"
