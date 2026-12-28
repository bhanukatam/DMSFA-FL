#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
ROOT="DMSFA_Experiments"
RUNNER="$ROOT/Shared_Code/DMSFA_FL_ClassAware_Pilot/run_dmsfa_fl.py"
OUTPUT="$ROOT/Experiment_02/Results/ClassAware_Pilot"
REPORT="$ROOT/Experiment_02/Reports/ClassAware_Pilot/seed42_fast"
mkdir -p "$OUTPUT" "$REPORT"
for LOSS in balanced focal; do
    DIR="$OUTPUT/seed42_2r_2e_${LOSS}_DMSFA_quality_first_v4_CLASS_AWARE_PILOT_E2_classaware_seed42_${LOSS}"
    if [[ -f "$DIR/RUN_COMPLETE.txt" ]]; then
        echo "Completed $LOSS run already exists; reusing $DIR"
        continue
    fi
    if [[ -e "$DIR" ]]; then
        echo "ERROR: Incomplete or existing run at $DIR; not overwriting." >&2
        exit 1
    fi
    python3 "$RUNNER" \
        --class-aware-only --seed 42 --rounds 2 --epochs 2 \
        --loss "$LOSS" --baseline-features 28 \
        --candidate-trainings 12 --candidate-batch 3 --starting-features 23 \
        --rf-trees 40 --rf-max-depth 16 --rf-min-leaf 2 \
        --qf-w-cost 0.005 --qf-w-deficit 0.75 \
        --output-root "$OUTPUT" --run-tag "E2_classaware_seed42_${LOSS}"
done
python3 "$ROOT/Experiment_02/Code/e2_classaware_report.py" \
  --balanced "$OUTPUT/seed42_2r_2e_balanced_DMSFA_quality_first_v4_CLASS_AWARE_PILOT_E2_classaware_seed42_balanced" \
  --focal "$OUTPUT/seed42_2r_2e_focal_DMSFA_quality_first_v4_CLASS_AWARE_PILOT_E2_classaware_seed42_focal" \
  --out "$REPORT"
