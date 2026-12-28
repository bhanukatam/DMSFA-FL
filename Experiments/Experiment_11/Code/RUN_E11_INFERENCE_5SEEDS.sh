#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
PY=.venv/bin/python
if [[ ! -x "$PY" ]]; then PY=python3; fi
CODE=DMSFA_Experiments/Experiment_11/Code
E2=DMSFA_Experiments/Experiment_02/Results/ResourceMatched_RF_v4
OUT=DMSFA_Experiments/Experiment_11/Results/CurrentInference_Validation
printf '\n===== E11 MEASURED INFERENCE: FIVE SEEDS, SAVED E2 CHECKPOINTS ONLY =====\n'
"$PY" "$CODE/test_e11_inference_5seeds.py"
"$PY" "$CODE/measure_e11_inference.py" --self-test
for seed in 42 123 456 789 2026; do
  name="seed${seed}_5r_3e_balanced_DMSFA_quality_first_v4_RESOURCE_FAIR_E2_RF_budget_vs_v4_s${seed}"
  source="$E2/$name"
  target="$OUT/$name"
  if [[ ! -f "$source/manifest.json" ]]; then
    echo "ERROR: missing E2 manifest: $source/manifest.json" >&2;exit 1
  fi
  if [[ -d "$target" ]]; then
    if [[ -f "$target/e11_inference_summary.csv" && -f "$target/e11_inference_manifest.json" ]]; then
      echo "REUSE measured E11 timing for seed=$seed: $target"
      "$PY" - "$target/e11_inference_manifest.json" "$seed" "$name" <<'PY'
import json,sys
from pathlib import Path
m=json.loads(Path(sys.argv[1]).read_text())
assert int(m['seed'])==int(sys.argv[2]) and Path(m['source_run']).name==sys.argv[3], 'Existing E11 measurement provenance mismatch'
assert int(m['final_round'])==5 and int(m['batch_size'])==256 and int(m['repeats'])==100, 'Existing E11 benchmark protocol mismatch'
assert m['device']=='mps', 'Existing E11 timing not on MPS; use separate matched device protocol'
PY
      continue
    fi
    echo "ERROR: E11 target directory exists but is incomplete. Do not overwrite: $target" >&2;exit 1
  fi
  echo "MEASURE E11 seed=$seed (frozen checkpoint, validation only)"
  "$PY" "$CODE/measure_e11_inference.py" --results "$source" --device mps --warmup 25 --repeats 100 --batch-size 256
 done
"$PY" "$CODE/aggregate_e11_inference_5seeds.py"
echo 'PASS E11 five-seed inference audit; original E2 runs unchanged, held-out TEST untouched.'
