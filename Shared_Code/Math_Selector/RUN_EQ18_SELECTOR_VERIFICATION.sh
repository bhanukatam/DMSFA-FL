#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
PY=.venv/bin/python
if [[ ! -x "$PY" ]];then PY=python3;fi
OUTPUT=DMSFA_Experiments/00_IEEE_Targets/Reports/Eq18Prototype_v1
mkdir -p "$OUTPUT"
"$PY" DMSFA_Experiments/00_IEEE_Targets/Code/test_eq18_constrained_selector_v1.py | tee "$OUTPUT/EQ18_SYNTHETIC_VERIFICATION.json"
cat > "$OUTPUT/README.md" <<'EOF'
# Eq18 feasible-first selector — synthetic verification only

This prototype is **NOT a new FL result**. It never reads datasets or held-out TEST and never changes E1–E12. It is meant to test one selector's mathematical semantics with a frozen candidate trainer interface. The exhaustive small test matches brute-force minimum-cost feasible subsets. The 39-feature bounded test must not claim global minimum or infeasibility. A feature mask is returned only if the **selection-split** quality threshold and modeled cost/cardinality constraints pass; a separate one-time certification gate can reject a previously selected mask.

**Integration not yet performed.** Before running actual CICIoT2023 clients, connect to the existing same-seed local trainer and disjoint certification and log every skipped client/update. The method may skip all clients because previous v4 targets were unmet; such runs are failed/partial FL rounds, not improvements. Risk/feature costs remain proxies without calibrated hardware values. The project’s manuscript Eq18 mathematical optimum cannot be claimed for the 39-feature bounded heuristic.
EOF
echo "REPORT: $OUTPUT/README.md"
