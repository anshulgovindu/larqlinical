#!/usr/bin/env bash
# Section III-C: typical cases per condition and the unedited baseline on development and test patients.
set -euo pipefail
. .venv/bin/activate
mkdir -p results/ddx2
python scripts/ddxplus/ddx_prototypes.py results/ddx2/edit_specs_v2.json                  # typical case per condition (validation half A)
THRESH=0.7 python scripts/ddxplus/ddx_prototypes.py results/ddx2/edit_specs_v2_t70.json    # stricter case: evidences in >=70% of patients
MODE=disc  python scripts/ddxplus/ddx_prototypes.py results/ddx2/edit_specs_v2_disc.json   # 8 most condition-specific evidences
SPLIT=dev  N_PER=20 python scripts/ddxplus/ddx_baseline.py results/ddx2/baseline_dev_n20.jsonl
SPLIT=test N_PER=20 python scripts/ddxplus/ddx_baseline.py results/ddx2/baseline_test_n20.jsonl
python scripts/ddxplus/ddx_select16.py results/ddx2/edit_specs_v2.json results/ddx2/baseline_dev_n20.jsonl   # -> results/ddx2/conds16.json
