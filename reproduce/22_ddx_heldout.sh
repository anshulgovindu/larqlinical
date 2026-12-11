#!/usr/bin/env bash
# Sections III-D and III-F, Table IV: held-out test patients. Real LARQL patches for the default and stricter designs,
# the reimplementation for the selected designs; MMLU / perplexity for every single edit.
set -euo pipefail
. .venv/bin/activate
N=${NSHARDS:-4}
WORKERS=${WORKERS:-6} python scripts/ddxplus/ddx_larql_insert.py results/ddx2/edit_specs_v2_t70.json patches/ddx2_proto70
for k in $(seq 0 $((N-1))); do SPLIT=test VARIANTS=selected,proto,proto70 MULTS=1.0 SELECT_FILE=results/ddx2/selected_designs.json SHARD=$k NSHARDS=$N \
  python scripts/ddxplus/ddx_sweep2.py results/ddx2 results/ddx2/baseline_test_n20.jsonl results/ddx2/test_py & done; wait
for k in $(seq 0 $((N-1))); do SPLIT=test VARIANTS=vlp_proto,vlp_proto70 MULTS=1.0 SHARD=$k NSHARDS=$N \
  python scripts/ddxplus/ddx_sweep2.py results/ddx2 results/ddx2/baseline_test_n20.jsonl results/ddx2/test_larql & done; wait
for k in 0 1; do SELECT_FILE=results/ddx2/selected_designs.json SHARD=$k NSHARDS=2 python scripts/ddxplus/ddx_general.py results/ddx2 results/ddx2/general_single_$k.jsonl & done; wait
python scripts/analysis/summarize_test.py results/ddx2 results/ddx2
# Optional, not reported in the paper (cancelled): combined DDXPlus edits on separate units
# for cfg in selected:4 selected:8 selected:16 default:16; do CONFIG=${cfg%%:*} K=${cfg##*:} SELECT_FILE=results/ddx2/selected_designs.json \
#   python scripts/ddxplus/ddx_combined.py results/ddx2 results/ddx2/baseline_test_n20.jsonl results/ddx2/combined.jsonl; done
