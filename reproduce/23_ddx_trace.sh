#!/usr/bin/env bash
# Section III-G, Fig. 3: logit lens before/after each default patch (80 cases), and LARQL's own TRACE on a subset.
set -euo pipefail
. .venv/bin/activate
CONDS='Ebola,Tuberculosis,PSVT,URTI,Cluster headache,Croup,Viral pharyngitis,Chagas'
CONDS="$CONDS" PARTS=lens N_PER=5 python scripts/ddxplus/ddx_trace.py results/ddx2 results/ddx2/baseline_test_n20.jsonl results/ddx2/trace
python scripts/analysis/fig3_tracing.py results/ddx2/trace/lens.jsonl results/ddx2/fig3_tracing.png
# LARQL TRACE ... FOR <token> DECOMPOSE on the v2 vindex, 1 patient with and 1 without each condition (slow; optional)
CONDS="$CONDS" PARTS=v2 N_PER=1 TRACE_PER=1 WORKERS=${WORKERS:-4} python scripts/ddxplus/ddx_trace.py results/ddx2 results/ddx2/baseline_test_n20.jsonl results/ddx2/trace
