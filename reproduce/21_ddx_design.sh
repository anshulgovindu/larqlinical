#!/usr/bin/env bash
# Section III-E, Table III: tuning the key, value, strength and location on the development split, with the Python
# reimplementation of LARQL's insert (validated first against real LARQL patches). Shard with NSHARDS processes.
set -euo pipefail
. .venv/bin/activate
N=${NSHARDS:-4}
# Real LARQL patches for the default design, then check the reimplementation reproduces them (writes results/ddx2/larqlpy_ok)
WORKERS=${WORKERS:-8} python scripts/ddxplus/ddx_larql_insert.py results/ddx2/edit_specs_v2.json patches/ddx2_proto
python scripts/ddxplus/ddx_validate_larqlpy.py results/ddx2/edit_specs_v2.json patches/ddx2_proto results/ddx2/baseline_dev_n20.jsonl
# Strength (output and input scaling)
for k in $(seq 0 $((N-1))); do SHARD=$k NSHARDS=$N python scripts/ddxplus/ddx_sweep1.py results/ddx2/edit_specs_v2.json results/ddx2/baseline_dev_n20.jsonl results/ddx2/sweep1 & done; wait
python scripts/ddxplus/ddx_sweep1_summary.py "results/ddx2/sweep1_shard*.jsonl" results/ddx2/sweep1_summary.md
# Key and location designs, then value (target token) designs
for k in $(seq 0 $((N-1))); do SHARD=$k NSHARDS=$N python scripts/ddxplus/ddx_sweep2.py results/ddx2 results/ddx2/baseline_dev_n20.jsonl results/ddx2/sweep2 & done; wait
for k in $(seq 0 $((N-1))); do VARIANTS=tok_distinct,tok_mean MULTS=0.5,1,2 SHARD=$k NSHARDS=$N python scripts/ddxplus/ddx_sweep2.py results/ddx2 results/ddx2/baseline_dev_n20.jsonl results/ddx2/sweep2tok & done; wait
python scripts/ddxplus/ddx_sweep2_summary.py "results/ddx2/sweep2*_shard*.jsonl" results/ddx2/sweep2_summary.md
# Best design per condition on the development split (or no edit) -> results/ddx2/selected_designs.json
python scripts/ddxplus/ddx_select_designs.py results/ddx2 results/ddx2/selected_designs.json
