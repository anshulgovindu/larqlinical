#!/usr/bin/env bash
# Section III-A, Table I: single MedCF edits (85 facts = 5 per question template, seed 0).
# LARQL inserts run as parallel processes (WORKERS); each takes 4-36 min on CPU.
set -euo pipefail
. .venv/bin/activate
mkdir -p results
# LARQL, default template trigger and question trigger
N_PER=5 WORKERS=${WORKERS:-12}             python scripts/medcf/medcf_larql_parallel.py results/medcf_n5_larql.jsonl    gemma3-1b.vindex
N_PER=5 WORKERS=${WORKERS:-12} TRIGGER=qa  python scripts/medcf/medcf_larql_parallel.py results/medcf_n5_larql_qa.jsonl gemma3-1b.vindex
# MEMIT control with the same triggers
N_PER=5 EDIT_PROMPT=canon python scripts/medcf/medcf_memit.py results/medcf_n5_memit_canon.jsonl
N_PER=5 EDIT_PROMPT=qa    python scripts/medcf/medcf_memit.py results/medcf_n5_memit_qa.jsonl
# Install-layer check (one fact per template)
for L in 16 20; do N_PER=1 WORKERS=${WORKERS:-12} LAYER=$L python scripts/medcf/medcf_larql_parallel.py results/medcf_n1_larql_L$L.jsonl gemma3-1b.vindex; done
# Table I: means with bootstrap CIs and paired differences
python scripts/medcf/compare_methods.py larql_template=results/medcf_n5_larql.jsonl larql_question=results/medcf_n5_larql_qa.jsonl \
  memit_template=results/medcf_n5_memit_canon.jsonl memit_question=results/medcf_n5_memit_qa.jsonl
