#!/usr/bin/env bash
# Section III-B, Table II: the 85 question-trigger edits combined in one model (fixed order, seed 1234),
# scored after 10, 25, 50 and 85 edits. Needs the single-fact patches from 10_medcf_single.sh (patches/medcf_n5_qa).
set -euo pipefail
. .venv/bin/activate
python scripts/medcf/seq_baseline.py results/seq_baseline.jsonl                          # unedited reference at each checkpoint
python scripts/medcf/seq_larql_eval.py stack results/seq_larql_stack_qa.jsonl qa         # separate-session patches applied together
python scripts/medcf/seq_larql_relocate.py results/seq_larql_stack_reloc_qa.jsonl        # each patch moved to its own low-use unit
TRIGGER=qa LIMIT=50 python scripts/medcf/seq_larql_insert.py                             # one sequential LARQL session (slow: >30 min per fact after 10)
SEQ_SUFFIX=_lim50 python scripts/medcf/seq_larql_eval.py seq results/seq_larql_seq_qa.jsonl qa
EDIT_PROMPT=qa python scripts/medcf/seq_memit.py results/seq_memit_qa.jsonl               # MEMIT control, sequential
