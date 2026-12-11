#!/usr/bin/env bash
# Build the patched LARQL, create the Python environment, download Gemma 3 1B-it and extract its vindexes.
# Run from the repository root. Needs: git, a Rust toolchain (rustup), Python 3.11, a Hugging Face account that has
# accepted the Gemma licence (`huggingface-cli login`), and about 10 GB of disk.
set -euo pipefail
LARQL_COMMIT=fe8c7cff4eea24fa1cd18b0036fee2952e72a060

# 1. LARQL at the commit used in the paper, plus our trigger-template patch (LARQL_PROMPT_TEMPLATE)
[ -d larql ] || git clone https://github.com/chrishayuk/larql.git
( cd larql && git fetch -q && git checkout -q "$LARQL_COMMIT" \
  && (git apply --check ../third_party/larql_prompt_template.patch 2>/dev/null && git apply ../third_party/larql_prompt_template.patch || echo "patch already applied") \
  && cargo build --release -p larql-cli )

# 2. Python environment
[ -d .venv ] || python3.11 -m venv .venv
. .venv/bin/activate
pip install -q --upgrade pip
pip install -q -r requirements.txt

# 3. Model weights (Hugging Face, gated: accept the Gemma terms first)
[ -d gemma-3-1b-it ] || huggingface-cli download google/gemma-3-1b-it --local-dir gemma-3-1b-it

# 4. Vindexes: VINDEX3 (inserts, MedCF and DDXPlus) and v2 (TRACE ... FOR ... DECOMPOSE, Section III-G only)
[ -d gemma3-1b.vindex ]    || ./larql/target/release/larql extract-index gemma-3-1b-it -o gemma3-1b.vindex --generation v3
[ -d gemma3-1b-v2.vindex ] || ./larql/target/release/larql extract-index gemma-3-1b-it -o gemma3-1b-v2.vindex --level all --generation v2
echo "setup done"
