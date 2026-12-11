#!/usr/bin/env bash
# Benchmark data. MedCF comes with MedLaSA (GitHub); DDXPlus (English release) from the Hugging Face Hub.
set -euo pipefail
. .venv/bin/activate
mkdir -p data
[ -d data/MedLaSA ] || git clone --depth 1 https://github.com/quqxui/MedLaSA.git data/MedLaSA
test -f data/MedLaSA/MedCF/test.json
python src/medlarql/ddx_data.py download      # -> data/ddxplus/{release_conditions,release_evidences}.json, test.csv, validate.csv
