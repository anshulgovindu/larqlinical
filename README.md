# LARQLinical: Using **LARQL** to edit c**linical** knowledge in an open-weight LLM

Code for the paper *LARQLinical: Towards Interpretable Weight-Level Editing of Clinical Knowledge in Large Language Models* (in preparation).
It edits **Gemma 3 1B-it** with [LARQL](https://github.com/chrishayuk/larql), which installs each new fact as one
feed-forward unit stored in a removable patch, and evaluates the edits on two benchmarks:

- **MedCF** (from [MedLaSA](https://github.com/quqxui/MedLaSA)): single counterfactual medical facts, compared with
  MEMIT as a control (efficacy, generalization, locality, leak, MMLU and perplexity).
- **DDXPlus** (English release): differential diagnosis on synthetic patients, one edit per condition built from a
  typical case, scored on held-out patients (top-1, top-5, over-diagnosis, F1, net correct).

The framework describes every edit by four properties of the inserted unit (key, value, strength, location), each
tuned and verified before the edit is deployed as its own patch (Fig. 1 of the paper).

## Repository layout

```
reproduce/            one shell script per stage, in run order (the commands behind every table and figure)
scripts/medcf/        MedCF experiments: single edits (LARQL, MEMIT) and combined edits
scripts/ddxplus/      DDXPlus experiments: typical cases, baseline, design sweeps, held-out tests, tracing
scripts/analysis/     summary tables and figures from the result files
src/medlarql/         shared code: data loaders, evaluation, Python re-implementation of LARQL's insert (larqlpy),
                      MEMIT for Gemma 3, exact export of LARQL patches into Hugging Face weights
third_party/          our patch to LARQL (any prompt as the trigger: LARQL_PROMPT_TEMPLATE)
infra/                optional helpers for running on a remote CPU machine (AWS EC2)
```

All commands are run from the repository root; scripts read and write `data/`, `patches/` and `results/` there.

## Requirements

- Linux or macOS, about 16 GB of RAM (32 GB or more to run several processes in parallel) and about 15 GB of disk.
- Python 3.11, a Rust toolchain ([rustup](https://rustup.rs)) and git.
- A Hugging Face account that has accepted the [Gemma terms](https://huggingface.co/google/gemma-3-1b-it)
  (`huggingface-cli login`).
- Everything runs on CPU. One LARQL insert takes 4–36 min, depending on prompt length and layer; the full set of
  experiments took several days of a 16-vCPU machine. Each stage below can be run on its own.

## 1. Set up LARQL, Python and the model

```bash
bash reproduce/00_setup.sh
```

This clones LARQL at commit `fe8c7cf`, applies `third_party/larql_prompt_template.patch` and builds `larql-cli`;
creates `.venv` from `requirements.txt` (tested with torch 2.15.0 and transformers 5.24.1); downloads
`google/gemma-3-1b-it` to `gemma-3-1b-it/`; and extracts two vindexes with `larql extract-index`:
`gemma3-1b.vindex` (VINDEX3, used for all inserts) and `gemma3-1b-v2.vindex` (v2, used only for LARQL's
`TRACE ... FOR ... DECOMPOSE` in Section III-G).

The patch adds one option to LARQL: if `LARQL_PROMPT_TEMPLATE` is set (e.g. `Q: What disease does {S} treat?\nA:`),
an `INSERT` uses that prompt, with `{S}` replaced by the entity, as the trigger instead of LARQL's fixed template
"The {relation} of {entity} is". Unset, LARQL behaves as upstream.

## 2. Obtain and prepare the data

```bash
bash reproduce/01_data.sh
```

- **MedCF**: cloned from the MedLaSA repository into `data/MedLaSA/`; the experiments use `MedCF/test.json`, five
  items from each of its 17 question templates (seed 0; items containing double quotes are skipped), 85 edits.
- **DDXPlus**: the English release (`release_conditions.json`, `release_evidences.json`, `validate.csv`,
  `test.csv`) is downloaded from the Hugging Face Hub (`aai530-group6/ddxplus`) into `data/ddxplus/`. The data were
  released by Tchango et al. (2022) under CC BY 4.0. Patients are rendered as text cases by `src/medlarql/ddx_data.py`.
  The validation patients are split into two fixed halves (seed 7): half A supplies the typical cases, half B is the
  development split used for all tuning; final results use 20 test patients per condition (980), sampled once (seed 0).

Please follow the licences and terms of use of MedLaSA, DDXPlus and Gemma.

## 3. Reproduce the results

| Stage | Script | Paper | Main outputs |
|---|---|---|---|
| Single MedCF edits, LARQL vs MEMIT | `reproduce/10_medcf_single.sh` | III-A, Table I | `results/medcf_n5_*.jsonl`, `patches/medcf_n5*` |
| Combined MedCF edits | `reproduce/11_medcf_combined.sh` | III-B, Table II | `results/seq_*.jsonl` |
| DDXPlus typical cases and baseline | `reproduce/20_ddx_baseline.sh` | III-C | `results/ddx2/edit_specs_v2*.json`, `baseline_{dev,test}_n20*` |
| Edit design on the development split | `reproduce/21_ddx_design.sh` | III-E, Table III | `results/ddx2/sweep*_summary.md`, `selected_designs.json` |
| Held-out test and general capability | `reproduce/22_ddx_heldout.sh` | III-D, III-F, Table IV | `results/ddx2/table4_*.csv`, `general_capability.csv` |
| Tracing | `reproduce/23_ddx_trace.sh` | III-G, Fig. 3 | `results/ddx2/trace/`, `fig3_tracing.png` |

Run them in this order (later stages read earlier outputs), e.g. `bash reproduce/10_medcf_single.sh`. Long stages
can be split: the DDXPlus scripts take `SHARD` / `NSHARDS` and run one process per shard; `WORKERS` sets the number
of parallel LARQL processes. Most scripts skip work whose output already exists, so an interrupted stage can be
restarted.

Notes on the methods, as implemented:

- **Exact export.** LARQL patches are evaluated by copying the inserted unit's two input vectors and output vector
  into the corresponding rows and column of that layer's feed-forward weights in PyTorch (float32), then restoring
  them (`src/medlarql/larqlpy.py`, `export_patch_exact.py`). LARQL's own `COMPILE` export is not used, because it
  does not preserve the installed vectors.
- **Python re-implementation.** Because each LARQL insert is slow, design choices in Section III-E were tuned with
  `larqlpy`, a re-implementation of LARQL's COMPOSE insert that runs on the model already loaded in PyTorch.
  `ddx_validate_larqlpy.py` checks it against real LARQL patches: it reproduces the direction of every installed
  vector (cosine 1.000) but not always the automatically balanced strength. The default and stricter-case results in
  Table IV use real LARQL patches; the per-condition selected designs use the re-implementation (marked in the table).
- **Calibrated diagnosis scoring.** Each of the 49 condition names is scored as a continuation of the case (summed
  log-probability) minus its log-probability with no case, which removes the model's bias toward a few names.
- **Statistics.** Means are reported with 95% bootstrap confidence intervals over facts or conditions (2,000
  resamples); methods are compared by paired differences on the same items.
- The combined-edit test on DDXPlus (`ddx_combined.py`) is included but was not run to completion for the paper.

## Citation

If you use this code, please cite the paper (citation to be added on publication) and LARQL.

## Licence

To be added before release. LARQL, Gemma, MedLaSA and DDXPlus are distributed under their own licences.
