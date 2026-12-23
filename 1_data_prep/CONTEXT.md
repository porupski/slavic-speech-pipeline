# 1_data_prep — download corpora and write canonical JSONL

One job: turn a public Slavic speech corpus into 16 kHz mono WAV files plus a canonical JSONL manifest that every downstream stage reads.

## Inputs

- **Working (this run):** nothing from a previous stage. External sources: CLARIN.SI handles and Hugging Face dataset IDs listed in `../sspx/engines/data_prep/dataset_registry.json` (moved and renamed in Chunk 14.2).
- **Reference (every run):** `./1_README.md`, `../sspx/engines/data_prep/utils_download.py`, `../sspx/engines/data_prep/utils_dataprep.py` (moved in Chunk 14.2), `./utils_audio_splitter.py` (defers to 14.4).
- **Reference (every run):** `../BLUEPRINT.md` (Schema section: canonical JSONL row).
- **Reference (every run):** `../_shared/rules.md` (schema versioning, streaming).

Do NOT load: `../data/processed_jsonl/` from prior runs (do not mix vintages). `./__pycache__/`.

## Process

1. Pick the target corpus key (for example `rog-art`, `rog-dia`, `parlaspeech`, `ps-bench-v1`, `ps-bench-v3`).
2. Run the matching notebook or the paired `.py` file. The notebooks are paired with `.py` through jupytext. Edit `.py` only. Run `jupytext --sync` after edits.
   - `10_download_data_clarin.py` for CLARIN.
   - `11a_prep_ROG-art.py` / `11b_prep_ROG-dia.py` for ROG.
   - `11c_prep_parlaspeech.py` for ParlaSpeech v3 and v4.
   - `11d_get_prep_parlaspeech_benchmark_v1.py` and `11e_get_prep_parlaspeech_benchmark_v3.py` for Hugging Face benchmarks.
3. From Chunk 7 on, use `sspx download clarin <registry-key>` and `sspx prep dataset <corpus-key>` instead.

## Outputs

- `../data/raw/<corpus>/` (downloaded archive).
- `../data/unpacked/<corpus>/` (unpacked files).
- `../data/processed_audio/<corpus>/*.wav` (16 kHz mono).
- `../data/processed_jsonl/<corpus>.jsonl` (canonical rows with `audio_path`, `dataset`, `split`, `schema_version`, and target-dependent fields).

## Check

- **Who or what checks:** script.
- **Pass criterion:** the last cell of the prep notebook asserts row counts per split match the source corpus and `utils_dataprep.validate_jsonl` reports zero schema errors. No broken symlinks under `../data/` (run `python ../_tools/symlinks.py`).
- **On fail:** stop here. A bad JSONL poisons every training run.

## Delegation prompt

Prep one corpus in `1_data_prep/` for slavic-speech-pipeline. Read `1_data_prep/1_README.md` and the matching `11*.py` file. Run the paired `.py`, not the `.ipynb`. Sync with `jupytext --sync` after any `.py` edit. Verify the output with `utils_dataprep.validate_jsonl` and `python ../_tools/symlinks.py`. Do not commit anything under `../data/`.
