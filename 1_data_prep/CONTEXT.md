# 1_data_prep — download corpora and write canonical JSONL

One job: turn a public Slavic speech corpus into 16 kHz mono WAV files plus a canonical JSONL manifest that every downstream stage reads.

## Inputs

- **Working (this run):** nothing from a previous stage. External sources: CLARIN.SI handles and Hugging Face dataset IDs listed in `../sspx/engines/data_prep/dataset_registry.json` (moved and renamed in Chunk 14.2).
- **Reference (every run):** `./1_README.md`, `../sspx/engines/data_prep/utils_download.py`, `../sspx/engines/data_prep/utils_dataprep.py` (moved in Chunk 14.2), `../sspx/engines/data_prep/utils_audio_splitter.py` (moved in Chunk 14.4).
- **Reference (every run):** `../BLUEPRINT.md` (Schema section: canonical JSONL row).
- **Reference (every run):** `../_shared/rules.md` (schema versioning, streaming).

Do NOT load: `../data/processed_jsonl/` from prior runs (do not mix vintages). `./__pycache__/`.

## Process

1. Pick the target corpus key (for example `rog-art`, `rog-dia`, `parlaspeech`, `ps-bench-v1`, `ps-bench-v3`).
2. Run `sspx download clarin <registry-key>` followed by `sspx prep dataset <corpus-key>`. The engine entry-points live under `../sspx/engines/data_prep/` (moved in Chunk 14.4):
   - `download_clarin.py` for CLARIN.
   - `prep_rog_art.py` / `prep_rog_dia.py` for ROG.
   - `prep_parlaspeech.py` for ParlaSpeech v3 and v4.
   - `prep_parlaspeech_benchmark_v1.py` and `prep_parlaspeech_benchmark_v3.py` for the Hugging Face benchmarks.
   - `prep_parlaspeech_subset.py` for the parametric ParlaSpeech subset tool.

## Outputs

- `../data/raw/<corpus>/` (downloaded archive).
- `../data/unpacked/<corpus>/` (unpacked files).
- `../data/processed_audio/<corpus>/*.wav` (16 kHz mono).
- `../data/processed_jsonl/<corpus>.jsonl` (canonical rows with `audio_path`, `dataset`, `split`, `schema_version`, and target-dependent fields).

## Check

- **Who or what checks:** script.
- **Pass criterion:** the final stage of the engine asserts row counts per split match the source corpus and `utils_dataprep.validate_jsonl` reports zero schema errors. No broken symlinks under `../data/` (run `python ../_tools/symlinks.py`).
- **On fail:** stop here. A bad JSONL poisons every training run.

## Delegation prompt

Prep one corpus for slavic-speech-pipeline. Read `1_data_prep/1_README.md` and the matching engine under `../sspx/engines/data_prep/prep_*.py`. Run `sspx prep dataset <key>` (preceded by `sspx download clarin <registry-key>` when the archive is not yet on disk). Verify the output with `utils_dataprep.validate_jsonl` and `python ../_tools/symlinks.py`. Do not commit anything under `../data/`.
