# slavic-speech-pipeline — the pipeline

Download Slavic speech corpora, prep them to canonical JSONL plus 16 kHz WAV, train instance-level and frame-level classifiers and regressors on Wav2Vec2 or w2v-BERT, and run inference. The deliverable is a trained model folder or a batch of predictions.

| Stage | Job |
|---|---|
| `0_env_setup` | Create the `ssp` or `ssp-cuda` mamba env. |
| `1_data_prep` | Download corpora. Write canonical JSONL plus 16 kHz WAV. |
| `2_data_analysis` | Describe the canonical JSONL. Report splits and label stats. |
| `3_annotator` | Mint Praat TextGrids. Import annotated TextGrids back to JSONL. |
| `4_instance_models` | Train and evaluate utterance-level classifiers and regressors. |
| `5_frame_models` | Train and evaluate 50 Hz frame-level classifiers and regressors. |
| `6_inference` | Run a trained model on new audio. Write prediction JSONL. |

Each stage's own `CONTEXT.md` holds the inputs, outputs, and check.

## Factory and product

- **Factory (stable, every run):** `_shared/*.md`, `_templates/*`, `_meta/schema.md`, every `CONTEXT.md`, every `*_config.json`, every `TARGETS` registry in a `utils_*_train.py`.
- **Product (new each run):** `data/`, `runs/`, `models/`, `stock_models/`. All gitignored.

## Status rule

A stage is complete when its output path holds an artifact and the check named in that stage's `CONTEXT.md` passes. A placeholder that only keeps the empty folder in git does not count.

## Package and command

The Python package is `sspx` (installable as `pip install -e .` from Chunk 4 on). The console command is `sspx`. The CLI is the public surface; the chapter folders are recipes and docs that the CLI calls into.

## Links

- Route file: `AGENTS.md`.
- Stable architecture: `BLUEPRINT.md`.
- Runbook: `COMMANDS.md`.
- Journal: `LOG.md`.
- Factory rules: `_shared/rules.md`.
- Voice: `_shared/voice.md`.
- Plot palette: `_shared/colors.md`.
