# slavic-speech-pipeline — the pipeline

Download Slavic speech corpora, prep them to canonical JSONL plus 16 kHz WAV, train instance-level and frame-level classifiers and regressors on Wav2Vec2 or w2v-BERT, and run inference. The deliverable is a trained model folder or a batch of predictions.

| Engine | Job |
|---|---|
| `sspx/engines/env_setup` | Create the `ssp` or `ssp-cuda` mamba env. |
| `sspx/engines/data_prep` | Download corpora. Write canonical JSONL plus 16 kHz WAV. |
| `sspx/engines/instance_models` | Train and evaluate utterance-level classifiers and regressors. |
| `sspx/engines/frame_models` | Train and evaluate 50 Hz frame-level classifiers and regressors. |
| `sspx/engines/inference` | Run a trained model on new audio. Write prediction JSONL. |

The pre-`sspx` chapter tree (notebook tour, `.py` twins, 2_data_analysis, 3_annotator) stays on the `main` branch as a frozen legacy reference.

## Factory and product

- **Factory (stable, every run):** `_shared/*.md`, `_templates/*`, `_meta/schema.md`, every `*.json` config under `sspx/engines/<engine>/`, every `TARGETS` registry in a `utils_*_train.py`.
- **Product (new each run):** `data/`, `runs/`, `models/`, `stock_models/`. All gitignored.

## Status rule

A stage is complete when its output path holds an artifact and the check named in `BLUEPRINT.md` passes. A placeholder that only keeps the empty folder in git does not count.

## Package and command

The Python package is `sspx` (installable as `pip install -e .`). The console command is `sspx`. The CLI is the public surface; the engines under `sspx/engines/` carry the runtime logic.

## Links

- Route file: `AGENTS.md`.
- Stable architecture: `BLUEPRINT.md`.
- Runbook: `COMMANDS.md`.
- Journal: `LOG.md`.
- Factory rules: `_shared/rules.md`.
- Voice: `_shared/voice.md`.
- Plot palette: `_shared/colors.md`.
