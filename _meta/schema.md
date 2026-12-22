# Schema (factory)

Controlled vocabulary and shape rules for slavic-speech-pipeline. Edit here first, then update every file that uses the vocabulary.

## File naming

| Target | Case | Example |
|---|---|---|
| Python module | snake_case | `sspx/commands/download.py` |
| Chapter folder | `{N}_{snake}` | `4_instance_models/` |
| CLI verb | kebab-case | `sspx run tasklist` |
| Config key | snake_case | `cap_train`, `reserved_gpu` |
| Target preset | snake_case | `parlaspeech_fp_frames` |
| Tasklist label | snake_case, under 60 chars | `sqrt_w2v2_base_rog_dia_full_asr` |
| Scaffold file | ends in `-WIP.<ext>` | `52_train_frame_regression-WIP.py` |

## Run folder

```
{YYYY-MM-DD}_{HHMMSS}_{dataset}_{model_tag}_{label_key}_{task_type}
```

Written by `utils_instance_train.py::make_run_dirs` and `utils_frame_train.py::make_run_dirs`.

## Canonical JSONL row (speech dataset)

Required fields: `audio_path` (relative to `SSP_DATA`), `dataset`, `split` (`train` or `dev` or `test`), `schema_version`. Other fields follow the target preset.

Full shape: `BLUEPRINT.md` "Schema" section.

## Tasklist row

Required fields: `label`, `target`, `task_type`. Any key the `Config` dataclass does not know is a hard error (typo guard).

Full shape: `_templates/tasklist.md` (filled in Chunk 9).

## Status markers (COMMANDS.md)

`TODO` · `RUNNING` · `DONE` · `FAILED` · `SKIPPED`.

## Run modes

`test` (plumbing, seconds) · `demo` (tangible result, hours) · `full` (production, days).
