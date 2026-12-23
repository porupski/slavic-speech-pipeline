# 4_instance_models — train utterance-level models

One job: train and evaluate a Wav2Vec2 or w2v-BERT head on one utterance-level target (classification or regression) against a canonical JSONL.

## Inputs

- **Working (this run):** `../data/processed_jsonl/<corpus>.jsonl` (or `<corpus>_annotated.jsonl` after `3_annotator`).
- **Working (this run):** `../sspx/engines/instance_models/task_list.json` (for sweeps; moved in Chunk 14.3) or a `--target` and `--mode` from the CLI (for one-off).
- **Reference (every run):** `./4_README.md`, `../sspx/engines/instance_models/supported_models.md` (moved in Chunk 14.2).
- **Reference (every run):** `../sspx/engines/instance_models/utils_instance_train.py` (the engine and `TARGETS` registry; moved in Chunk 14.2).
- **Reference (every run):** `../sspx/engines/instance_models/config.json` (layered config; moved in Chunk 14.3).
- **Reference (every run):** `../BLUEPRINT.md` (Schema, Hard rules).
- **Reference (every run):** `../_shared/rules.md` (config layering, GPU opt-in).
- **Reference (every run):** `../_shared/colors.md` (plot palette).

Do NOT load: `../sspx/engines/instance_models/task_list_REF-*.json` (historical snapshots, read only on demand). `./__pycache__/`. Any model under `../models/` not named by this run.

## Process

1. Choose one-off or sweep.
2. **One-off (current form):** `python run_41_classification.py --mode {test|demo|full} --target <key> [--use_gpu]` or `python run_42_regression.py ...`. Config layering, later wins: dataclass default → `shared` → `classification`/`regression` → `modes[run_mode]` → CLI flag.
3. **Sweep (current form):** `python -u 43_run_task_list.py --mode full --use_gpu [--tasks <path>] [--limit N] [--dry_run]`. The runner reads `../sspx/engines/instance_models/task_list.json` by default (moved in Chunk 14.3). It writes `task_list_summary.csv` next to the runs. Snapshot `task_list.json` to `task_list_REF-<YYYY-MM-DD>_<tag>.json` before any destructive edit.
4. From Chunk 8 on, use `sspx train instance ...`. From Chunk 9 on, use `sspx run tasklist [path]`.
5. GPU opt-in: `CUDA_VISIBLE_DEVICES=""` before `import torch`. `--use_gpu` or `--gpu N` reads `shared.reserved_gpu` from the config.

## Outputs

- `../runs/train_instance/<session>/<YYYY-MM-DD>_<HHMMSS>_<dataset>_<model_tag>_<label_key>_<task_type>/` holding `run.log`, `config_snapshot.json`, `epoch_summary.json`, per-epoch `predictions_{dev,test}.jsonl`, confusion matrix plots. `<session>` defaults to the dataset name; override with `--session NAME`. Grouping defined in BLUEPRINT.md and `ref_files/2026-12-22_session_publish_workflow.md`.
- `../models/train_instance/<session>/<same-run-name>/best_model/` (Hugging Face `save_pretrained` layout).
- Sweep: `../runs/train_instance/<YYYY-MM-DD>_<HHMMSS>_task_list/<row_label>/` + `task_list_summary.csv` at the sweep root.

## Check

- **Who or what checks:** script.
- **Pass criterion:** `epoch_summary.json` names a best epoch and reports the configured `best_metric_*` score. The `best_model/` folder exists and reloads cleanly with `transformers.AutoModelForAudioClassification.from_pretrained`. Metric integrity: reloading the best model and re-eval gives the same number (within rounding) as the reported `best_metric_*`.
- **On fail:** stop here. Do not pack into a deliverable until the reload-and-re-eval matches.

## Delegation prompt

Train one instance-level model or run one tasklist in `4_instance_models/` for slavic-speech-pipeline. Read `4_instance_models/4_README.md` and `sspx/engines/instance_models/utils_instance_train.py` (for the `TARGETS` registry). Use `python run_41_classification.py` or `python run_42_regression.py` for a single run; use `python -u 43_run_task_list.py` for a sweep. Respect config layering: later wins. Snapshot `task_list.json` to `task_list_REF-<YYYY-MM-DD>_<tag>.json` before any destructive edit. Verify with the reload-and-re-eval pattern above.
