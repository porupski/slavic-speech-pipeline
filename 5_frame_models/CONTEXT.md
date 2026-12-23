# 5_frame_models — train 50 Hz frame-level models

One job: train and evaluate a Wav2Vec2 or w2v-BERT frame head for filled-pause detection, filled-pause type or phone, or primary stress at 50 Hz against a canonical frame-level JSONL.

## Inputs

- **Working (this run):** `../data/processed_jsonl/<corpus>_frames.jsonl` (built in `3_annotator` by `35_fp_events_to_frames.py` or by `34_stress_tg_to_jsonl.py`).
- **Working (this run):** `../sspx/engines/frame_models/task_list.json` (for sweeps; moved in Chunk 14.3) or `--target` and `--mode` from the CLI (for one-off).
- **Reference (every run):** `./5_README.md`, `../sspx/engines/frame_models/supported_models.md` (moved in Chunk 14.2).
- **Reference (every run):** `../sspx/engines/frame_models/utils_frame_train.py` (the engine and `TARGETS` registry; moved in Chunk 14.2; targets include `parlaspeech_fp_frames`, `parlaspeech_hr_fp_type_frames`, `parlaspeech_hr_fp_phone_frames`, `parlaspeech_primary_stress_frames`, `si_primary_stress_frames`).
- **Reference (every run):** `../sspx/engines/frame_models/config.json` (layered config; frame-specific knobs `head_dropout`, `split_long_instead_of_drop`, `max_audio_seconds`; moved in Chunk 14.3).
- **Reference (every run):** `../BLUEPRINT.md` (Schema, Hard rules).
- **Reference (every run):** `../_shared/rules.md` (FP ranking metric: `f1_nobkg × f1_pos × acc_pos`; never train `fp_phone` on the LDA bootstrap JSONL).
- **Reference (every run):** `../_shared/colors.md` (`FRAME_COLORS` palette for the gold-vs-pred strip plots).

Do NOT load: `../sspx/engines/frame_models/task_list_REF-*.json` (historical). `./__pycache__/`. `../models/` entries not named by this run.

## Process

1. Choose one-off or sweep.
2. **One-off (current form):** `python run_51_classification.py --mode {test|demo|full} --target <key> [--model_name <hf-id>] [--use_gpu]` (reads `../sspx/engines/frame_models/config.json` by default; moved in Chunk 14.3).
3. **Sweep (current form):** `python -u 53_run_task_list.py --mode full --use_gpu [--tasks <path>] [--limit N] [--dry_run]`. The runner reads `../sspx/engines/frame_models/task_list.json` by default (moved in Chunk 14.3). Snapshot it to `task_list_REF-<YYYY-MM-DD>_<tag>.json` before any destructive edit.
4. From Chunk 8 on, use `sspx train frame ...`. From Chunk 9 on, use `sspx run tasklist [path]`.
5. GPU opt-in: `CUDA_VISIBLE_DEVICES=""` before `import torch`. `--use_gpu` reads `shared.reserved_gpu`.

## Outputs

- `../runs/train_frame/<session>/<YYYY-MM-DD>_<HHMMSS>_<dataset>_<model_tag>_<label_key>_<task_type>/` holding `run.log`, `config_snapshot.json`, `epoch_summary.json`, per-epoch `predictions_{dev,test}.jsonl`, frame-strip plots, confusion matrices. `<session>` defaults to the dataset name; override with `--session NAME`. Grouping defined in BLUEPRINT.md and `ref_files/2026-12-22_session_publish_workflow.md`.
- `../models/train_frame/<session>/<same-run-name>/best_model/`.
- Sweep: `../runs/train_frame/<YYYY-MM-DD>_<HHMMSS>_task_list/<row_label>/` + `task_list_summary.csv` at the sweep root.

## Check

- **Who or what checks:** script.
- **Pass criterion:** `epoch_summary.json` reports `f1_nobkg`, `f1_pos`, `acc_pos`, and the composite ranking score `f1_nobkg × f1_pos × acc_pos`. The best model reloads with `from_pretrained` and re-eval reproduces the composite score within rounding.
- **On fail:** stop here. Never report `macro_f1` as the ranking metric; the background class inflates it.

## Delegation prompt

Train one frame-level model or run one tasklist in `5_frame_models/` for slavic-speech-pipeline. Read `5_frame_models/5_README.md` and `sspx/engines/frame_models/utils_frame_train.py` (for the `TARGETS` registry and the frame-specific config fields). Use `python run_51_classification.py` for a single run; use `python -u 53_run_task_list.py` for a sweep. Rank models by `f1_nobkg × f1_pos × acc_pos`, not `macro_f1`. Snapshot `task_list.json` before any destructive edit.
