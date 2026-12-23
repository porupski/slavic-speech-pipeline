# 6_inference — run a trained model on new audio

One job: load a trained instance-level or frame-level model and emit predictions for a batch of audio files.

## Inputs

- **Working (this run):** a trained model folder at `../models/<run-name>/best_model/`.
- **Working (this run):** an audio batch, either `../data/processed_audio/<corpus>/` or a bespoke folder named in `../sspx/engines/inference/config.json`.
- **Reference (every run):** `./6_README.md`.
- **Reference (every run):** `../sspx/engines/inference/config.json` (shared caps, run modes; moved in Chunk 14.3).
- **Reference (every run):** `../sspx/engines/inference/tasks.json` (named task presets: model path, task name, post-processing; moved in Chunk 14.3).
- **Reference (every run):** `../sspx/engines/inference/utils_instance_infer.py` or `../sspx/engines/inference/utils_frame_infer.py` (moved in Chunk 14.2).
- **Reference (every run):** `../sspx/engines/inference/vowels_by_language.json` (frame post-processing for stress; moved in Chunk 14.3).
- **Reference (every run):** `../BLUEPRINT.md` (Schema, Hard rules).

Do NOT load: training-only files from the run folder (optimizer state, per-epoch predictions). `./__pycache__/`. Scaffold files that still carry the `-WIP` suffix unless the task explicitly points at them.

## Process

1. Pick the model and the task preset.
2. **Current form, frame classification (live):** `python run_63_frame_classification_inference.py --mode {test|demo|full}` (reads `../sspx/engines/inference/config.json` by default; moved in Chunk 14.3).
3. **Current form, other tasks:** the `run_61_*`, `run_62_*`, `run_64_*`, `run_65_*` runners carry a `-WIP` suffix. Treat them as scaffolds, not as a shipped interface.
4. **Chunk 10 (live):** `sspx infer --task {fp|primary_stress} [--mode {test|demo|full}] [--gpu N] [--audio PATH] [--model-name NAME] [--run-name NAME]`. Dispatcher auto-detects the quadrant from `../sspx/engines/inference/tasks.json` and forwards to `sspx/engines/inference/run_frame_classification.py`. Tasks under the three WIP quadrants hard-error with a pointer to their port plan.
5. GPU opt-in: `CUDA_VISIBLE_DEVICES=""` before `import torch`. The runner reads `shared.reserved_gpu` from `../sspx/engines/inference/config.json` and opts in only when `--use_gpu` is set or when `shared.use_cuda` is `true`.

## Outputs

- `../runs/inference_frame/<session>/<YYYY-MM-DD>_<HHMMSS>_<data>_<model_tag>_<task_name>_classification/` holding `inference.jsonl`, optional `textgrids/`, `examples.png`, `run_summary.txt`. `<session>` defaults to `Path(audio_dir).name` (so `data/inference_input/parliamentary/` → session=`parliamentary`); override with `--session NAME`. Grouping defined in BLUEPRINT.md and `ref_files/2026-12-22_session_publish_workflow.md`.

## Check

- **Who or what checks:** script.
- **Pass criterion:** `predictions.jsonl` row count matches the audio file count (or the frame count for frame tasks). No row carries a null `pred_raw`. The log reports non-zero audio seconds processed.
- **On fail:** stop here. Do not promote the predictions into a deliverable.

## Delegation prompt

Run inference for one task in `6_inference/` for slavic-speech-pipeline. Read `6_inference/6_README.md`, `sspx/engines/inference/config.json`, and `sspx/engines/inference/tasks.json`. Use `sspx infer --task <task> [--mode M] [--gpu N] [--audio PATH] [--session NAME]` (Chunk 10, live). For instance tasks, the dispatcher hard-errors with a port-plan pointer (quadrants 61, 62 are scaffolds). Output lands at `../runs/inference_frame/<session>/<YYYY-MM-DD>_<HHMMSS>_<data>_<model_tag>_<task_name>_classification/`. Do not commit anything under `../runs/`.
