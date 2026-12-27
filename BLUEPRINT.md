# BLUEPRINT · slavic-speech-pipeline

Stable architecture reference. Edit only when the architecture changes. Bump `Last-updated` and log the change in `LOG.md`.

Last-updated: 2026-12-27

## Purpose

Train and ship speech models for Slavic languages. The pipeline downloads public corpora from CLARIN and Hugging Face, prepares canonical JSONL plus 16 kHz WAV, trains Wav2Vec2 or w2v-BERT heads for instance-level or frame-level tasks, and runs inference. The deliverable is a trained model folder, a batch of predictions, or a published paper number.

## Scope

**In scope.**

- Slavic speech corpora: ParlaSpeech (v3, v4, HR benchmark v1 and v3), ROG-Art, ROG-Dia, Nejc Slovenian stress.
- Instance targets: gender, age, sentiment, filled pause, speaker identification.
- Frame targets: filled pause (binary, type, phone), primary stress.
- Models: `wav2vec2-base`, `wav2vec2-large`, `w2v-bert-2`, `xls-r-300m`, tiny random for test mode.
- Compute: Lenovo P16s for test mode. GPU server index 2 for demo and full.

**Out of scope.**

- ASR training (reuse pretrained decoders only).
- Non-Slavic benchmarks except as sanity checks.
- Streaming inference server (one-shot batch only).

## Hard rules

1. Package name is `sspx`. Console command is `sspx`. The PyPI distribution name is `sspx` (free as of 2026-12-22).
2. `CUDA_VISIBLE_DEVICES=""` before any `import torch`. GPU opts in through `--gpu N`.
3. Config layering, later wins: dataclass default → `shared` → `task_type` → `modes[run_mode]` → tasklist row → CLI flag.
4. Per-mode block carries resource-sensitive knobs. Shared block carries defaults only.
5. Run folder naming (full mode): `runs/{bucket}/{idx}_{name}/{YYYY-MM-DD}_{HHMMSS}_{data}_{task}_{params}/`. `{bucket}` ∈ {`train_instance`, `train_frame`, `inference_instance`, `inference_frame`}. `{idx}_{name}` is the on-disk form of a registered session (see rule 12). Full-mode `sspx train` and `sspx run tasklist` require `--session IDX|NAME` and refuse to create a run folder outside a registered session. The date prefix on the individual run folder is mandatory and non-negotiable — chronological sort inside a session must always work. Two runs never share a folder. Mirror in `models/` for the trained checkpoint. **Throwaway modes (test, demo)** collapse to `runs/{mode}/{YYYY-MM-DD}_{HHMMSS}_{data}_{task}_{params}/` (flat, no bucket or session layering). The entire `runs/{mode}/` and `models/{mode}/` trees are nuked at the start of each throwaway launch so only one throwaway run exists at a time per mode. The date prefix is still mandatory inside; runs still never share a folder.
6. Scaffold files carry a `-WIP` suffix until the engine is wired and the code is proven. Rename to drop the suffix when the file ships.
7. `.py` is the edit target for every jupytext pair. Run `jupytext --sync` after every `.py` edit.
8. CER before WER on Slavic languages. Quote CER in the same sentence as any WER figure.
9. FP model ranking metric is `f1_nobkg × f1_pos × acc_pos`. `macro_f1` is inflated by the background class.
10. Never train `fp_phone` on the LDA bootstrap JSONL. The `phone` field is `none` in every row.
11. Reserved for the future plugin layer (DLC design, v1 aligned 2026-12-22, build deferred to post-chunk-13): `plugin.yaml` is the reserved manifest filename at each plugin's root. `~/.sspx/plugins/<name>/` is the installed-plugin path. `<sspx-repo>/plugins/<name>/` is the dev-mode symlink target. No chunk before chunk-14 (plugin epic) may land code that uses these names for anything else. Full design: `ref_files/2026-12-22_sspx_plugin_architecture_v1.md`.
12. Sessions are persistent, indexed objects tracked in `runs/_sessions.json`. One row per session with `idx`, `name`, `engine`, `status` (`open` | `deleted` | `done`), `created`. Optional fields set on finalization: `winner_path`, `winner_metric`, `winner_score`. Each session is locked to one engine (`instance` or `frame`) at creation. `sspx session new NAME --engine X` allocates the smallest unused positive integer as `idx`. `sspx session rm` is a soft delete — the row stays with `status=deleted`, the `idx` stays taken, the folder is removed from disk, and `sspx session list` renders the name struck-through. `sspx session nuke` is a hard delete — the row is removed entirely, the folder is removed, and the `idx` becomes reusable by the next `new`. Nuke is for throwaway sessions where no history is wanted; rm preserves the trail. `sspx best-model --finalize` runs the finalization ceremony: (1) writes `{session_dir}/results.jsonl` (one row per task × epoch from epoch_summary.json); (2) prompts to wipe all run folders except the winner's `_model/best_model/` tree; (3) flips `status=done` and records `winner_path`, `winner_metric`, `winner_score` in the registry. Done sessions render bold green in `sspx session list`. Only `open` sessions accept new runs. Sessions do not apply to throwaway modes (test, demo) — those stay flat under `runs/{mode}/`.

## Schema

**Canonical JSONL row (speech dataset).** Required: `audio_path` (relative to `SSP_DATA`), `dataset`, `split` (`train` or `dev` or `test`), `schema_version`. Target-dependent fields follow.

**Instance config (`sspx/engines/instance_models/config.json`).** Four sections: `shared`, `classification`, `regression`, `modes`. The `modes` block holds `test`, `demo`, `full`. The `shared.reserved_gpu` field names the GPU index.

**Frame config (`sspx/engines/frame_models/config.json`).** Same four-section shape as instance. Adds `head_dropout`, `split_long_instead_of_drop`, `max_audio_seconds`.

**Inference config (`sspx/engines/inference/config.json`).** Two sections: `shared` and `modes`. Simpler than training. Task names live in `sspx/engines/inference/tasks.json`.

**Tasklist row.** Required: `label`, `target`, `task_type`. Unknown keys are hard errors (typo guard). Full field list in `_templates/tasklist.md` (filled in Chunk 9).

**Run folder.** Contains `run.log`, `events.jsonl`, `config_snapshot.json`, `env_snapshot.txt`, `sspx_version.txt`, `.done_<phase>` sentinel (`phase1_dev`, `phase2_test` for training; `inference` for inference; `row_<label>` for tasklist rows), per-epoch predictions JSONL, metrics, plots, and the best model at `models/{bucket}/{session}/{run_name}/best_model/`. Missing sentinel = "re-run me" signal for `sspx run tasklist` sweep resumption.

**Session.** The unit of work that converges on ONE good model. All runs and tasklists inside a session feed one eventual nomination. Sessions are first-class, persistent, indexed objects as of Chunk 16 (see rule 12) — created with `sspx session new NAME --engine {instance,frame}`, tracked in `runs/_sessions.json`, folder path `runs/{bucket}/{idx}_{name}/`. The publish workflow (nominate → HF card + hero image + session report → results.jsonl aggregation + run-folder wipe) is a follow-up chunk. Full vision: `ref_files/2026-12-22_session_publish_workflow.md`.

## Pipeline

1. `sspx/engines/env_setup` creates the `ssp` CPU env or the `ssp-cuda` GPU env.
2. `sspx/engines/data_prep` downloads corpora to `data/raw/`, unpacks to `data/unpacked/`, writes 16 kHz WAV to `data/processed_audio/`, writes canonical JSONL to `data/processed_jsonl/`.
3. Data analysis and annotation stay on branch `main` as legacy notebook tours (`2_data_analysis/`, `3_annotator/`).
4. `sspx/engines/instance_models` trains utterance-level classifiers and regressors. Writes to `runs/train_instance/<session>/` and `models/train_instance/<session>/`.
5. `sspx/engines/frame_models` trains 50 Hz frame-level classifiers and regressors. Writes to `runs/train_frame/<session>/` and `models/train_frame/<session>/`.
6. `sspx/engines/inference` runs a trained model on new audio. Writes predictions to `runs/inference_frame/<session>/<timestamp>/` (frame_classification live; three other quadrants WIP → `runs/inference_{frame,instance}_{classification,regression}/<session>/`).

## Package layout (target, after Chunk 4b)

```
sspx/
├── cli.py             typer app, dispatch only
├── commands/          one file per verb (download, prep, train, run, infer, doctor, list, env, new)
├── config.py          layered resolution (wires in Chunk 8)
├── paths.py           SSP_DATA, SSP_MODELS, SSP_RUNS (wires in Chunk 7)
├── logging.py         run.log + events.jsonl (wires in Chunk 8)
├── _legacy/           v0 shims that call utils_*_train.py (wires in Chunk 8)
└── defaults/          bundled config.toml and factory assets (wires in Chunk 8)
```

**Verb grammar (locked).** `version`, `doctor`, `env`, `download {hf,clarin}`, `prep dataset`, `train {instance,frame}`, `run tasklist`, `list {targets,tasklists,runs}`, `infer`, `new`. The `new` verb is a scaffolder intended for `new tasklist` / `new config` / `new dataset`; scope not pinned, stub only.

## Links

Pointers resolve against `${PACK_PATH}` and `${ICM_REF}` set in `.local/paths.md` (gitignored). See `.local/paths.md.example`.

- Pack: `${PACK_PATH}`.
- Code-family profile: `${PACK_PATH}/profiles/project-code/SKILL.md`.
- ICM reference: `${ICM_REF}`.
- Fold-back artifact: `PACK_CONTRIBUTIONS.md`.
- Pipeline diagram (future): `docs/img/pipeline.png`.
