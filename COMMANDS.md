# COMMANDS · slavic-speech-pipeline

Copy-paste runbook. One block per step. Status markers: `TODO` · `RUNNING` · `DONE` · `FAILED` · `SKIPPED`.

Newest block on top. Older blocks are never edited. A correction is a new block that names the one it corrects.

> **Branch note (Chunk 14.6, 2026-12-24).** Historical blocks that `cd <chapter>/...` or invoke `python run_*.py`, `python 43_run_task_list.py`, etc. target the pre-`sspx` chapter tree. On `ssp-cli` the chapter dirs are gone; use the `sspx` verbs (`sspx train instance`, `sspx run tasklist sspx/engines/instance_models/task_list_SMOKE.json`, `sspx infer`, …). The legacy recipes still work on branch `main`.

---

## 2026-12-23 · Reproducibility hooks + phase sentinels (Chunk 12)

status: LOCAL DONE. REMOTE PENDING one single-run smoke + one tasklist resume smoke on kt-gpu2.
cmd:
```
mamba activate ssp

# Every run folder now carries three fingerprint files + a .done_<phase> sentinel.
cd 4_instance_models && python run_41_classification.py --mode test --use_gpu --target hr_bench_v1_gender
ls ../runs/test/*/
#   expect: config_snapshot.json, env_snapshot.txt, sspx_version.txt,
#           .done_phase1_dev, .done_phase2_test (+ existing run artifacts)

# Tasklist resume semantics (two rows). First run lands both sentinels; delete
# one, re-run with --list-dir on the same list_root, expect row 1 to re-run
# and row 2 to SKIP.
cd 4_instance_models
sspx run tasklist task_list_SMOKE.json --mode test --gpu 1
#   -> runs/train_instance/<ts>_task_list/<row_label>/.done_row_<row_label>
ls ../runs/train_instance/<list_root>/<row1>/.done_row_<row1>   # exists
rm ../runs/train_instance/<list_root>/<row1>/.done_row_<row1>
sspx run tasklist task_list_SMOKE.json --mode test --gpu 1 --list-dir <existing>
#   -> row 1 re-runs; row 2 "SKIPPED (.done_row_<row2> present)"

# Inference also writes .done_inference at the return.
sspx infer --task fp --mode demo --gpu 1
ls runs/inference_frame/inference_input/*/.done_inference
```
result (local, Lenovo): AST clean on all 8 edited files (3 engines, 3 legacy runners, tasklist orchestrator, new snapshots helper). Round-trip helper call writes the four files with the right content (version lines: `sspx 0.0.1` / `git <SHA>` / `dirty` or empty; config_snapshot keys: `resolved`, `raw_file`, `task_row`, `env`, `run_mode`; sentinel payload: `{"finished": "<iso>", "exit_code": 0, "elapsed_s": <s>}`). Tasklist skip simulation: completed row -> SKIPPED, half-finished row (folder exists, no sentinel) -> RE-RUN, new row -> RE-RUN.
result (remote, kt-gpu2): PENDING. See cmd block above.
notes: New file is `sspx/_legacy/snapshots.py` with `write_run_snapshots(run_dir, cfg, raw_config=None, config_path=None)`, `write_done_sentinel(run_dir, phase, started_at=None)`, `done_sentinel_exists(run_dir, phase)`, and three leaf helpers (`write_config_snapshot`, `write_env_snapshot`, `write_sspx_version`). `pip freeze` is cached per process so tasklist sweeps don't repeat it. `config_snapshot.json` is the MVP shape — resolved cfg + raw file + SSPX_TASK_JSON row + env vars + run_mode. Full per-field provenance (which value came from which layer) is deferred; anyone wanting it can replay the layering from the raw file + task_row + env. The existing `config.json` write in each engine is unchanged. Sentinels are tiny JSON (not empty files) so wall-clock + elapsed_s are visible without re-reading run.log. The tasklist orchestrator also drops `env_snapshot.txt` + `sspx_version.txt` at the list_root so the sweep itself is fingerprinted (per-row `config_snapshot.json` lands inside each row via the child runner).

---

## 2026-12-22 · Deprecation shims — old runners forward to `sspx` (Chunk 11)

status: LOCAL DONE. REMOTE PENDING one shim-invocation smoke on kt-gpu2.
cmd:
```
mamba activate ssp

# The six old runners still work; each prints a one-line deprecation notice
# to stderr, then dispatches in-process to the equivalent sspx verb.
cd 4_instance_models && python run_41_classification.py --mode test --use_gpu
#   stderr: DEPRECATED. Use sspx train instance -m test --gpu <N>. This shim will be removed on 2027-03-01.
cd 4_instance_models && python run_42_regression.py  --mode demo --use_gpu --target parlaspeech_hr_duration
cd 4_instance_models && python 43_run_task_list.py   --mode test --use_gpu --limit 2 --tasks task_list_SMOKE.json
cd 5_frame_models    && python run_51_classification.py --mode test --use_gpu
cd 5_frame_models    && python 53_run_task_list.py   --mode test --use_gpu --limit 2
cd 6_inference       && python run_63_frame_classification_inference.py --task fp --mode demo --use_gpu

# The original pre-shim runners are preserved at <name>.legacy.py — read-only reference.
ls 4_instance_models/*.legacy.py 5_frame_models/*.legacy.py 6_inference/*.legacy.py

# --config override is NOT supported by the shim; use the sspx form or invoke .legacy.py.
python 4_instance_models/run_41_classification.py --config /tmp/other.json
#   stderr: DEPRECATED. --config override is not supported by the sspx shim. Use ... or invoke run_41_classification.legacy.py directly ...
#   exit 2

# run_65 (primary_stress inference) parked at 6_inference/legacy/ (untracked); use the sspx form instead.
sspx infer --task primary_stress --mode demo --gpu 1
```
result (local, Lenovo): AST clean on 6 shims. `--help` renders byte-equivalent surfaces to each `.legacy.py` original (modulo docstring change). Smoke: `43_run_task_list.py --dry_run --limit 1 --tasks task_list_SMOKE.json` → stderr line `"DEPRECATED. Use sspx run tasklist task_list_SMOKE.json -m demo --dry-run --limit 1. This shim will be removed on 2027-03-01."` then sspx dry-run plan. `--config /tmp/fake_config.json` rejected with the pointer message, exit 2.
result (remote, kt-gpu2): PENDING. One target smoke e.g. `cd 4_instance_models && python run_41_classification.py --mode test --use_gpu --target hr_bench_v1_gender` → confirm stderr notice + run folder lands at `runs/train_instance/<session>/<ts>_<...>/` (i.e. the shim's dispatch reached the current sspx engine, not the old flat path).
notes: Seven live runners targeted in V2 Chunk 11; six were tracked (ran through `git mv <name>.py <name>.legacy.py` then had new shim written). The seventh — `6_inference/run_65_primary_stress_inference_test.py` — was untracked (never committed; working-tree-only from 2026-11-03), so `git mv` refused it. Parked under `6_inference/legacy/` (untracked) per Ivan's "legacy folder for scripts that fall outta fashion" convention. No shim for run_65 — users move to `sspx infer --task primary_stress`. The three `-WIP` scaffold runners (`run_61`, `run_62`, `run_64`) are left untouched per Ivan: they never shipped an engine, so there is nothing to forward to; sspx-side already hard-errors their quadrants with a port-plan pointer. Shim dispatch is in-process (`sys.argv` swap + `from sspx.cli import app; app()`) not subprocess, so pre-existing log redirection in tmux keeps working and the ~1 s subprocess startup overhead is skipped. Shim surfaces preserve the legacy underscore style for argparse (`--use_gpu`, `--dry_run`, `--list_dir`, `--run_name`, `--audio_dir`, `--model_name`) and the shim does the underscore→dash translation on the sspx side so `sspx --help` keeps the Typer-style dashes.

---

## 2026-12-22 · Streamline `runs/` by chapter×shape + session (`--session NAME`)

status: LOCAL DONE. REMOTE PENDING end-to-end smoke on the new layout.
cmd:
```
mamba activate ssp

# `sspx --help` now lists verbs in pipeline order:
#   env, download, prep, train, run, list, infer, new, version, doctor
sspx --help

# Training. --session groups related runs under one bucket.
# Default session = dataset name (train_records[0]["dataset"]).
sspx train instance -t hr_bench_v1_gender -m test --gpu 1
#   -> runs/train_instance/ParlaSpeech-HR-benchmark-v1/<ts>_<...>_classification/
sspx train instance -t hr_bench_v1_gender -m test --gpu 1 --session tuesday_sweep
#   -> runs/train_instance/tuesday_sweep/<ts>_<...>_classification/
sspx train frame -t parlaspeech_hr_fp_frames -m test --gpu 1 --session fp_arch_v3
#   -> runs/train_frame/fp_arch_v3/<ts>_<...>/

# Inference. --session defaults to Path(audio_dir).name.
# Convention: data/inference_input/<session>/*.wav for auto-detection.
sspx infer --task fp --mode demo --gpu 1 --audio data/inference_input/parliamentary
#   -> runs/inference_frame/parliamentary/<ts>_parliamentary_<...>_fp_frame_classification/
sspx infer --task fp --mode demo --gpu 1   # audio_dir defaults to data/inference_input
#   -> runs/inference_frame/inference_input/<ts>_<...>  (legacy flat; use --session or a subfolder to group)

# Tasklists (sspx run tasklist and 43/53 legacy) now land under the engine bucket:
cd 4_instance_models && sspx run tasklist task_list_SMOKE.json --mode test --gpu 1
#   -> runs/train_instance/<ts>_task_list/<row_label>/
cd 5_frame_models && sspx run tasklist --mode test --gpu 1 --list-dir fp_type_sweep
#   -> runs/train_frame/fp_type_sweep/<row_label>/
```
result (local, Lenovo): grammar wired; --session flag reaches every dispatcher; AST clean on 16 edited files; path simulation produces the expected four-layer shapes (`runs/{bucket}/{session}/{ts}_{...}/`); links.py 99 OK. The old `runs/{test|demo|full}/` layout is gone for NEW runs; existing folders are historical.
result (remote, kt-gpu2): PENDING. First verify target (small): `sspx train instance -t hr_bench_v1_gender -m test --gpu 1 --session smoke_run`; confirm the output lands at `runs/train_instance/smoke_run/<ts>_<...>/`. Second verify (inference): `sspx infer --task fp --mode demo --gpu 1 --audio data/inference_input/parliamentary` → `runs/inference_frame/parliamentary/<ts>_<...>/`.
notes: Layout contract (BLUEPRINT.md rule 5, [[feedback-run-folder-naming]] memory): `runs/{bucket}/{session}/{YYYY-MM-DD}_{HHMMSS}_{data}_{task}_{params}/` with `{bucket}` ∈ {`train_instance`, `train_frame`, `inference_instance`, `inference_frame`}. Date prefix on the individual run folder is MANDATORY and non-negotiable — `--session NAME` names the parent folder, never replaces the date on the run itself. Session default = corpus name for training, `Path(audio_dir).name` for inference. `models/` mirrors the same bucket+session shape so the trained-checkpoint tree stays paired with the runs tree. Session is a first-class concept because a session's purpose is to converge on ONE good model (see `project-sessions-publish-workflow` memory + `ref_files/2026-12-22_session_publish_workflow.md`); the future `sspx publish` verb will nominate the winner, auto-generate an HF card + hero image + session report, then nuke the rest of the session's runs/ + models/ to reclaim disk. That ceremony is DEFERRED; Chunk 10.5 only lands the layout.

---

## 2026-12-22 · Run inference on new audio with `sspx infer`

status: LOCAL DONE (dispatcher + grammar). REMOTE PENDING end-to-end run.
cmd:
```
mamba activate ssp

# Help surface
sspx infer --help

# Frame classification -- the live quadrant. Two tasks ship: fp, primary_stress.
sspx infer --task fp              --mode demo --gpu 1
sspx infer --task primary_stress  --mode demo --gpu 1

# Override the audio folder; the engine walks it (point at a FOLDER, not a file).
sspx infer --task fp --mode full --gpu 1 --audio data/inference_input/parliamentary

# Pin a specific model checkpoint; override the registry's model_name.
sspx infer --task primary_stress --mode full --gpu 1 \
    --model-name runs/grid_20260828-115757/classla_lr1e5_25ep/_model/best_model

# WIP quadrants (frame_regression, instance_classification, instance_regression)
# hard-error with a port-plan pointer -- no silent fallthrough.
sspx infer --task gender          # exits 1 once a 'gender' row exists in instance_classification
sspx infer --task does_not_exist  # exits 1 with the list of known tasks

# Equivalence note: run_65_primary_stress_inference_test.py is a hard-coded
# convenience wrapper around utils_frame_infer with TASK='primary_stress'.
# `sspx infer --task primary_stress` does the same thing. Prefer the sspx form.
```
result (local, Lenovo): grammar wired. `sspx infer --help` renders with --task / --mode / --gpu / --audio / --model-name / --run-name. Missing --task -> "--task is required", exit 2. Unknown task -> "task 'X' not found in 6_tasks.json. Known tasks: ['fp', 'primary_stress']", exit 1. Bad --mode -> "--mode must be test|demo|full", exit 2. WIP quadrants raise NotImplementedError with pointers to 61/62/64-WIP + utils_instance_infer.py's port plan (verified with monkey-patched 6_tasks.json). No actual inference runs on the Lenovo per policy.
result (remote, kt-gpu2): PENDING. First verify target: `sspx infer --task fp --mode demo --gpu 1`. Confirm `runs/<ts>_<data>_<model_tag>_fp_frame_classification/inference.jsonl` exists, row count matches the cap_files, and `raw_events` + `postproc_events` arrays are populated.
notes: Dispatcher is `sspx/_legacy/infer.py`. It reads `6_tasks.json`, finds the task's quadrant (scanning all four), and forwards to `6_inference/run_63_frame_classification_inference.py` with `--task`, `--mode`, `--audio_dir`, `--model_name`, `--run_name`, `--use_gpu`. `--gpu N` sets `SSPX_GPU_OVERRIDE=N` in the subprocess env; `run_63_*.py` got the same one-line patch as `run_41/42/51` (env var wins over `shared.reserved_gpu`). Output path follows chapter convention via `utils_frame_infer.make_run_name` (`{YYYY-MM-DD}_{HHMMSS}_{data}_{model_tag}_{task_name}_classification/`). Snapshot files (`config_snapshot.json`, `env_snapshot.txt`, `sspx_version.txt`) and `.done_<phase>` resume sentinels land in Chunk 12 per its spec.

---

## 2026-12-22 · Sweep a tasklist with `sspx run tasklist`

status: DONE (verified end-to-end on GPU box; both engines)
cmd:
```
mamba activate ssp

# Help surface
sspx run --help
sspx run tasklist --help

# Preferred smoke recipe: 2-row gender sweep, 4 epochs, visible metric movement in ~2 minutes.
cd 4_instance_models
sspx run tasklist task_list_SMOKE.json --mode test --gpu 1

# Zero-arg: read ./task_list.json; engine auto-detected from cwd.
sspx run tasklist --dry-run                      # list the 9 rows, exit
sspx run tasklist --mode test --limit 2 --gpu 1  # smoke run, first 2 rows (BUT: fp_type/sentiment caps don't converge; see SMOKE recipe above)

cd ../5_frame_models
sspx run tasklist --dry-run                      # list the 15 rows, exit
sspx run tasklist --mode full --gpu 1            # live sweep (long)

# Explicit path + engine override (anywhere)
sspx run tasklist 4_instance_models/task_list_REF-2026-11-20.json --engine instance --mode demo --gpu 1

# Reuse a prior list_root -> rows with existing non-empty folders are SKIPPED.
sspx run tasklist --list-dir 2026-12-22_184500_task_list --mode test --gpu 1
```
result (local, Lenovo): grammar wired. `sspx run --help` and `sspx run tasklist --help` render. Dry-run on `4_instance_models/task_list.json` prints 9 rows; dry-run on `5_frame_models/task_list.json` prints 15 rows. Bad mode -> exit 2, bad engine -> exit 2, bad cwd (no --engine) -> "cannot auto-detect engine from cwd", exit 2.
result (remote, kt-gpu2): both engines ran clean end-to-end on 2026-12-22 ~18:45 (ssp-cli @ 2026-12-22 commit). Chapter-4: 2 instance rows (sentiment-3 on ROG-Dia) -> CSV + PNG + per-task folders landed under `runs/test/2026-12-22_184153_task_list/`, total 3m 7s. Chapter-5: 2 frame rows (fp_type on parlaspeech-hr) -> same artifact set under `runs/test/2026-12-22_184500_task_list/`, total 2m 51s. Both sweeps produced duds (no metric movement) -- expected: fp_type and sentiment-3 do not converge on test-mode caps (64/16/16). Use `task_list_SMOKE.json` (gender, 4 epochs) for honest "is it broken?" smoke tests.
notes: Orchestrator is `sspx/_legacy/tasklist.py`. Each row subprocess-dispatches through the Chunk-8 shims (`sspx._legacy.instance` / `.frame`) with `SSPX_TASK_JSON=<row dict>` carrying per-row `Config` overrides (typo guard matches `43_run_task_list.py`'s) and `SSPX_RUN_DIR_OVERRIDE=<list_root>/<row.label>` pinning the output folder. Runners write `_sspx_task_result.json` at the end so the parent can aggregate metrics. CSV schema is byte-identical to `43_run_task_list.py` (instance) or `53_run_task_list.py` (frame) so Chunk 11's deprecation forwarders can drop in. Template at `_templates/tasklist.md` documents every field, precedence, and three worked examples. `--gpu 1` is the current standing default on the shared GPU box (the free slot moves; `1` is pinned until further notice).

---

## 2026-12-22 · Train one model with `sspx train {instance,frame}`

status: DONE (verified end-to-end on GPU box)
cmd:
```
mamba activate ssp

# Help surface (local)
sspx train --help
sspx train instance --help
sspx train frame --help

# Instance classification, CPU (local smoke)
sspx list targets                                   # pick a target
sspx train instance -t hr_bench_v1_gender -m test   # test mode, CPU

# Instance regression (dispatches to run_42)
sspx train instance -t parlaspeech_si_sentiment_regr_200h -m test --task-type regression

# Frame classification, GPU (remote)
sspx train frame -t parlaspeech_hr_fp_frames -m test --gpu 1

# Frame regression (hard error, as designed)
sspx train frame -t X --task-type regression        # exits 1 with pointer
```
result (local, Lenovo): grammar wired. `sspx train --help` and the two sub-verb helps render with --target / --mode / --task-type / --gpu / --model-name. Frame regression -> "not wired yet -- see 52_train_frame_regression-WIP.py and project_fp_regression_head memory", exit 1. Bad mode -> "--mode must be test|demo|full", exit 2. No actual training runs on the Lenovo per policy.
result (remote, kt-gpu2): `sspx train instance -t hr_bench_v1_gender -m test --gpu 1` ran end-to-end on 2026-12-22 18:21; run folder `runs/test/2026-12-22_181851_ParlaSpeech-HR-benchmark-v1_tiny-random-w2v2_speaker_gender_classification/` matches the naming contract; both phases converged, best_model saved, total wall time 14 s.
notes: Dispatches through `sspx/_legacy/instance.py` (run_41 / run_42 based on --task-type) and `sspx/_legacy/frame.py` (run_51). `--gpu N` sets `SSPX_GPU_OVERRIDE=N` in the subprocess env and passes `--use_gpu`; the three child runners read `SSPX_GPU_OVERRIDE` with a one-line edit (falls back to `shared.reserved_gpu` from the per-chapter config when unset). Snapshot files (`config_snapshot.json`, `env_snapshot.txt`, `sspx_version.txt`) that V2 Chunk 8's verify names explicitly are deferred to Chunk 12 per that chunk's spec.

---

## 2026-12-22 · Prep a corpus to canonical JSONL with `sspx prep dataset`

status: LOCAL DONE (dispatcher + grammar). REMOTE PENDING end-to-end run.
cmd:
```
mamba activate ssp

# Help and discovery
sspx prep --help
sspx prep dataset --help           # lists the 5 keys in the argument hint

# Keys: rog-art | rog-dia | parlaspeech | ps-bench-v1 | ps-bench-v3
# Modes: test | demo | full (test honored by rog-art, rog-dia, parlaspeech;
#        ps-bench-v1 is superseded; ps-bench-v3 has a stub test_mode, not wired)

# Example (remote, GPU box):
sspx prep dataset ps-bench-v1                      # smallest, downloads via HF load_dataset
sspx prep dataset rog-art --mode test              # test_mode=True, writes to data/test_processed_jsonl/
sspx prep dataset parlaspeech --mode test          # same pattern
```
result (local, Lenovo): grammar wired. `sspx prep --help` and `sspx prep dataset --help` render. Bad key -> "Unknown dataset key 'nope'. Valid keys: [...]", exit 1. Bad mode -> "--mode must be test|demo|full", exit 2. No end-to-end prep runs on the Lenovo per policy (no downloads on this box).
result (remote): PENDING. Run on the GPU box: `git fetch && git checkout ssp-cli && pip install -e . && sspx prep dataset ps-bench-v1` and confirm the JSONL in `data/processed_jsonl/` matches the reference.
notes: Dispatches through `sspx/_legacy/prep.py` which maps the 5 keys to script paths and runs each via `python -u <script>` in a subprocess with `SSPX_MODE=<mode>` in the environment. The three mode-aware scripts (`11a`, `11b`, `11c`) read `SSPX_MODE` right after `cfg = Config()` and set `cfg.test_mode = True` when it is `test`. `11e` has a stub `test_mode` field for interface parity but no wiring. `11d` is superseded; no test mode planned.

---

## 2026-12-22 · Download a CLARIN corpus or HF repo with `sspx download`

status: DONE
cmd:
```
mamba activate ssp

# CLARIN: single dataset
sspx download clarin ROG-Dialog-v2 --dry-run      # plan only
sspx download clarin ROG-Dialog-v2                # real

# CLARIN: shorthand expands to 5 datasets
sspx download clarin ParlaSpeech-v4 --dry-run

# HF: any repo id (populates stock_models/hub as HF cache)
sspx download hf hf-internal-testing/tiny-random-wav2vec2 --dry-run
sspx download hf hf-internal-testing/tiny-random-wav2vec2
```
result: `sspx download clarin ROG-Dialog-v2 --dry-run` -> `1 file(s) planned`, exit 0. `sspx download clarin ParlaSpeech-v4 --dry-run` -> 5 files planned across the five v4 transcripts (shorthand expansion). `sspx download hf hf-internal-testing/tiny-random-wav2vec2` -> `snapshot at stock_models/hub/.../snapshots/9123c4c8...`, exit 0 (idempotent against the HF cache). Unknown CLARIN key prints the valid-keys list and exits 1.
notes: Dispatches through `sspx/_legacy/download.py` which sys-path-shims `1_data_prep/utils_download.py`. HF cache lives at `stock_models/hub/` because `sspx` sets `HF_HOME=<repo>/stock_models` if the env var is not already set. Each attempt (including dry-run) appends one JSONL line to `sspx_download.log` next to the artifact: `data/raw/<dataset>/sspx_download.log` for CLARIN, `stock_models/hub/models--<org>--<name>/sspx_download.log` for HF. Download-only; unpack is a separate step (future `sspx prep` or `sspx unpack`).

---

## 2026-12-22 · Discover targets, tasklists, runs with `sspx list`

status: DONE
cmd:
```
mamba activate ssp
sspx list targets
sspx list tasklists
sspx list runs
```
result: `list targets` prints 13 instance + 5 frame targets by ast-walking the legacy engines (no torch import). `list tasklists` prints 13 task_list*.json files with row counts. `list runs` prints the N most-recent run folders under `runs/`.
notes: `list targets` collects every `TARGETS[key] = ...` subscript write plus any `TARGETS = {...}` dict literal. Robust to frame's helper-function population (`_add_*_targets(TARGETS)`).

---

## 2026-12-22 · Print resolved env with `sspx env`

status: DONE
cmd:
```
mamba activate ssp
sspx env
```
result: Prints `sys.executable`, `REPO_ROOT`, `${PACK_PATH}`, `${ICM_REF}`, repo-relative `data/` `runs/` `models/` `stock_models/`, and `CUDA_VISIBLE_DEVICES`. Full config-driven printout defers to Chunk 8.

---

## 2026-12-22 · Run `sspx doctor` (Chunk 5b extended)

status: DONE
cmd:
```
mamba activate ssp
unset CUDA_VISIBLE_DEVICES
sspx doctor
```
result: `doctor: 9/9 checks passed`, exit 0 on this Lenovo. Checks: `ssp` env (accepts ssp or ssp-cuda), `${PACK_PATH}`/`${ICM_REF}` resolve, `CUDA_VISIBLE_DEVICES` empty or unset, `data/` `runs/` `models/` `stock_models/` writable, torch importable (2.10.0), GPU count via `nvidia-smi -L` (0 on Lenovo, "CPU-only box"), disk space >= 20 GB per dir, `_tools/links.py` passes, `_tools/symlinks.py` reports zero broken.
notes: Supersedes the 6-check version from Chunk 5 (same date). torch import sets `CUDA_VISIBLE_DEVICES=""` first to honor hard rule 3. Each fail still prints a one-line fix hint.

---

## 2026-12-22 · Validate the ICM shell links

status: DONE
cmd:
```
mamba activate ssp
python _tools/links.py
```
result: `links.py: 99 links OK` (re-run on 2026-12-22 12:45 after Chunk 4 landed).
notes: Run from the repo root. The script has no third-party dependencies. Non-zero exit means one or more references are broken.

---

## 2026-12-22 · Install `sspx` in editable mode

status: DONE
cmd:
```
mamba activate ssp
pip install -e .
sspx --help
```
result: `sspx` on PATH. `--help` lists `version`, `doctor`, `prep`, `train`, `run`, `infer`. Every verb but `version` is a Chunk-N stub that exits with code 2.
notes: Run from the repo root. Each stub names the chunk where its engine lands.

---
