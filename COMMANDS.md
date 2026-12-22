# COMMANDS · slavic-speech-pipeline

Copy-paste runbook. One block per step. Status markers: `TODO` · `RUNNING` · `DONE` · `FAILED` · `SKIPPED`.

Newest block on top. Older blocks are never edited. A correction is a new block that names the one it corrects.

---

## 2026-12-22 · Sweep a tasklist with `sspx run tasklist`

status: LOCAL DONE (grammar + dry-run). REMOTE PENDING end-to-end sweep.
cmd:
```
mamba activate ssp

# Help surface
sspx run --help
sspx run tasklist --help

# Zero-arg: read ./task_list.json; engine auto-detected from cwd.
cd 4_instance_models
sspx run tasklist --dry-run                      # list the 9 rows, exit
sspx run tasklist --mode test --limit 2 --gpu 3  # smoke run, first 2 rows

cd ../5_frame_models
sspx run tasklist --dry-run                      # list the 15 rows, exit
sspx run tasklist --mode full --gpu 3            # live sweep (long)

# Explicit path + engine override (anywhere)
sspx run tasklist 4_instance_models/task_list_REF-2026-11-20.json --engine instance --mode demo --gpu 2

# Reuse a prior list_root → rows with existing non-empty folders are SKIPPED.
sspx run tasklist --list-dir 2026-12-22_181851_task_list --mode test --gpu 3
```
result (local, Lenovo): grammar wired. `sspx run --help` and `sspx run tasklist --help` render. Dry-run on `4_instance_models/task_list.json` prints 9 rows; dry-run on `5_frame_models/task_list.json` prints 15 rows. Bad mode -> exit 2, bad engine -> exit 2, bad cwd (no --engine) -> "cannot auto-detect engine from cwd", exit 2. No end-to-end sweeps on the Lenovo per policy.
result (remote): PENDING. Run on the GPU box: `cd 4_instance_models && sspx run tasklist --mode test --limit 2 --gpu 3`. Confirm `runs/test/<ts>_task_list/task_list_summary.csv` has 2 rows and `task_list_summary.png` renders. Re-run with `--list-dir <same name>` and confirm both rows print SKIPPED.
notes: Orchestrator is `sspx/_legacy/tasklist.py`. Each row subprocess-dispatches through the Chunk-8 shims (`sspx._legacy.instance` / `.frame`) with `SSPX_TASK_JSON=<row dict>` carrying per-row `Config` overrides (typo guard matches `43_run_task_list.py`'s) and `SSPX_RUN_DIR_OVERRIDE=<list_root>/<row.label>` pinning the output folder. Runners write `_sspx_task_result.json` at the end so the parent can aggregate metrics. CSV schema is byte-identical to `43_run_task_list.py` (instance) or `53_run_task_list.py` (frame) so Chunk 11's deprecation forwarders can drop in. Template at `_templates/tasklist.md` documents every field, precedence, and three worked examples.

---

## 2026-12-22 · Train one model with `sspx train {instance,frame}`

status: LOCAL DONE (dispatcher + grammar). REMOTE PENDING end-to-end run.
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
sspx train frame -t parlaspeech_hr_fp_frames -m test --gpu 3

# Frame regression (hard error, as designed)
sspx train frame -t X --task-type regression        # exits 1 with pointer
```
result (local, Lenovo): grammar wired. `sspx train --help` and the two sub-verb helps render with --target / --mode / --task-type / --gpu / --model-name. Frame regression -> "not wired yet — see 52_train_frame_regression-WIP.py and project_fp_regression_head memory", exit 1. Bad mode -> "--mode must be test|demo|full", exit 2. No actual training runs on the Lenovo per policy.
result (remote): PENDING. Run on the GPU box: `git fetch && git checkout ssp-cli && git pull && pip install -e . && sspx train instance -t hr_bench_v1_gender -m test --gpu 3` and confirm a run folder lands under `runs/`.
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
