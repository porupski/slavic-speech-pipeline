# COMMANDS · slavic-speech-pipeline

Copy-paste runbook. One block per step. Status markers: `TODO` · `RUNNING` · `DONE` · `FAILED` · `SKIPPED`.

Newest block on top. Older blocks are never edited. A correction is a new block that names the one it corrects.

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
