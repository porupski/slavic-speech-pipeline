# COMMANDS · slavic-speech-pipeline

Copy-paste runbook. One block per step. Status markers: `TODO` · `RUNNING` · `DONE` · `FAILED` · `SKIPPED`.

Newest block on top. Older blocks are never edited. A correction is a new block that names the one it corrects.

---

## 2026-12-22 · Run `sspx doctor`

status: DONE
cmd:
```
mamba activate ssp
unset CUDA_VISIBLE_DEVICES
sspx doctor
```
result: `doctor: 6/6 checks passed`, exit 0. Verified fail path with `CUDA_VISIBLE_DEVICES=2 sspx doctor` → `5/6`, exit 1, fix hint printed.
notes: Six checks: `ssp` env active, `${PACK_PATH}`/`${ICM_REF}` resolve, `CUDA_VISIBLE_DEVICES` empty or unset, `data/` `runs/` `models/` `stock_models/` writable, `_tools/links.py` passes, `_tools/symlinks.py` reports zero broken. Each fail prints a one-line fix hint.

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
