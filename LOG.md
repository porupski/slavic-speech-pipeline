# LOG · slavic-speech-pipeline

Append-only session journal. Newest entry on top. Every entry datetime-stamped from the system clock (`date '+%Y-%m-%d %H:%M'`). Never edit old entries. A correction is a new entry that names the one it corrects.

Log each relevant step: a file created, moved, or materially changed; a decision and its reason; a run launched or finished (command + output dir); a dead end; a handoff prompt written. Do not log individual tool calls.

---

## 2026-12-22 14:28 · Chunk 7 landed on branch `ssp-cli` (dispatcher only; end-to-end verify pending on GPU box)
- **what:** wired `sspx prep dataset <key> [--mode test|demo|full]`. New file `sspx/_legacy/prep.py` maps the five dataset keys to `1_data_prep/11?_*.py` script paths and runs each via `python -u <script>` subprocess with `SSPX_MODE=<mode>` in the environment. New file `sspx/commands/prep.py` is the Typer sub-app. Edited `sspx/cli.py` to drop the inline stub and `add_typer` the real sub-app. Touched four prep scripts to honor `SSPX_MODE`: `11a`, `11b`, `11c` set `cfg.test_mode = True` when `SSPX_MODE=test`; `11e` gains a stub `test_mode: bool = False` field for interface parity (not wired to any slicing yet). All four `.py` edits re-synced to their `.ipynb` pairs via `jupytext --sync`.
- **where:** `sspx/_legacy/prep.py` (new), `sspx/commands/prep.py` (new), `sspx/cli.py` (edit), `1_data_prep/{11a,11b,11c,11e}_*.{py,ipynb}` (edit + sync), `COMMANDS.md`, `LOG.md`.
- **why:** Chunk 7 of V2 plan. Gives one CLI verb for the five prep notebooks; the notebooks stay the exploratory surface, the CLI becomes the headless one. `SSPX_MODE` env-var plumbing is the minimum-invasive way to carry `--mode` through without refactoring the scripts.
- **decisions:** (a) 11a/11b/11c get a 4-line SSPX_MODE override block right after `cfg = Config()`; `os` is imported inline (`import os as _sspx_os`) so the edit is self-contained and doesn't touch the existing import block. (b) 11d (`ps-bench-v1`) is superseded; `--mode test` on it warns and runs full. (c) 11e (`ps-bench-v3`) gains a stub `test_mode: bool = False` field with a comment pointing at a future benchmark v4 as the real wiring. (d) CLI exposes only `--mode` as V2 specifies; a TODO in `sspx/commands/prep.py` notes that per-dataset knobs (lang, version, num_workers, fp_context_s, ...) may land later if a tuning use case arises. (e) No downloads on this Lenovo per Ivan's policy; end-to-end verify is deferred to the GPU box.
- **verified (local, Lenovo):** `sspx prep --help` and `sspx prep dataset --help` render with the 5 keys in the argument hint. Bad key -> "Unknown dataset key 'nope'. Valid keys: [...]", exit 1. Bad mode -> "--mode must be test|demo|full", exit 2. `ast.parse` passes on all four edited prep scripts plus the three new/edited sspx files. `python _tools/links.py` -> 99 links OK.
- **pending (remote, GPU box):** `git fetch && git checkout ssp-cli && pip install -e . && sspx prep dataset ps-bench-v1` and confirm the JSONL in `data/processed_jsonl/` matches the reference. Same branch is pushed to `origin/ssp-cli`; no new repo needed.
- **next:** Chunk 8 — `sspx train {instance,frame}`. Wraps `utils_instance_train.py` and `utils_frame_train.py` through `sspx/_legacy/instance.py` and `sspx/_legacy/frame.py` (both scaffolded in 4b). Config layering + run folder naming + GPU opt-in land here.

---

## 2026-12-22 13:55 · Chunk 6 landed on branch `ssp-cli`
- **what:** wired `sspx download` with two sub-verbs. New file `sspx/_legacy/download.py` is the first real legacy shim (drops `-WIP` from the 4b scaffold): sys-path-shims `1_data_prep/utils_download.py`, re-exports the CLARIN + HF helpers, adds two orchestrators `download_clarin_dataset(key, dry_run, force) -> list[Path]` and `download_hf_repo(repo_id, dry_run, force, repo_type) -> Path`. New file `sspx/commands/download.py` replaces the 4b stub with a real engine: `clarin <key> [--dry-run] [--force]` and `hf <repo> [--dry-run] [--force] [--repo-type]`. Edited `sspx/cli.py` to drop the inline `download_hf`/`download_clarin` stubs and `add_typer(download_cmd.download_app, name="download")` instead. Every attempt (including dry-run) appends one JSONL line to `sspx_download.log` next to the artifact.
- **where:** `sspx/_legacy/download.py` (new, drops -WIP), `sspx/commands/download.py` (overwrites 4b stub), `sspx/cli.py` (edit), `COMMANDS.md`, `LOG.md`.
- **why:** Chunk 6 of V2 plan. Gives Ivan one verb for the two download sources the pipeline actually uses, with the same dry-run/force semantics on both. Leaves the chapter-1 notebook untouched (it stays the pretty exploratory surface); the CLI is the headless surface for automation.
- **decisions:** (a) HF cache lives at `stock_models/hub/` because sspx sets `HF_HOME=<repo>/stock_models` if the env var is not already set (preserves whatever the user has configured elsewhere). (b) `sspx_download.log` is JSONL, append-only, one line per attempt, written to `data/raw/<dataset>/` (CLARIN) or `stock_models/hub/models--<org>--<name>/` (HF). Keeps the audit trail greppable. (c) Download-only; unpack is deferred to a separate chunk because future ParlaSpeech releases may ship novel archive layouts and bundling unpack into download would wedge the shim. (d) CLARIN key arg is case-sensitive against the registry (shorthands and dataset names both work); unknown keys fail with the valid-keys list.
- **verified:** `sspx download clarin ROG-Dialog-v2 --dry-run` -> 1 file planned, exit 0. `sspx download clarin ParlaSpeech-v4 --dry-run` -> 5 files planned across the five v4 transcripts (shorthand expansion). `sspx download hf hf-internal-testing/tiny-random-wav2vec2` -> real snapshot resolve against the HF cache (`stock_models/hub/models--hf-internal-testing--tiny-random-wav2vec2/snapshots/9123c4c8...`), exit 0. `sspx download clarin not-a-real-key` -> valid-keys list printed to stderr, exit 1. JSONL log entries confirmed in both `data/raw/ROG-Dialog-v2/sspx_download.log` and `stock_models/hub/models--hf-internal-testing--tiny-random-wav2vec2/sspx_download.log`.
- **next:** Chunk 7 — `sspx prep dataset`. Wraps the `11a..11e_prep_*.py` scripts under `sspx prep dataset <key> [--mode test|demo|full]`.

---

## 2026-12-22 13:42 · Chunks 4b + 5b landed on branch `ssp-cli` (gap-close against ref_files/2026-12-17_ssp_cli_plan.md Version 2)
- **what:** (4b) added the six Chunk-4 scaffold files that were missing: `sspx/config.py`, `sspx/paths.py`, `sspx/logging.py`, `sspx/_legacy/__init__.py`, `sspx/_legacy/instance.py`, `sspx/_legacy/frame.py`, `sspx/defaults/config-WIP.toml`. Added three Chunk-4 verb stubs that were missing: `sspx/commands/download.py` (two sub-verbs `hf` and `clarin`, Chunk 6), `sspx/commands/new.py` (deferred scope, likely scaffolder), `sspx/commands/list.py` (wired in 5b). Added script-header metadata to every `sspx/*.py` touched. (5b) wired `sspx/commands/list.py` with three sub-verbs — `targets` (ast-walk the legacy engines, 13 instance + 5 frame extracted without importing torch), `tasklists` (glob for `task_list*.json`, prints row count per file), `runs` (N most-recent run folders by mtime). Wired `sspx/commands/env.py`. Extended `sspx/commands/doctor.py` from 6 checks to 9: added torch build string, GPU count via `nvidia-smi -L` (passes on CPU-only boxes), disk space >= 20 GB per writable dir, broadened env check to accept `ssp` or `ssp-cuda`.
- **where:** `sspx/`, `sspx/commands/`, `sspx/_legacy/`, `sspx/defaults/`, `BLUEPRINT.md`, `COMMANDS.md`, `LOG.md`, `PACK_CONTRIBUTIONS.md`.
- **why:** handoff that kicked off Chunk 5 was based on a thinned-down summary of the real plan (Version 2 in `ref_files/2026-12-17_ssp_cli_plan.md`). When Ivan pasted the full plan, several Chunk-4 and Chunk-5 deliverables were visible as missing. Closed the gaps before starting Chunk 6 so the spec and the code line up.
- **verified:** `sspx --help` now lists 10 verbs (version, doctor, env, infer, new, download, prep, train, run, list). `sspx list targets` extracts 13 instance + 5 frame targets without pulling torch into the sspx process. `sspx list tasklists` lists 13 files. `sspx list runs` lists `runs/test`. `sspx env` prints resolved paths. `sspx doctor` → `9/9 checks passed`, exit 0 on this Lenovo. Fail path still works (`CUDA_VISIBLE_DEVICES=2 sspx doctor` → exit 1 with fix hint).
- **decisions:** (a) Python module scaffolds ship without `-WIP` suffix because Python imports can't carry hyphens — the scaffold signal lives in the module docstring banner instead. Non-Python scaffold `sspx/defaults/config-WIP.toml` keeps the suffix. (b) `sspx new` kept as a stub exiting 2 with "Scope deferred"; BLUEPRINT notes the likely intent is `new tasklist` / `new config` / `new dataset`. (c) `list targets` uses ast walk (collects every `TARGETS[key] = ...` subscript write plus any `TARGETS = {...}` dict literal) rather than importing the legacy engines — preserves the "sspx imports no torch" invariant. (d) Added two entries to `PACK_CONTRIBUTIONS.md` as invariants: chunked plans must be saved to a dated ref file before execution; handoff-prompt claims about chunk scope must be cross-checked against the authoritative plan file.
- **next:** Chunk 6 — `sspx download`. Two sub-verbs (`hf`, `clarin`) dispatching through `sspx/_legacy/download.py` (new) to `1_data_prep/utils_download.py`. Accepts `--dry-run` and `--force`. Writes `download.log` next to the artifact.

---

## 2026-12-22 13:11 · Chunk 5 landed on branch `ssp-cli`
- **what:** moved the `doctor` verb out of `sspx/cli.py` into `sspx/commands/doctor.py` (new `sspx/commands/` package). Six checks, one line per check, pass/fail + one-line fix hint on fail: (a) `ssp` env active, (b) `${PACK_PATH}` / `${ICM_REF}` resolve to real dirs via `.local/paths.md`, (c) `CUDA_VISIBLE_DEVICES` empty or unset, (d) `data/` `runs/` `models/` `stock_models/` exist and writable, (e) `_tools/links.py` passes, (f) `_tools/symlinks.py` reports zero broken. Prints `doctor: N/M checks passed`. Exits 0 all-pass, 1 any-fail.
- **where:** `sspx/commands/__init__.py`, `sspx/commands/doctor.py`, `sspx/cli.py`, `COMMANDS.md`, `LOG.md`.
- **why:** Chunk 5 of the 13-chunk restructure plan. Gives the agent and Ivan a single command that catches the half-dozen env mismatches that silently break later stages (wrong python, missing pointers, GPU grabbed by default, unwritable `runs/`, broken symlink farm).
- **verified:** `sspx doctor` → `6/6 checks passed`, exit 0. `CUDA_VISIBLE_DEVICES=2 sspx doctor` → `5/6`, exit 1, fix hint printed. `sspx --help` still lists six verbs. Engine is wired and proven, so no `-WIP` suffix.
- **next:** Chunk 6 picks up pack-fold-back work. Do not start without Ivan's confirmation.

---

## 2026-12-22 12:45 · Chunk 4 landed on branch `ssp-cli`
- **what:** added `pyproject.toml` (setuptools, `sspx = sspx.cli:app`, `typer>=0.12`), `sspx/__init__.py` (version `0.0.1`), `sspx/cli.py` (typer app, top-level dispatch only). Verbs: `version`, `doctor` (Chunk 5), `prep dataset` (Chunk 7), `train instance|frame` (Chunk 8), `run tasklist` (Chunk 9), `infer` (Chunk 10). Each non-`version` verb prints `sspx <verb>: stub. Lands in Chunk N.` and exits with code 2.
- **where:** repo root (`pyproject.toml`), new `sspx/` package.
- **why:** Chunk 4 of the 13-chunk restructure plan. Gives a cold agent one real `sspx --help` surface so later chunks can swap stub implementations without rewiring the dispatch.
- **verified:** `pip install -e .` in `ssp` env succeeded. `sspx --help` lists six verbs. `sspx version` prints `0.0.1`. `sspx doctor` exits 2 with the stub banner. `python _tools/links.py` reports 99 links OK (up from 95; +4 come from the Chunk 4 files).
- **next:** Chunk 5 — `sspx doctor`. Plan: move the `doctor` verb into `sspx/commands/doctor.py`, check `ssp` env presence, `CUDA_VISIBLE_DEVICES` default, `${PACK_PATH}` / `${ICM_REF}` resolution, writability of `data/`, `runs/`, `models/`, `stock_models/`, and that `_tools/symlinks.py` would succeed. On fail, print a one-line fix per finding.

---

## 2026-12-22 13:15 · Chunk 3 landed on branch `ssp-cli`
- **what:** created `CONTEXT.md` in `0_env_setup/`, `1_data_prep/`, `2_data_analysis/`, `3_annotator/`, `4_instance_models/`, `5_frame_models/`, `6_inference/`. Each follows `_templates/stage-CONTEXT.md`: one-job line, exact backticked inputs (working and reference), process with concrete commands, exact outputs, one concrete check, delegation prompt. Word counts: 230 to 380 per file, all under the 500-token ceiling.
- **where:** each chapter folder at the repo root.
- **why:** ICM compliance. A cold agent can now walk from `AGENTS.md` to any stage contract in at most two reads.
- **next:** also extended `_tools/links.py` to scan `[0-9]_*/CONTEXT.md` and to skip placeholder paths (`<...>`), glob patterns (`*`), `__pycache__`, and gitignored output roots (`../runs/`, `../data/`, `../models/`, `../stock_models/`). `python _tools/links.py` reports 95 links OK.
- **next:** proceed with Chunk 4 after Ivan confirms (`pyproject.toml`, `sspx/` skeleton, typer CLI shell).

---

## 2026-12-22 12:40 · Privacy fix on Chunks 1 and 2 (corrects 2026-12-22 12:00)
- **what:** replaced every hardcoded absolute path to `writing_code_reference_pack` and `icm-architect-main` with `${PACK_PATH}` and `${ICM_REF}` across `AGENTS.md`, `BLUEPRINT.md`, `_shared/{rules,voice,colors}.md`, `COMMANDS.md`. Added `.local/paths.md.example` (committed) and `.local/paths.md` (gitignored). Appended `.local/paths.md` to `.gitignore`.
- **where:** repo root, `_shared/`, `.local/`, `.gitignore`.
- **why:** the 12:00 entry committed private folder paths into a public repo. The pointer convention keeps the shell usable without exposing anyone's layout.
- **next:** proceed with Chunk 3 after Ivan confirms.

---

## 2026-12-22 12:00 · Chunks 1 and 2 landed on branch `ssp-cli`
- **what:** created `AGENTS.md`, root `CONTEXT.md`, `BLUEPRINT.md`, this `LOG.md`, `COMMANDS.md`, `PACK_CONTRIBUTIONS.md`, `_shared/{voice,colors,rules}.md`, `_templates/{stage-CONTEXT.md, script-header.py, tasklist.md stub}`, `_tools/{links.py, index.py, symlinks.py}`, `_meta/schema.md`.
- **where:** repo root, `_shared/`, `_templates/`, `_tools/`, `_meta/`.
- **why:** the 13-chunk restructure plan locked in on 2026-12-22. Chunks 1 and 2 add the ICM shell and the writing-pack files so a cold agent can route. No chapter folders were touched.
- **next:** Ivan reviews. On confirmation, start Chunk 3 (per-chapter `CONTEXT.md` contracts for `0_env_setup` through `6_inference`).
