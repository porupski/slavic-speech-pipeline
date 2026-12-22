# Rules (factory)

Pointer file. The pack holds the full rule text. This file only names what applies here and quotes the project-specific invariants.

## Canonical sources

Pointers resolve against `${PACK_PATH}` and `${ICM_REF}` set in `.local/paths.md` (gitignored). See `.local/paths.md.example`.

- Always-on hard rules: `${PACK_PATH}/WORKFLOW_GUIDELINES.md`.
- Code-family profile: `${PACK_PATH}/profiles/project-code/SKILL.md`.
- ICM invariants: `${ICM_REF}/SKILL.md`.

## Project invariants (override the pack when they conflict)

1. Package name is `sspx`. Console command is `sspx`. Import name is `sspx`.
2. Branch for the CLI restructure is `ssp-cli` off `main`.
3. Config layering, later wins: dataclass default → `shared` → `task_type` → `modes[run_mode]` → tasklist row → CLI flag.
4. Per-mode block carries resource-sensitive knobs (caps, epoch budget, model variant). Shared block carries defaults only.
5. Run folder naming: `{YYYY-MM-DD}_{HHMMSS}_{data}_{task}_{params}`.
6. Scaffold filenames carry a `-WIP` suffix before the extension until the engine is wired.
7. `.py` is the edit target for every jupytext pair. Run `jupytext --sync` after every `.py` edit.
8. Interactive shell uses `mamba activate ssp` or `mamba activate ssp-cuda`. Subprocess calls use `mamba run -n ssp python ...` or the cuda equivalent.
9. CER before WER on Slavic languages. Quote CER in the same sentence as any WER figure.
10. Reserved GPU index is written in the config `shared.reserved_gpu` field. The CLI gates `CUDA_VISIBLE_DEVICES` before any torch import.
11. FP model ranking metric is `f1_nobkg × f1_pos × acc_pos`. `macro_f1` is not a valid ranking signal because the background class inflates it.
12. For jupytext-paired files, never train `fp_phone` on the LDA bootstrap JSONL (the `phone` field is `none` everywhere).

## What belongs in `_shared/`

Factory material that every run reads: voice reference, color palette, naming rules, controlled vocabulary pointers. Nothing per-run. Nothing that drifts between runs.
