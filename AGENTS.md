# slavic-speech-pipeline · AGENTS.md

seeded-from: writing_code_reference_pack@pre-v1
family: project-code
pack-path: ${PACK_PATH}
icm-ref: ${ICM_REF}

Set the per-machine values of `${PACK_PATH}` and `${ICM_REF}` in `.local/paths.md` (gitignored). See `.local/paths.md.example` for the format. If the pointers are not set, the agent asks the user for the paths.

## Identity

You are a Claude agent in slavic-speech-pipeline. Before any action, read these three files in order:

1. `${PACK_PATH}/WORKFLOW_GUIDELINES.md` — always-on hard rules
2. `${PACK_PATH}/profiles/project-code/SKILL.md` — code-family conventions
3. This project's `BLUEPRINT.md` and the top 20 lines of `LOG.md`

Then open any working-folder `CONTEXT.md` your task touches.

## This project's local docs

| File | Purpose |
|---|---|
| `CONTEXT.md` | Root pipeline overview, factory/product split. |
| `BLUEPRINT.md` | Stable architecture, schema, hard rules. Edit only when the architecture changes. |
| `COMMANDS.md` | Mutable runbook. Status markers: `TODO` / `RUNNING` / `DONE` / `FAILED` / `SKIPPED`. |
| `LOG.md` | Append-only journal. Newest entry on top. Every entry datetime-stamped. |
| `PACK_CONTRIBUTIONS.md` | Fold-back artifact. Append in real time when a correction, decision, or friction pattern lands. |
| `_shared/` | Factory: stable rules, voice, color palette (every run reads these). |
| `_templates/` | Blank starters. New work is a copy, not a blank page. |
| `_tools/` | Standalone scripts: `links.py`, `index.py`, `symlinks.py`. |
| `_meta/schema.md` | Controlled vocabulary, slug case, tasklist row schema. |
| `sspx/engines/<stage>/` | Runtime engine per pipeline stage. The chapter CONTEXT.md files lived here before Chunk 14.6; the legacy chapter tree stays on branch `main`. |

## Route by task

| If the task is | Open first | Then |
|---|---|---|
| Download a corpus or a model | `sspx/engines/data_prep/dataset_registry.json` | Run `sspx download clarin <key>` or `sspx download hf <id>`. |
| Prep a dataset | `sspx/engines/data_prep/prep_*.py` | Run `sspx prep dataset <key>`. |
| Train an instance model | `sspx/engines/instance_models/config.json` + `utils_instance_train.TARGETS` | Run `sspx train instance …`. |
| Train a frame model | `sspx/engines/frame_models/config.json` + `utils_frame_train.TARGETS` | Run `sspx train frame …`. |
| Run a tasklist sweep | `sspx/engines/<instance_or_frame>_models/task_list.json` | Run `sspx run tasklist`. |
| Run inference | `sspx/engines/inference/tasks.json` + `config.json` | Run `sspx infer …`. |
| Health check the env | `_tools/symlinks.py` + `sspx doctor` | Fix findings. |

## Hard rules (summary)

1. Ivan commits and pushes. Prepare diffs; stop.
2. Never read `misc/key.txt`, `secret/`, `.env`, `credentials.*`.
3. `CUDA_VISIBLE_DEVICES=""` before `import torch`. Opt in through `--gpu N`.
4. `.py`-first for jupytext pairs. Never edit `.ipynb` directly. Run `jupytext --sync` after every `.py` edit.
5. Run folder naming: `{YYYY-MM-DD}_{HHMMSS}_{data}_{task}_{params}`.
6. CER before WER on Slavic languages. Quote CER in the same sentence as any WER figure.
7. Config layering, later wins: default → `shared` → `task_type` → `modes[run_mode]`. Per-mode block carries resource-sensitive knobs.
8. Scaffold files carry a `-WIP` suffix until the engine is wired and the code is proven.
9. Propose, then execute. Interrupts are intentional. Do not resume a rejected plan.
10. No end-of-turn recaps.

## Walk test

A cold agent lands here, reads the three files in Identity, and knows where to open next without any other search. If that fails, fix this file.

## Fold-back

When a decision, correction, or friction pattern would strengthen `writing_code_reference_pack`, append to `PACK_CONTRIBUTIONS.md`. Do not edit the pack directly from here.
