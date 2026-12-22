# Tasklist template

Single source of truth for the `task_list.json` format read by `sspx run tasklist`. One task-list is a JSON array of objects (one row per training job). Each row layers on top of the chapter config; the runner enforces a typo guard against the `Config` dataclass.

## One row — JSON schema

Required fields (every row):

| Field       | Type    | Notes |
|---|---|---|
| `label`     | string  | Sub-directory name under `list_root/` and CSV row key. Rules below. |
| `target`    | string  | Dataset preset. Must appear in `utils_instance_train.TARGETS` (chapter 4) or `utils_frame_train.TARGETS` (chapter 5). |
| `task_type` | string  | `classification` or `regression`. Picks the chapter-4 engine (`run_41` vs `run_42`). Chapter-5 engine is classification-only today. |

Optional overrides (any field of the chapter's `Config` dataclass):

| Field | Type | Chapter | Example |
|---|---|---|---|
| `model_name` | string | 4, 5 | `facebook/wav2vec2-base` |
| `learning_rate` | float | 4, 5 | `3e-05` |
| `num_epochs` | int | 4, 5 | `20` |
| `batch_size` | int | 4, 5 | `8` |
| `grad_accum` | int | 4, 5 | `4` |
| `class_weighting` | string | 4, 5 | `sqrt_inverse` |
| `label_key` | string | 4 | `speaker_gender` |
| `langs` | list[str] | 5 | `["hr", "rs"]` |
| `require_positive` | bool | 5 | `false` |
| `best_metric_classification` | string | 5 | `frame_f1_positive` |

Any other `Config` field is also accepted. The authoritative field list lives in `utils_instance_train.py::Config` and `utils_frame_train.py::Config`; run `sspx list targets` to see valid `target` values.

**Unknown fields are a hard error.** If you write `lr` instead of `learning_rate`, or `epochs` instead of `num_epochs`, the runner stops with `SSPX_TASK_JSON: unknown Config fields [...]`.

## Precedence ladder (later wins)

```
dataclass default
  -> shared block in 4_config.json / 5_config.json
    -> task_type block (classification | regression)
      -> modes[run_mode] block (test | demo | full)
        -> tasklist row (this file)
          -> sspx CLI flag (--mode, --gpu, --model-name)
```

Example. A row sets `learning_rate: 3e-05`; `shared.learning_rate` is `1e-05`; `modes.test.learning_rate` is `5e-06`. With `--mode test`, the effective `learning_rate` is `3e-05` (row > mode > shared).

## Label field rules

- `snake_case` or `kebab-case` — no spaces, no uppercase.
- Under 60 characters.
- Unique within the tasklist (becomes a directory name).
- Convention: encode what varies between rows (e.g. `sqrt_w2v2-base_rog_dia_full_asr`, `hr_fp_type_classla-fp_lr1e5_e20`).

## Worked examples

### 1. Short classification sweep (chapter 4, two rows)

```json
[
  {
    "label":         "w2v2-base_rog_dia_sentiment",
    "target":        "rog_dia_sentiment_3_asr",
    "task_type":     "classification",
    "model_name":    "facebook/wav2vec2-base",
    "learning_rate": 1e-05,
    "num_epochs":    10
  },
  {
    "label":         "w2v2-base_rog_dia_sentiment_sqrt",
    "target":        "rog_dia_sentiment_3_asr",
    "task_type":     "classification",
    "model_name":    "facebook/wav2vec2-base",
    "learning_rate": 1e-05,
    "num_epochs":    10,
    "class_weighting": "sqrt_inverse"
  }
]
```

Run from the chapter folder:

```bash
cd 4_instance_models
sspx run tasklist --mode demo --gpu 2
```

### 2. Long regression run (chapter 4, one row)

```json
[
  {
    "label":         "xlsr_rs_affect_regression_e40",
    "target":        "rog_art_affect_regression",
    "task_type":     "regression",
    "model_name":    "facebook/wav2vec2-xls-r-300m",
    "learning_rate": 3e-05,
    "num_epochs":    40,
    "batch_size":    8,
    "grad_accum":    4
  }
]
```

### 3. Frame bootstrap batch (chapter 5, three rows)

```json
[
  {
    "label":         "hr_fp_type_w2v2-base_lr3e5_e20",
    "target":        "parlaspeech_hr_fp_type_frames",
    "model_name":    "facebook/wav2vec2-base",
    "learning_rate": 3e-05,
    "num_epochs":    20,
    "batch_size":    16,
    "grad_accum":    2,
    "require_positive": false,
    "best_metric_classification": "frame_f1_positive"
  },
  {
    "label":         "hr_fp_type_xlsr_lr3e5_e20",
    "target":        "parlaspeech_hr_fp_type_frames",
    "model_name":    "facebook/wav2vec2-xls-r-300m",
    "learning_rate": 3e-05,
    "num_epochs":    20,
    "batch_size":    8,
    "grad_accum":    4,
    "require_positive": false,
    "best_metric_classification": "frame_f1_positive"
  },
  {
    "label":         "hr_fp_type_classla-fp_lr1e5_e40",
    "target":        "parlaspeech_hr_fp_type_frames",
    "model_name":    "classla/wav2vecbert2-filledPause",
    "learning_rate": 1e-05,
    "num_epochs":    40,
    "batch_size":    8,
    "grad_accum":    2,
    "require_positive": false,
    "best_metric_classification": "frame_f1_positive"
  }
]
```

Run from the chapter folder:

```bash
cd 5_frame_models
sspx run tasklist --mode full --gpu 3
```

## Snapshotting live sweeps

Before a live sweep lands in a report, snapshot the queue for reproducibility:

```bash
cp task_list.json task_list_REF-2026-12-22_hr-fp-type-bootstrap.json
```

Convention: `task_list_REF-{YYYY-MM-DD}_{slug}.json`. Snapshot files are read-only history; re-running one is `sspx run tasklist task_list_REF-2026-12-22_hr-fp-type-bootstrap.json`.

## Output

Each sweep lands under `runs/{mode|demo}/{YYYY-MM-DD}_{HHMMSS}_task_list/`:

- `task_list_summary.csv` — one row per task. Chapter 4 schema and chapter 5 schema differ (chapter 5 carries binary F1-positive and F1-macro-no-background columns).
- `task_list_summary.png` — horizontal-bar comparison of phase-2 metrics across tasks.
- `tasks.json` + `args.json` — provenance (the exact row list and CLI flags).
- `<label>/` — one directory per row with per-epoch logs, config snapshot, best-model weights, and `_sspx_task_result.json` (phase1_best + phase2_best).

Reuse the same list-root with `--list-dir <name>`. Any row whose `<label>/` folder already exists (non-empty) is printed `SKIPPED` and the next row runs.
