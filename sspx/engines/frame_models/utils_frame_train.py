"""utils_frame_train — the chapter-5 frame-training engine.

Shared by:
  * 51_train_frame_classification.ipynb / run_51_classification.py
  * 52_train_frame_regression.ipynb (SCAFFOLD, 2026-11-02; engine wiring
    for regression is not yet implemented — see the port plan at the
    bottom of 52_train_frame_regression.py)

Mirrors chapter 4's `utils_instance_train.py` shape as closely as possible.
The differences from chapter 4 are frame-level, not instance-level:
  * per-frame classifier head with IGNORE_INDEX-aware cross-entropy
  * per-record label alignment to the model's actual output frame count
  * two model families supported at once — Wav2Vec2 (raw waveform, CNN
    front-end) and Wav2Vec2Bert (log-mel filterbanks, adapter downsampling)
  * word_frame records slice a sub-clip from the utterance WAV via
    start_t/end_t during preprocess (no per-word WAVs on disk)
  * an `exclude_multistress` filter that drops rows tagged
    metadata.multistress=True (SI primary-stress target's north star is
    one stressed syllable per word)

IMPORT-ORDER CONTRACT (read this before importing):
  1. GPU guard must run BEFORE this module is imported (this module imports
     torch at the top; CUDA_VISIBLE_DEVICES only takes effect if set before
     torch's first CUDA touch).
  2. HF_HOME is handled HERE (project-local ``stock_models/``), before the
     transformers import below.
  3. Headless runners should set MPLBACKEND=Agg before importing.

Config flow: ``load_config(path, task_type, run_mode=...)`` reads
`5_config.json` (shared block + task block + mode overrides), resolves the
TARGETS preset, and returns a validated Config. Consumers never define
hyperparameters in code.
"""

from __future__ import annotations

import gc
import json
import os
import random
import shutil
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, asdict, field, fields
from datetime import datetime
from pathlib import Path

# ── PROJECT_ROOT + HF_HOME (must precede the transformers import) ─────────────
from sspx.engines.data_prep import utils_dataprep as udp

PROJECT_ROOT = udp.PROJECT_ROOT
os.environ.setdefault("HF_HOME", str(PROJECT_ROOT / "stock_models"))

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patheffects as mpe
import seaborn as sns
import soundfile as sf
import torch
import torch.nn as nn
from datasets import Dataset
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from transformers import (
    AutoConfig, AutoFeatureExtractor,
    Trainer, TrainerCallback, TrainingArguments,
    Wav2Vec2Model, Wav2Vec2PreTrainedModel,
)

# Wav2Vec2Bert may not exist in older transformers versions — guard the import
# so the file still loads for wav2vec2-only environments. build_model raises a
# clear error if someone picks a w2v-bert model without the classes available.
try:
    from transformers import Wav2Vec2BertModel, Wav2Vec2BertPreTrainedModel  # type: ignore
    _HAS_W2V_BERT = True
except ImportError:
    Wav2Vec2BertModel = None            # type: ignore
    Wav2Vec2BertPreTrainedModel = None  # type: ignore
    _HAS_W2V_BERT = False


# Token-CE pad sentinel. Labels at this value are ignored by loss and masked
# out of every metric.
IGNORE_INDEX = -100


# ═══════════════════════════════════════════════════════════════════════════════
# Stage timing
# ═══════════════════════════════════════════════════════════════════════════════

STAGE_TIMES: dict[str, float] = {}


def mark(stage: str) -> None:
    STAGE_TIMES[stage] = time.time()


def fmt_mmss(seconds: float) -> str:
    s = int(round(max(0.0, seconds)))
    return f"{s // 60:02d}:{s % 60:02d}"


def print_stage_breakdown(times: dict[str, float] | None = None) -> None:
    items = list((STAGE_TIMES if times is None else times).items())
    if not items:
        print("no timing recorded"); return
    width = max(len(k) for k, _ in items)
    print("stage timing (delta from previous mark)")
    print("-" * (width + 11))
    prev = items[0][1]
    for name, t in items:
        print(f"  {name:<{width}}  {fmt_mmss(t - prev)}")
        prev = t
    print("-" * (width + 11))
    print(f"  {'TOTAL':<{width}}  {fmt_mmss(items[-1][1] - items[0][1])}")


# ═══════════════════════════════════════════════════════════════════════════════
# TARGETS registry — frame-level presets
# ═══════════════════════════════════════════════════════════════════════════════
# Two preset shapes:
#   * single-file target : preset carries ``jsonl_path``
#   * multi-lang target  : preset carries ``jsonl_template`` + ``langs``
# resolve_target() branches on which field is present.

TARGETS: dict = {}


def _add_parlaspeech_frame_targets(targets: dict) -> None:
    """Chapter-5 north-star targets from ParlaSpeech (built by 11c).
    - fp_frames: binary filled_pause over the utterance (HR/RS/PL/CZ/SI on v4).
    - primary_stress_frames: word-level (HR/RS only).
    `{version}` expands to v3 or v4; 11c writes `parlaspeech_v4_<lang>_*.jsonl`
    so v3 and v4 preps do not clobber each other."""
    targets["parlaspeech_fp_frames"] = {
        "jsonl_template": "data/processed_jsonl/parlaspeech_{version}_{lang}_utterance_frame.jsonl",
        "langs":       ("hr", "rs", "pl", "cz", "si"),
        "default_version": "v4",
        "label_key":   "filled_pause",
        "task_type":   "classification",
        "level":       "frame",
        "label_order": [0, 1],
    }
    targets["parlaspeech_primary_stress_frames"] = {
        "jsonl_template": "data/processed_jsonl/parlaspeech_{version}_{lang}_word_frame.jsonl",
        "langs":       ("hr", "rs"),
        "default_version": "v4",
        "label_key":   "primary_stress",
        "task_type":   "classification",
        "level":       "frame",
        "label_order": [0, 1],
    }


def _add_nejc_slo_stress_targets(targets: dict) -> None:
    """Slovenian primary-stress `word_frame` from Nejc's annotated TGs (built
    by `3_annotator/34_stress_tg_to_jsonl.py`). Independent of the HR/RS
    pool — Slovenian stress is a different phenomenon."""
    targets["si_primary_stress_frames"] = {
        "jsonl_path":  "data/processed_jsonl/si_primary_stress_word_frame.jsonl",
        "label_key":   "primary_stress",
        "task_type":   "classification",
        "level":       "frame",
        "label_order": [0, 1],
    }


def _add_parlaspeech_hr_fp_multiclass_targets(targets: dict) -> None:
    """HR filled-pause multi-class frame targets from Mirna's annotated TGs
    (built by `3_annotator/35_fp_events_to_frames.py`). Both heads share the
    same JSONL; the preset selects which label sequence the trainer consumes.

    `fp_type` is 6-cls (background `"none"` + V/N/VN/O/F — Mirna's coarse
    codes with all mixed combos NV/VNV/NVN merged into VN). `fp_phone` is
    12-cls (background + single-vowel a/e/i/o/u/@ + single-nasal n/m + VN for
    pure V+N+ patterns + O for everything messy + F)."""
    hr_path = "data/processed_jsonl/parlaspeech_hr_fp_frames.jsonl"
    targets["parlaspeech_hr_fp_type_frames"] = {
        "jsonl_path":  hr_path,
        "label_key":   "fp_type",
        "task_type":   "classification",
        "level":       "frame",
        "label_order": ["none", "V", "N", "VN", "O", "F"],
    }
    targets["parlaspeech_hr_fp_phone_frames"] = {
        "jsonl_path":  hr_path,
        "label_key":   "fp_phone",
        "task_type":   "classification",
        "level":       "frame",
        "label_order": ["none", "a", "e", "i", "o", "u", "@",
                        "n", "m", "VN", "O", "F"],
    }


_add_parlaspeech_frame_targets(TARGETS)
_add_nejc_slo_stress_targets(TARGETS)
_add_parlaspeech_hr_fp_multiclass_targets(TARGETS)


def available_targets(task_type: str | None = None) -> list[str]:
    if task_type is None:
        return sorted(TARGETS)
    return sorted(k for k, v in TARGETS.items() if v["task_type"] == task_type)


def print_target_menu(task_type: str | None = None) -> None:
    for name in available_targets(task_type):
        t = TARGETS[name]
        loc = t.get("jsonl_path") or f"{t.get('jsonl_template')}  (langs={list(t.get('langs', ()))})"
        print(f"  {name:<40} → {loc}")


def resolve_target(cfg, targets: dict = TARGETS) -> None:
    """Overwrite label_key / task_type / label_order and populate
    ``cfg.jsonl_paths`` (a list, always) from the picked preset.

    Two shapes:
    - Single-file: preset carries ``jsonl_path``. ``cfg.langs`` is ignored.
    - Multi-lang:  preset carries ``jsonl_template`` + ``langs``. ``cfg.langs=()``
      → every supported lang that has a JSONL on disk (missing ones skipped);
      ``cfg.langs=("hr",)`` → exactly those (must exist)."""
    if cfg.target not in targets:
        raise ValueError(
            f"Config.target={cfg.target!r} not in TARGETS. Known: {sorted(targets)}"
        )
    t = targets[cfg.target]
    cfg.label_key   = t["label_key"]
    cfg.task_type   = t["task_type"]
    cfg.label_order = t["label_order"]

    if "jsonl_path" in t:
        if cfg.langs:
            print(f"  ⚠️  cfg.langs={cfg.langs} ignored for single-file target {cfg.target!r}")
        p = t["jsonl_path"]
        if not udp.from_project_relative(p).exists():
            raise FileNotFoundError(
                f"target {cfg.target!r} expects {p} on disk — build it first"
            )
        cfg.jsonl_paths = [p]
        return

    supported = t["langs"]
    chosen = tuple(l.lower() for l in cfg.langs) if cfg.langs else supported
    unknown = [l for l in chosen if l not in supported]
    if unknown:
        raise ValueError(
            f"cfg.langs {unknown} not supported by {cfg.target!r} (supports {list(supported)})"
        )
    # Version — cfg.parlaspeech_version overrides the target's default. v4 by default.
    tmpl = t["jsonl_template"]
    version = (getattr(cfg, "parlaspeech_version", None)
               or t.get("default_version") or "v4")
    paths = []
    for l in chosen:
        p = tmpl.format(lang=l, version=version)
        if udp.from_project_relative(p).exists():
            paths.append(p)
        elif cfg.langs:
            raise FileNotFoundError(f"requested lang {l!r} but {p} is missing — run 11c (version={version})")
        else:
            print(f"  ⏭  {l}: {p} not found — skipping")
    if not paths:
        raise FileNotFoundError(
            f"no JSONL on disk for {cfg.target!r} (langs={list(chosen)}, version={version}). "
            f"Run 11c first."
        )
    cfg.jsonl_paths = paths


# ═══════════════════════════════════════════════════════════════════════════════
# Config — one dataclass, 5_config.json fills it
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class Config:
    # -- Target preset (resolve_target overwrites the data fields below) -----
    target: str = ""
    langs:  tuple = ()
    # ParlaSpeech corpus version for multi-lang targets. Resolves the {version}
    # placeholder in the target's jsonl_template. None → use target's default (v4).
    parlaspeech_version: str = ""

    # -- Data (overwritten by resolve_target) --------------------------------
    jsonl_paths: list = field(default_factory=list)
    label_key:   str = ""
    task_type:   str = "classification"
    label_order: list = field(default_factory=lambda: [0, 1])

    # -- Frame filters -------------------------------------------------------
    # Skip rows tagged metadata.multistress=True (SI primary-stress).
    # Harmless on targets that don't carry the flag.
    exclude_multistress: bool = True

    # -- Run mode ------------------------------------------------------------
    run_mode: str = "full"
    demo_sampling: str = "proportional"
    cap_seed: int = 1234

    cap_train: int | None = None
    cap_dev:   int | None = None
    cap_test:  int | None = None

    # -- Frame rate ----------------------------------------------------------
    # v1 hard-lock: label sequences must be 50 Hz. Model-frame alignment
    # (~50 Hz for wav2vec2, ~25 Hz for wav2vec-BERT with adapter) is per-record
    # in preprocess.
    required_frame_rate_hz: int = 50

    # -- Model ---------------------------------------------------------------
    model_name: str              = "facebook/wav2vec2-base"
    freeze_feature_encoder: bool = True
    head_dropout: float          = 0.1

    # -- Training ------------------------------------------------------------
    batch_size: int      = 16
    grad_accum: int      = 1
    learning_rate: float = 1e-5
    num_epochs: int      = 3
    max_grad_norm: float = 1.0
    warmup_ratio: float  = 0.10
    logging_steps: int | str = "auto"

    eta_rec_per_s_guess: float = 25.0

    # -- Output --------------------------------------------------------------
    runs_dir: str   = "runs"
    models_dir: str = "models"
    # Session is the grouping of related runs that converge on ONE model.
    # None → auto from train_records[0]["dataset"]. Overridden by --session
    # or SSPX_SESSION env var. Final run path:
    #   runs/train_frame/<session>/{ts}_{data}_{model}_{target}/
    # See `project-sessions-publish-workflow` memory + ref_files/2026-12-22_session_publish_workflow.md.
    session: str | None = None

    # -- Best-epoch selection ------------------------------------------------
    # One of: "frame_f1_positive" | "frame_macro_f1_nobkg" | "frame_acc_pos" |
    # "frame_macro_f1" | "frame_accuracy". The first is binary (zero vs any
    # non-background) — the honest "does the model detect FPs at all" number
    # and the default for imbalanced FP detection. The _nobkg variant is the
    # conditional-shape metric (given a positive, name the right sub-class).
    best_metric_classification: str = "frame_f1_positive"

    # -- Regression knobs (SCAFFOLD, 2026-11-02) -----------------------------
    # Inert placeholders mirroring chapter 4 (utils_instance_train.py). The
    # fields are present so the regression block in 5_config.json loads
    # cleanly, but no regression code path consumes them yet. See the port
    # plan in 52_train_frame_regression.py for the wiring list.
    best_metric_regression: str = "spearman"   # "mse" | "mae" | "spearman"
    normalize:              str = "zscore"     # "zscore" | "none"
    loss_function:          str = "mse"        # "mse" | "l1"
    label_scale:    float | None = None        # optional scalar for integer-coded regression targets

    # -- Preprocessing -------------------------------------------------------
    preprocess_batch_size: int  = 32
    dataloader_num_workers: int = 8
    map_num_proc: int = 8

    # Optional length cap. By default DROPS records longer than max_audio_seconds
    # (never truncates — truncation would desync the frame labels).
    enable_max_audio_seconds: bool = False
    max_audio_seconds: float       = 15.0

    # When the length cap is on, split long records on silent (background)
    # frames instead of dropping them. A valid split point has at least
    # split_min_gap_s of zero-labeled frames on both sides, so we never cut
    # across a positive region. A record with no valid cut is still dropped
    # and counted under `unsplittable`. Off by default so existing runs stay
    # bit-identical.
    split_long_instead_of_drop: bool = False
    split_min_gap_s: float            = 0.3

    # Drop records whose label_key sequence has no positive frame (no FP /
    # no stressed frame in the instance). Applied to train/dev/test before the cap.
    require_positive: bool = True
    
    # -- Visualization -------------------------------------------------------
    n_examples_to_plot: int = 6

    # -- Hardware ------------------------------------------------------------
    reserved_gpu: str = "2"
    use_cuda: bool   = True


def apply_mode(cfg: Config, overrides: dict) -> None:
    """Layer overrides onto Config. Every key must name a real field — a typo
    is a hard error, not a silent no-op. `langs` is coerced tuple(list)."""
    valid = {f.name for f in fields(cfg)}
    unknown = set(overrides) - valid
    if unknown:
        raise ValueError(f"overrides name unknown Config fields: {sorted(unknown)}")
    for k, v in overrides.items():
        if k == "langs" and isinstance(v, list):
            v = tuple(v)
        setattr(cfg, k, v)


def load_config(path: str | Path, task_type: str,
                run_mode: str | None = None) -> tuple[Config, dict]:
    """Layered loader (later wins): Config defaults → ``shared`` → task block
    (``classification``) → ``modes[run_mode]``. Returns (cfg, raw)."""
    raw = json.loads(Path(path).read_text())
    if task_type != "classification":
        # SCAFFOLD guard, 2026-11-02. 52_train_frame_regression ships as a
        # structural scaffold; the engine (this file) is still classification-
        # only. To wire regression end to end, port from utils_instance_train
        # (chapter 4) per the plan at the bottom of
        # 52_train_frame_regression.py and remove this guard + the twin in
        # validate_config().
        raise NotImplementedError(
            f"utils_frame_train supports only task_type='classification', got {task_type!r}. "
            "52_train_frame_regression is a scaffold — see its 'What to wire in the engine' "
            "section (dated 2026-11-02) for the port plan from utils_instance_train.py."
        )
    cfg = Config(task_type=task_type)
    apply_mode(cfg, raw.get("shared", {}))
    apply_mode(cfg, raw.get(task_type, {}))
    cfg.run_mode = run_mode if run_mode is not None else raw.get("run_mode", cfg.run_mode)
    modes = raw.get("modes", {})
    if cfg.run_mode not in modes:
        raise ValueError(f"run_mode={cfg.run_mode!r} not in modes: {sorted(modes)}")

    resolve_target(cfg, TARGETS)
    if cfg.task_type != task_type:
        raise ValueError(
            f"target {cfg.target!r} is {cfg.task_type}, but this pipeline is {task_type}"
        )
    apply_mode(cfg, modes[cfg.run_mode])
    return cfg, raw


def validate_config(cfg: Config) -> None:
    if cfg.run_mode not in ("test", "demo", "full"):
        raise ValueError(f"run_mode invalid: {cfg.run_mode!r}")
    if cfg.demo_sampling not in ("proportional", "balanced"):
        raise ValueError(f"demo_sampling invalid: {cfg.demo_sampling!r}")
    if cfg.task_type != "classification":
        # SCAFFOLD guard, 2026-11-02. Twin of the load_config guard above.
        raise NotImplementedError(
            f"validate_config supports task_type='classification' only, got {cfg.task_type!r}. "
            "See 52_train_frame_regression.py :: 'What to wire in the engine' for the port plan."
        )
    if not cfg.label_order or len(cfg.label_order) < 2:
        raise ValueError("label_order must have ≥2 entries. Binary = [0, 1].")
    if len(set(cfg.label_order)) != len(cfg.label_order):
        raise ValueError(f"label_order has duplicates: {cfg.label_order}")
    if cfg.required_frame_rate_hz != 50:
        raise ValueError(
            f"required_frame_rate_hz must be 50 in v1, got {cfg.required_frame_rate_hz}"
        )
    if cfg.best_metric_classification not in (
        "frame_f1_positive", "frame_macro_f1_nobkg", "frame_acc_pos",
        "frame_macro_f1", "frame_accuracy",
    ):
        raise ValueError(f"best_metric_classification invalid: {cfg.best_metric_classification!r}")


def resolve_device(cfg: Config, use_cuda: bool) -> str:
    cfg.use_cuda = use_cuda
    if cfg.use_cuda and torch.cuda.is_available():
        return "cuda"
    if cfg.use_cuda and not torch.cuda.is_available():
        print("⚠️  GPU selected but torch.cuda.is_available()==False; falling back to CPU")
    return "cpu"


def print_project_info(verbose: bool = False) -> None:
    if verbose:
        print(f"PROJECT_ROOT = {PROJECT_ROOT}")
        print(f"HF_HOME      = {os.environ['HF_HOME']}")
    else:
        print(f"repo         = {PROJECT_ROOT.name}/")
        print(f"HF cache     = <repo>/stock_models/  (via HF_HOME, project-local)")


def print_config_summary(cfg: Config, device: str) -> None:
    print(f"target      = {cfg.target}")
    print(f"run_mode    = {cfg.run_mode}  "
          f"(caps train/dev/test = {cfg.cap_train}/{cfg.cap_dev}/{cfg.cap_test}, "
          f"sampling={cfg.demo_sampling})")
    print(f"langs       = {cfg.langs or '(target default)'} → {len(cfg.jsonl_paths)} JSONL(s)")
    for p in cfg.jsonl_paths:
        print(f"   • {p}")
    print(f"label_key   = {cfg.label_key}")
    print(f"label_order = {cfg.label_order}")
    print(f"model       = {cfg.model_name}")
    print(f"epochs      = {cfg.num_epochs}  batch_size={cfg.batch_size}  lr={cfg.learning_rate}")
    print(f"exclude_multistress = {cfg.exclude_multistress}")
    print(f"device      = {device}")
    if device == "cuda":
        print(f"✓ visible devices : {torch.cuda.device_count()}  "
              f"(CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')})")
        print(f"✓ device name     : {torch.cuda.get_device_name(0)}")


# ═══════════════════════════════════════════════════════════════════════════════
# Data — load splits, cap
# ═══════════════════════════════════════════════════════════════════════════════

def instance_duration_s(r: dict, label_key: str) -> float | None:
    """The instance's OWN duration, never the source file's.
    end_t - start_t if both exist → metadata.audio_length → len(labels)/hz.
    None if none of them is available."""
    st, et = r.get("start_t"), r.get("end_t")
    if st is not None and et is not None:
        return float(et) - float(st)
    al = (r.get("metadata") or {}).get("audio_length")
    if al is not None:
        return float(al)
    seq = (r.get("labels") or {}).get(label_key)
    hz = r.get("frame_rate_hz")
    if isinstance(seq, list) and hz:
        return len(seq) / float(hz)
    return None

def split_long_record(r: dict, max_s: float, label_key: str,
                      min_gap_s: float) -> list[dict]:
    """Chop a too-long record into chunks that each fit `max_s`, cutting only
    through zero-label frames with at least `min_gap_s` of silence on both
    sides so a positive region is never split.

    Returns a list of sub-records (empty list → unsplittable). Each sub-record
    is a shallow copy of `r` with:
      * `instance_id`: `f"{r['instance_id']}#c{k}"` (k = chunk index, stable).
      * `start_t` / `end_t`: absolute offsets into the source WAV.
      * Every frame-aligned list under `labels` sliced to the chunk range
        (anything whose length matches the active label sequence is treated
        as frame-aligned; other `labels` entries are carried over untouched).

    The downstream preprocess_function slices audio by start_t/end_t, so the
    sub-records drop straight through the rest of the pipeline."""
    labels = list(r["labels"][label_key])
    hz = r.get("frame_rate_hz") or 50
    n = len(labels)
    max_frames = int(round(max_s * hz))
    min_gap    = max(1, int(round(min_gap_s * hz)))

    if n <= max_frames:
        return [r]

    cut_points = [0]
    cur = 0
    while n - cur > max_frames:
        lo = cur + min_gap
        hi = min(cur + max_frames, n - min_gap)
        chosen = None
        # Prefer the rightmost valid cut — longer chunks, fewer total parts.
        for p in range(hi, lo - 1, -1):
            if not any(labels[p - min_gap : p + min_gap]):
                chosen = p
                break
        if chosen is None:
            return []   # unsplittable — dense positives with no silent gap
        cut_points.append(chosen)
        cur = chosen
    cut_points.append(n)

    base_st = float(r.get("start_t") or 0.0)
    out: list[dict] = []
    for i in range(len(cut_points) - 1):
        a, b = cut_points[i], cut_points[i + 1]
        sub = dict(r)
        sub_labels = {}
        for k, v in r["labels"].items():
            if isinstance(v, list) and len(v) == n:
                sub_labels[k] = v[a:b]
            else:
                sub_labels[k] = v
        sub["labels"]      = sub_labels
        sub["start_t"]     = base_st + a / hz
        sub["end_t"]       = base_st + b / hz
        sub["instance_id"] = f"{r['instance_id']}#c{i}"
        out.append(sub)
    return out


def load_split(jsonl_paths: list, split: str, label_key: str, *,
               exclude_multistress: bool,
               max_s: float | None = None,
               require_positive: bool = False,
               split_long: bool = False,
               split_min_gap_s: float = 0.3) -> tuple[list[dict], dict]:
    """Stream every pooled JSONL once for `split`. Per record, in order:
      1. label_key present + non-empty list  (else skipped, not counted)
      2. multistress exclusion
      3. length filter on the instance's own duration (if max_s). When
         `split_long` is on, a too-long record is passed to
         `split_long_record` instead of being dropped; the resulting chunks
         then run through the positive-only filter individually.
      4. positive-only filter (if require_positive)
    Returns (records, stats). stats:
      loaded / multistress / long / split / split_parts / unsplittable /
      unknown_len / no_pos.
    Rejected records are never kept in RAM; the result equals load → filter."""
    out: list[dict] = []
    st = dict(loaded=0, multistress=0, long=0,
              split=0, split_parts=0, unsplittable=0,
              unknown_len=0, no_pos=0)
    for jp in jsonl_paths:
        for r in udp.iter_jsonl(jp):
            if r["split"] != split:
                continue
            v = (r.get("labels") or {}).get(label_key)
            if v is None or not isinstance(v, list) or len(v) == 0:
                continue
            if exclude_multistress and (r.get("metadata") or {}).get("multistress"):
                st["multistress"] += 1
                continue
            st["loaded"] += 1
            sub_records: list[dict] = [r]
            if max_s is not None:
                d = instance_duration_s(r, label_key)
                if d is None:
                    st["unknown_len"] += 1          # kept, but counted
                elif d > max_s:
                    if split_long:
                        parts = split_long_record(r, max_s, label_key, split_min_gap_s)
                        if parts:
                            st["split"]       += 1
                            st["split_parts"] += len(parts)
                            sub_records = parts
                        else:
                            st["unsplittable"] += 1
                            continue
                    else:
                        st["long"] += 1
                        continue
            for sub in sub_records:
                sv = sub["labels"][label_key]
                if require_positive and not any(sv):
                    st["no_pos"] += 1
                    continue
                out.append(sub)
    return out, st

def cap_split(records: list[dict], n, seed: int, sampling: str = "proportional") -> list[dict]:
    if n is None or len(records) <= n:
        return records
    rng = random.Random(seed)
    if sampling == "proportional":
        out = records[:]
        rng.shuffle(out)
        return out[:n]
    if sampling == "balanced":
        by_lang: dict = defaultdict(list)
        for r in records:
            by_lang[r["dataset"]].append(r)
        for recs in by_lang.values():
            rng.shuffle(recs)
        langs = sorted(by_lang)
        out: list = []
        idx = {l: 0 for l in langs}
        while len(out) < n:
            progressed = False
            for l in langs:
                if idx[l] < len(by_lang[l]):
                    out.append(by_lang[l][idx[l]]); idx[l] += 1; progressed = True
                    if len(out) >= n: break
            if not progressed:
                break
        return out
    raise ValueError(f"demo_sampling must be proportional|balanced, got {sampling!r}")


def load_and_cap_splits(cfg: Config) -> tuple[list[dict], list[dict], list[dict]]:
    """Per split: load → length filter → positive-only filter → cap.
    Empty-split check runs last, after every filter, and names the stage."""
    max_s = cfg.max_audio_seconds if cfg.enable_max_audio_seconds else None
    caps = {"train": cfg.cap_train, "dev": cfg.cap_dev, "test": cfg.cap_test}

    pools, stats, capped = {}, {}, {}
    for s in ("train", "dev", "test"):
        pools[s], stats[s] = load_split(
            cfg.jsonl_paths, s, cfg.label_key,
            exclude_multistress=cfg.exclude_multistress,
            max_s=max_s, require_positive=cfg.require_positive,
            split_long=cfg.split_long_instead_of_drop,
            split_min_gap_s=cfg.split_min_gap_s)
        capped[s] = cap_split(pools[s], caps[s], cfg.cap_seed, cfg.demo_sampling)

    print(f"run_mode={cfg.run_mode}  sampling={cfg.demo_sampling}  "
          f"max_s={max_s}  require_positive={cfg.require_positive}  "
          f"split_long={cfg.split_long_instead_of_drop}"
          + (f"  min_gap_s={cfg.split_min_gap_s}" if cfg.split_long_instead_of_drop else ""))
    empty = []
    for s in ("train", "dev", "test"):
        st = stats[s]
        # When splitting is on, long records fold into `split` (counted once
        # per source) and contribute `split_parts` chunks that flow through
        # the positive-only filter. Unsplittable records still drop.
        n_len = st["loaded"] - st["long"] - st["unsplittable"] \
                + (st["split_parts"] - st["split"])
        n_pos = n_len - st["no_pos"]
        n_cap = len(capped[s])
        cap_tag = f"cap={caps[s]}" if caps[s] is not None else "uncapped"
        print(f"   {s:<5} loaded {st['loaded']:>9d} → length {n_len:>9d} "
              f"→ positive {n_pos:>9d} → {cap_tag} {n_cap:>9d}")
        extra = []
        if st["multistress"]:   extra.append(f"multistress excluded {st['multistress']}")
        if st["long"]:          extra.append(f"too long {st['long']}")
        if st["split"]:         extra.append(f"split {st['split']}→{st['split_parts']} chunks")
        if st["unsplittable"]:  extra.append(f"unsplittable (dropped) {st['unsplittable']}")
        if st["unknown_len"]:   extra.append(f"unknown length (kept) {st['unknown_len']}")
        if st["no_pos"]:        extra.append(f"no positive frame {st['no_pos']}")
        if extra:
            print(f"         dropped: " + ", ".join(extra))
        if n_cap == 0:
            if st["loaded"] == 0:   stage = "load (no records with this split + label_key)"
            elif n_len == 0:        stage = f"length filter (all >{max_s}s)"
            elif n_pos == 0:        stage = "positive-only filter (no positive frames anywhere)"
            else:                   stage = "cap"
            empty.append(f"{s}: emptied at {stage}")

    if cfg.require_positive:
        print("   ⚠️  positive-only applies to dev/test too — F1+ is optimistic vs. natural prevalence")
    if len(cfg.jsonl_paths) > 1:
        print(f"   train lang mix: {dict(Counter(r['dataset'] for r in capped['train']))}")
    if empty:
        raise ValueError("empty split after filtering — " + "; ".join(empty))
    return capped["train"], capped["dev"], capped["test"]

def rough_eta_seconds(n_train: int, n_dev: int, cfg: Config, rec_per_s: float) -> float:
    train_recs = (n_train * cfg.num_epochs) + ((n_train + n_dev) * cfg.num_epochs)
    return train_recs / max(1e-9, rec_per_s)


def print_rough_eta(n_train: int, n_dev: int, cfg: Config) -> None:
    eta = rough_eta_seconds(n_train, n_dev, cfg, cfg.eta_rec_per_s_guess)
    print(f"\n⏱  rough ETA ~{fmt_mmss(eta)} for {cfg.num_epochs} epoch(s) × 2 phases "
          f"(guess {cfg.eta_rec_per_s_guess:.0f} train-rec/s — recalibrates after phase 1)")


def print_recalibrated_eta(n_train: int, n_dev: int, cfg: Config) -> None:
    p1_secs = STAGE_TIMES["end phase 1"] - STAGE_TIMES["model prep"]
    rate = (n_train * cfg.num_epochs) / max(1e-9, p1_secs)
    p2_secs = (n_train + n_dev) * cfg.num_epochs / max(1e-9, rate)
    print(f"⏱  phase 1 took {fmt_mmss(p1_secs)} → ~{rate:.0f} train-rec/s  |  "
          f"phase 2 rough ETA ~{fmt_mmss(p2_secs)}\n")


# ═══════════════════════════════════════════════════════════════════════════════
# Labels & mappings, frame-rate guard
# ═══════════════════════════════════════════════════════════════════════════════

def build_label_maps(cfg: Config, train_records, dev_records, test_records):
    """Frame-flavored label map. Frame labels must all appear in
    ``cfg.label_order``. The per-split counts are FRAMES (tokens), not records."""
    label2id = {lab: i for i, lab in enumerate(cfg.label_order)}
    id2label = {i: lab for i, lab in enumerate(cfg.label_order)}
    num_labels = len(cfg.label_order)

    seen = set()
    for r in train_records + dev_records + test_records:
        seen.update(r["labels"][cfg.label_key])
    unknown = seen - set(label2id)
    if unknown:
        raise ValueError(
            f"frame labels not in label_order: {sorted(unknown)}. "
            f"Fix label_order or fix the data."
        )

    def _fc(records):
        c = Counter()
        for r in records: c.update(r["labels"][cfg.label_key])
        return c
    ftr = _fc(train_records); fdv = _fc(dev_records); fte = _fc(test_records)
    print(f"Frame labels ({num_labels}, canonical order) — counts are FRAMES:")
    print(f"   {'class':>10}  {'train':>12}  {'dev':>12}  {'test':>12}")
    for lab in cfg.label_order:
        print(f"   {str(lab):>10}  {ftr.get(lab,0):>12d}  {fdv.get(lab,0):>12d}  {fte.get(lab,0):>12d}")
    print(f"   {'TOTAL':>10}  {sum(ftr.values()):>12d}  {sum(fdv.values()):>12d}  {sum(fte.values()):>12d}")
    return label2id, id2label, num_labels


def validate_frame_rate(records: list[dict], required_hz: int) -> None:
    missing = [r["instance_id"] for r in records if r.get("frame_rate_hz") is None]
    bad = [(r["instance_id"], r["frame_rate_hz"]) for r in records
           if r.get("frame_rate_hz") is not None and r["frame_rate_hz"] != required_hz]
    if missing:
        raise ValueError(f"{len(missing)} records missing frame_rate_hz. "
                         f"Examples: {missing[:5]}")
    if bad:
        rates = sorted({b[1] for b in bad})
        raise ValueError(f"{len(bad)} records have frame_rate_hz != {required_hz} "
                         f"(seen: {rates}). Examples: {bad[:5]}")


def drop_long_records(records: list[dict], max_s: float) -> tuple[list[dict], int]:
    kept, dropped = [], 0
    for r in records:
        try:
            dur = udp.get_wav_duration(r["audio_path"])
        except Exception as e:
            print(f"⚠️  could not read duration for {r['instance_id']}: {e}; keeping")
            kept.append(r); continue
        if dur > max_s:
            dropped += 1; continue
        kept.append(r)
    return kept, dropped


# ═══════════════════════════════════════════════════════════════════════════════
# Model-family detection + output-length formulas
# ═══════════════════════════════════════════════════════════════════════════════

def detect_model_family(hf_config) -> str:
    """Return 'wav2vec2' or 'wav2vec2_bert'. Raises on other families."""
    mt = getattr(hf_config, "model_type", "unknown")
    if mt == "wav2vec2":
        return "wav2vec2"
    if mt == "wav2vec2-bert":
        return "wav2vec2_bert"
    raise ValueError(
        f"unsupported model_type={mt!r}. Supported families: wav2vec2, wav2vec2-bert "
        f"(add a compute_output_length branch + a head class to extend)"
    )


def compute_output_length(hf_config, input_length: int, family: str) -> int:
    """Model-frame count for one input.

    - wav2vec2: input is raw audio samples; CNN stride formula.
    - wav2vec2_bert: input is filterbank frames; only the (optional) adapter
      downsamples. Encoder itself preserves the frame count."""
    if family == "wav2vec2":
        out = int(input_length)
        for k, s in zip(hf_config.conv_kernel, hf_config.conv_stride):
            out = (out - int(k)) // int(s) + 1
        return max(out, 0)
    if family == "wav2vec2_bert":
        out = int(input_length)
        if getattr(hf_config, "add_adapter", False):
            num_layers = int(getattr(hf_config, "num_adapter_layers", 1))
            kernel = int(getattr(hf_config, "adapter_kernel_size", 3))
            stride = int(getattr(hf_config, "adapter_stride", 2))
            for _ in range(num_layers):
                out = (out - kernel) // stride + 1
        return max(out, 0)
    raise ValueError(f"unknown family {family!r}")


def align_labels_to_frames(label_seq, n_frames: int) -> list:
    """Nearest-neighbor resize of `label_seq` to `n_frames`. 50 Hz source →
    per-record model-frame count."""
    L = len(label_seq)
    if L == 0 or n_frames == 0:
        return []
    if L == n_frames:
        return list(label_seq)
    out = []
    for j in range(n_frames):
        i = (j * L) // n_frames
        out.append(label_seq[min(i, L - 1)])
    return out


# ═══════════════════════════════════════════════════════════════════════════════
# Dataset prep + preprocessing (both families)
# ═══════════════════════════════════════════════════════════════════════════════

def prepare_dataset_dict(records: list[dict], cfg: Config, label2id: dict) -> list[dict]:
    """Canonical records → list-of-dicts for Dataset.from_list. Frame labels
    mapped through label2id (no-op for binary [0, 1])."""
    items = []
    for r in records:
        raw = r["labels"][cfg.label_key]
        items.append({
            "instance_id": r["instance_id"],
            "file_id":     r.get("file_id", ""),
            "audio_path":  str(udp.from_project_relative(r["audio_path"])),
            "start_t":     r.get("start_t"),      # word-frame: sub-clip within audio_path
            "end_t":       r.get("end_t"),
            "labels":      [label2id[v] for v in raw],
        })
    return items


def make_preprocess_function(feature_extractor, hf_config, family: str):
    """Factory: bind the model config + family into a preprocess function that
    (a) loads and slices audio, (b) runs feature extraction, and (c) aligns
    the 50 Hz label sequence to the model's per-record output frame count."""
    audio_key = feature_extractor.model_input_names[0]

    def preprocess_function(examples):
        audio_arrays = []
        for path, st, et in zip(examples["audio_path"], examples["start_t"], examples["end_t"]):
            data, sr = sf.read(path, dtype="float32", always_2d=False)
            if data.ndim == 2:
                data = data.mean(axis=1)
            if sr != 16000:
                import librosa
                data = librosa.resample(data, orig_sr=sr, target_sr=16000)
            if st is not None and et is not None:
                a = max(0, int(round(st * 16000)))
                b = min(len(data), int(round(et * 16000)))
                data = data[a:b]
            audio_arrays.append(data)

        if audio_key == "input_values":
            inputs = feature_extractor(
                audio_arrays, sampling_rate=16000, return_tensors=None, padding=False,
            )
            features = inputs[audio_key]
        else:
            # SeamlessM4T-style: variable-length filterbanks. Pad within this
            # preprocess batch so numpy can stack, then unpack via attention_mask
            # so the DataCollator can re-pad to the training-batch length.
            inputs = feature_extractor(
                audio_arrays, sampling_rate=16000, return_tensors="np", padding="longest",
            )
            feats = inputs[audio_key]         # (B, max_frames, feat_dim)
            mask = inputs["attention_mask"]   # (B, max_frames)
            features = [feats[i, : int(mask[i].sum())] for i in range(len(feats))]

        aligned_labels = []
        for feat, label_seq in zip(features, examples["labels"]):
            n_frames = compute_output_length(hf_config, len(feat), family)
            aligned_labels.append(align_labels_to_frames(label_seq, n_frames))
        return {audio_key: features, "labels": aligned_labels}
    return preprocess_function


def load_feature_extractor(cfg: Config):
    """AutoFeatureExtractor with attention_mask FORCED on. wav2vec2-base ships
    return_attention_mask=False; without the mask the encoder mean-pools over
    padding, which degrades every downstream head."""
    print(f"loading feature extractor: {cfg.model_name}")
    feature_extractor = AutoFeatureExtractor.from_pretrained(cfg.model_name)
    feature_extractor.return_attention_mask = True
    print(f"   sampling_rate         = {feature_extractor.sampling_rate}")
    print(f"   return_attention_mask = {feature_extractor.return_attention_mask}")
    print(f"   model_input_names[0]  = {feature_extractor.model_input_names[0]}")
    return feature_extractor


class DataCollatorForFrame:
    """Pads audio within each batch, threads attention_mask through, and pads
    frame labels to the batch's longest sequence with IGNORE_INDEX (loss and
    metrics ignore those). Works for both `input_values` and `input_features`."""
    def __init__(self, feature_extractor, task_type: str = "classification"):
        self.feature_extractor = feature_extractor
        self.task_type = task_type
        self.audio_key = feature_extractor.model_input_names[0]

    def __call__(self, features):
        audio_seqs = [f[self.audio_key] for f in features]
        labels = [f["labels"] for f in features]
        batch = self.feature_extractor.pad(
            {self.audio_key: audio_seqs},
            padding=True, return_attention_mask=True, return_tensors="pt",
        )
        max_len = max(len(l) for l in labels)
        padded = []
        for l in labels:
            l = l.tolist() if torch.is_tensor(l) else list(l)
            padded.append(l + [IGNORE_INDEX] * (max_len - len(l)))
        dtype = torch.long if self.task_type == "classification" else torch.float32
        batch["labels"] = torch.tensor(padded, dtype=dtype)
        return batch


# ═══════════════════════════════════════════════════════════════════════════════
# Model — per-frame heads for both families, with ignore_index=-100
# ═══════════════════════════════════════════════════════════════════════════════

def _frame_cls_forward(self, hidden, labels):
    """Shared per-frame classifier tail: dropout → Linear → token-CE with
    ignore_index. Belt-and-suspenders truncate/pad if labels and logits ever
    drift by a frame (preprocess should have aligned them exactly)."""
    hidden = self.dropout(hidden)
    logits = self.classifier(hidden)      # (B, T, num_labels)
    loss = None
    if labels is not None:
        T_model, T_lab = logits.shape[1], labels.shape[1]
        if T_lab > T_model:
            labels = labels[:, :T_model]
        elif T_lab < T_model:
            pad = torch.full(
                (labels.shape[0], T_model - T_lab),
                IGNORE_INDEX, dtype=labels.dtype, device=labels.device,
            )
            labels = torch.cat([labels, pad], dim=1)
        fct = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)
        loss = fct(logits.reshape(-1, self.num_labels), labels.reshape(-1))
    return {"loss": loss, "logits": logits}


class Wav2Vec2ForFrameCLS(Wav2Vec2PreTrainedModel):
    """Wav2Vec2 body + per-frame classifier. Token-CE with ignore_index=-100."""

    def __init__(self, config, head_dropout: float = 0.1):
        super().__init__(config)
        self.num_labels = config.num_labels
        self.wav2vec2 = Wav2Vec2Model(config)
        self.dropout = nn.Dropout(head_dropout)
        self.classifier = nn.Linear(config.hidden_size, config.num_labels)
        self.post_init()

    def forward(self, input_values, attention_mask=None, labels=None):
        out = self.wav2vec2(input_values, attention_mask=attention_mask)
        return _frame_cls_forward(self, out.last_hidden_state, labels)


if _HAS_W2V_BERT:
    class Wav2Vec2BertForFrameCLS(Wav2Vec2BertPreTrainedModel):
        """Wav2Vec2Bert body + per-frame classifier. Same head + loss as the
        wav2vec2 variant; the body accepts input_features, not input_values."""

        def __init__(self, config, head_dropout: float = 0.1):
            super().__init__(config)
            self.num_labels = config.num_labels
            self.wav2vec2_bert = Wav2Vec2BertModel(config)
            self.dropout = nn.Dropout(head_dropout)
            self.classifier = nn.Linear(config.hidden_size, config.num_labels)
            self.post_init()

        def forward(self, input_features, attention_mask=None, labels=None):
            out = self.wav2vec2_bert(input_features, attention_mask=attention_mask)
            return _frame_cls_forward(self, out.last_hidden_state, labels)
else:
    Wav2Vec2BertForFrameCLS = None   # sentinel; build_model raises if picked


def build_model(cfg: Config, num_labels: int, label2id, id2label):
    """Dispatch on model family. transformers 5.x requires str label2id keys
    at the from_pretrained boundary — stringified here; the in-process maps
    keep native types.

    For fine-tuned checkpoints (e.g. classla/Wav2Vec2BertPrimaryStress...),
    load with ignore_mismatched_sizes=True so a body-only match still works
    even if the checkpoint's classifier shape differs."""
    hf_label2id = {str(k): int(v) for k, v in label2id.items()}
    hf_id2label = {int(k): str(v) for k, v in id2label.items()}
    hf_config = AutoConfig.from_pretrained(
        cfg.model_name, num_labels=num_labels,
        label2id=hf_label2id, id2label=hf_id2label,
    )
    family = detect_model_family(hf_config)

    if family == "wav2vec2":
        model = Wav2Vec2ForFrameCLS.from_pretrained(
            cfg.model_name, config=hf_config, head_dropout=cfg.head_dropout,
            ignore_mismatched_sizes=True,
        )
    elif family == "wav2vec2_bert":
        if Wav2Vec2BertForFrameCLS is None:
            raise ImportError(
                "wav2vec-BERT support requires transformers with Wav2Vec2Bert*. "
                "Upgrade transformers or pick a wav2vec2 model_name."
            )
        model = Wav2Vec2BertForFrameCLS.from_pretrained(
            cfg.model_name, config=hf_config, head_dropout=cfg.head_dropout,
            ignore_mismatched_sizes=True,
        )
    else:
        raise ValueError(f"unhandled family {family!r}")

    if cfg.freeze_feature_encoder:
        backbone_name = model.base_model_prefix
        backbone = getattr(model, backbone_name, None)
        if backbone is not None and hasattr(backbone, "freeze_feature_encoder"):
            backbone.freeze_feature_encoder()
            print(f"🔒 feature encoder frozen on backbone '{backbone_name}'")
        else:
            # wav2vec-BERT 2.0 has no CNN feature encoder (input is filterbanks).
            print(f"ℹ️  '{backbone_name}' has no feature_encoder to freeze — skipping")

    return model, family, hf_config


# ═══════════════════════════════════════════════════════════════════════════════
# Metrics
# ═══════════════════════════════════════════════════════════════════════════════

def compute_frame_metrics(eval_pred):
    """Frame-level metrics, non-pad frames only, flattened across the batch.

    Five numbers land in the epoch log:
    - `frame_accuracy` — fraction of frames the model got right. Cheap and
      easy to read but misleading on imbalanced data: a constant-0 model on
      a corpus where 85 % of frames are silent scores 0.85.
    - `frame_macro_f1` — mean of the per-class F1 scores. The background class
      almost always lands near 1.0 (easy to classify silent frames), which
      inflates the mean. Kept as a reference, not a selection target.
    - `frame_f1_positive` — binary F1 on `(label != 0)` vs `(pred != 0)`.
      Every non-background class is collapsed to "positive". Answers the
      honest question: does the model detect FPs at all, regardless of which
      FP sub-class it picks. On a binary task this equals the old
      "positive class" F1.
    - `frame_macro_f1_nobkg` — mean of per-class F1 scores excluding index 0.
      Conditional-shape metric: given a positive frame is detected, does the
      model name the right sub-class (V, N, VN, O, F …). Low on rare tails.
    - `frame_acc_pos` — accuracy over gold frames with `label != 0` only.
      Equals aggregate recall on positives. Climbs when the model starts
      firing on real FPs; stays near zero while the model hides behind "none".

    Pair `frame_f1_positive` with `frame_macro_f1_nobkg` as the two north-star
    numbers: the first says the model detects FPs, the second says it names
    them. `frame_acc_pos` is a sanity read-out for the recall side."""
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    mask = labels != IGNORE_INDEX
    y_true = labels[mask]; y_pred = preds[mask]

    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    n_classes = int(logits.shape[-1])
    per_class_f1 = f1_score(
        y_true, y_pred, labels=list(range(n_classes)), average=None, zero_division=0,
    )
    # Binary F1 collapsing every non-background class into one "positive" class.
    y_true_bin = (y_true != 0).astype(np.int64)
    y_pred_bin = (y_pred != 0).astype(np.int64)
    f1_pos = float(f1_score(y_true_bin, y_pred_bin, pos_label=1, zero_division=0))
    # Macro F1 over every class EXCEPT index 0 (background). On a binary task
    # this equals `frame_f1_positive`.
    f1_nobkg = float(per_class_f1[1:].mean()) if n_classes > 1 else 0.0
    # Accuracy over gold-positive frames only (= aggregate recall on positives).
    pos_mask = y_true != 0
    acc_pos = float((y_pred[pos_mask] == y_true[pos_mask]).mean()) if pos_mask.any() else 0.0
    return {
        "frame_accuracy":       acc,
        "frame_macro_f1":       macro_f1,
        "frame_f1_positive":    f1_pos,
        "frame_macro_f1_nobkg": f1_nobkg,
        "frame_acc_pos":        acc_pos,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Per-epoch artifacts (predictions.json + gold/pred strip plot)
# ═══════════════════════════════════════════════════════════════════════════════

def save_predictions_json(predictions, labels, items, out_path: Path, id2label: dict):
    pred_idx = np.argmax(predictions, axis=-1) if predictions.ndim == 3 else predictions
    prob_pos_all = None
    if predictions.ndim == 3:
        z = predictions - predictions.max(axis=-1, keepdims=True)
        ez = np.exp(z)
        prob_pos_all = (ez / ez.sum(axis=-1, keepdims=True))[..., -1]
    out = []
    for i, item in enumerate(items):
        valid = labels[i] != IGNORE_INDEX
        gold_seq = labels[i][valid].tolist()
        pred_seq = pred_idx[i][valid].tolist()
        rec = {
            "instance_id": item["instance_id"],
            "file_id":     item.get("file_id", ""),
            "n_frames":    int(len(gold_seq)),
            "gold":        [id2label[int(g)] for g in gold_seq],
            "pred":        [id2label[int(p)] for p in pred_seq],
            "gold_raw":    [int(g) for g in gold_seq],
            "pred_raw":    [int(p) for p in pred_seq],
        }
        if prob_pos_all is not None:
            rec["prob_pos"] = [round(float(x), 4) for x in prob_pos_all[i][valid]]
        out.append(rec)
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False))


# ── Plot palette (see ref_files/colors.md) ────────────────────────────────
COLOR_GOLD_POS      = "#ffa500"   # orange — binary gold-positive frame (annotator)
COLOR_PRED_MATCH    = "#1f77b4"   # blue   — pred fired AND matches gold
COLOR_PRED_MISMATCH = "#ff5c5c"   # red    — pred fired AND does NOT match gold
COLOR_BG            = "#f0f0f0"   # neutral gray — silent frame


def _render_gold_pred_pair(gold_seq, pred_seq) -> np.ndarray:
    """Build a (2, T, 4) RGBA strip with the canonical three-color scheme
    (see `ref_files/colors.md`):

    - Gold row: every non-zero gold frame is orange; silent frames are gray.
      Color says "the annotator marked this as any FP" — nothing more. The
      *class* is drawn separately as text on the span via
      `_annotate_class_spans`.
    - Pred row: pred matches gold (both non-zero, same class) → blue; pred is
      non-zero but wrong (wrong class OR fired on a silent frame) → red; pred
      is zero → gray. A missed positive (gold != 0, pred == 0) shows as an
      orange cell above a gray cell."""
    T = len(gold_seq)
    if T == 0:
        return np.zeros((2, 0, 4), dtype=float)
    strip = np.empty((2, T, 4), dtype=float)
    bg     = mcolors.to_rgba(COLOR_BG)
    gold_c = mcolors.to_rgba(COLOR_GOLD_POS)
    pmat   = mcolors.to_rgba(COLOR_PRED_MATCH)
    pmis   = mcolors.to_rgba(COLOR_PRED_MISMATCH)
    for t in range(T):
        g = int(gold_seq[t]); p = int(pred_seq[t])
        strip[0, t] = bg if g == 0 else gold_c
        if p == 0:
            strip[1, t] = bg
        elif p == g:
            strip[1, t] = pmat
        else:
            strip[1, t] = pmis
    return strip


def _annotate_class_spans(ax, seq, id2label: dict, row_y: int,
                          min_span_frames: int = 3) -> None:
    """Draw the class name as centered text inside each contiguous non-zero
    run in `seq`. Spans narrower than `min_span_frames` are skipped — they
    would overlap neighbors and are unreadable at the usual figure width.
    Text is white with a thin black stroke so it reads on orange, blue, and
    red backgrounds without a per-color special case."""
    T = len(seq)
    i = 0
    while i < T:
        v = int(seq[i])
        if v == 0:
            i += 1
            continue
        j = i
        while j < T and int(seq[j]) == v:
            j += 1
        if j - i >= min_span_frames:
            mid = (i + j - 1) / 2
            ax.text(mid, row_y, id2label[v], ha="center", va="center",
                    fontsize=7, color="white", fontweight="bold",
                    path_effects=[mpe.withStroke(linewidth=1.5,
                                                 foreground="black")])
        i = j


def plot_example_predictions(predictions, labels, items, out_path: Path,
                             id2label: dict, n_examples: int):
    pred_idx = np.argmax(predictions, axis=-1) if predictions.ndim == 3 else predictions
    n = min(n_examples, len(items))
    if n == 0:
        return
    fig, axes = plt.subplots(n, 1, figsize=(10, max(2, 0.9 * n)), squeeze=False)
    axes = axes[:, 0]
    for i in range(n):
        valid = labels[i] != IGNORE_INDEX
        gold_seq = labels[i][valid]
        pred_seq = pred_idx[i][valid]
        strip = _render_gold_pred_pair(gold_seq, pred_seq)
        ax = axes[i]
        ax.imshow(strip, aspect="auto", interpolation="nearest")
        _annotate_class_spans(ax, gold_seq, id2label, row_y=0)
        _annotate_class_spans(ax, pred_seq, id2label, row_y=1)
        ax.set_yticks([0, 1]); ax.set_yticklabels(["gold", "pred"], fontsize=8)
        ax.set_xticks([])
        title = items[i]["instance_id"]
        ax.set_title(("..." + title[-57:]) if len(title) > 60 else title,
                     fontsize=8, loc="left")
    legend_specs = [
        (mcolors.to_rgba(COLOR_GOLD_POS),      "gold: any FP"),
        (mcolors.to_rgba(COLOR_PRED_MATCH),    "pred: correct class"),
        (mcolors.to_rgba(COLOR_PRED_MISMATCH), "pred: wrong class"),
        (mcolors.to_rgba(COLOR_BG),            "silent"),
    ]
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c, _ in legend_specs]
    fig.legend(handles, [l for _, l in legend_specs],
               loc="lower center", ncol=4, fontsize=8,
               bbox_to_anchor=(0.5, -0.02))
    plt.tight_layout(rect=[0, 0.03, 1, 1])
    fig.savefig(out_path, bbox_inches="tight"); plt.close(fig)


# ═══════════════════════════════════════════════════════════════════════════════
# EpochCheckpointCallback + best-epoch selection
# ═══════════════════════════════════════════════════════════════════════════════

class EpochCheckpointCallback(TrainerCallback):
    """After every epoch: predict on eval, log metrics + per-epoch artifacts.
    When `track_best_state=True`, also stash the model's state_dict to a tmp
    file each time the eval metric improves. `run_phase` restores that state
    before calling `model.save_pretrained(best_dir)` — otherwise `best_model/`
    would silently receive the LAST epoch's weights, not the best."""

    def __init__(self, phase_dir: Path, eval_dataset, eval_items,
                 compute_metrics, data_collator, cfg: Config,
                 label_order: list, id2label: dict,
                 track_best_state: bool = False):
        self.phase_dir = phase_dir
        self.logs_dir = phase_dir / "epoch_logs"
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.eval_dataset = eval_dataset
        self.eval_items = eval_items
        self.compute_metrics = compute_metrics
        self.data_collator = data_collator
        self.cfg = cfg
        self.label_order = label_order
        self.id2label = id2label
        self.epoch_results: list[dict] = []

        # Best-state tracking (frame engine is classification-only; higher-is-better).
        self.track_best_state = track_best_state
        self.best_metric_name = cfg.best_metric_classification
        self.best_metric_val = -float("inf")
        self.best_state_epoch: int | None = None
        self.best_state_path = phase_dir / ".best_state.pt"

    def on_epoch_end(self, args, state, control, model=None, **kwargs):
        epoch = int(state.epoch)
        print(f"\n💾 logging epoch {epoch}…")
        epoch_dir = self.logs_dir / f"epoch_{epoch}"
        epoch_dir.mkdir(parents=True, exist_ok=True)

        # eval_trainer = Trainer(
        #     model=model, args=args,
        #     compute_metrics=self.compute_metrics, data_collator=self.data_collator,
        # )
        # out = eval_trainer.predict(self.eval_dataset)
        # metrics = {k.replace("test_", "eval_"): v for k, v in out.metrics.items()}
        eval_trainer = Trainer(
            model=model, args=args,
            compute_metrics=self.compute_metrics, data_collator=self.data_collator,
        )
        out = eval_trainer.predict(self.eval_dataset)
        try:
            eval_trainer.accelerator.free_memory()
        except Exception:
            pass
        del eval_trainer
        metrics = {k.replace("test_", "eval_"): v for k, v in out.metrics.items()}

        train_loss = None
        for log in reversed(state.log_history):
            if "loss" in log:
                train_loss = log["loss"]; break

        epoch_info = {"epoch": epoch, "train_loss": train_loss, **metrics}
        self.epoch_results.append(epoch_info)

        save_predictions_json(
            out.predictions, out.label_ids, self.eval_items,
            epoch_dir / "predictions.json", id2label=self.id2label,
        )
        plot_example_predictions(
            out.predictions, out.label_ids, self.eval_items,
            epoch_dir / "example_predictions.png",
            id2label=self.id2label, n_examples=self.cfg.n_examples_to_plot,
        )
        (epoch_dir / "epoch_summary.json").write_text(json.dumps(epoch_info, indent=2))
        print(f"   epoch={epoch}  macroF1={metrics.get('eval_frame_macro_f1', 0):.4f}  "
              f"acc={metrics.get('eval_frame_accuracy', 0):.4f}  "
              f"F1+={metrics.get('eval_frame_f1_positive', 0):.4f}  "
              f"F1_nobkg={metrics.get('eval_frame_macro_f1_nobkg', 0):.4f}  "
              f"accPos={metrics.get('eval_frame_acc_pos', 0):.4f}")

        if self.track_best_state:
            cur = metrics.get(f"eval_{self.best_metric_name}")
            if cur is not None and not (isinstance(cur, float) and np.isnan(cur)) \
                    and cur > self.best_metric_val:
                self.best_metric_val = cur
                self.best_state_epoch = epoch
                torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()},
                           self.best_state_path)
                print(f"   ↳ new best — epoch {epoch} "
                      f"({self.best_metric_name}={cur:.4f}); state stashed.")


def best_epoch_of(epoch_results: list[dict], cfg: Config) -> dict:
    """All frame metrics are higher-is-better; NaN-safe max."""
    m = cfg.best_metric_classification
    return max(
        epoch_results,
        key=lambda r: (r.get(f"eval_{m}", float("-inf"))
                       if r.get(f"eval_{m}") is not None
                       and not (isinstance(r.get(f"eval_{m}"), float) and np.isnan(r.get(f"eval_{m}")))
                       else float("-inf"))
    )


def release_gpu(verbose: bool = True) -> None:
    reserved_before_mb = None
    if torch.cuda.is_available():
        reserved_before_mb = torch.cuda.memory_reserved() // (1024 * 1024)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        try: torch.cuda.ipc_collect()
        except Exception: pass
        if verbose:
            reserved_after_mb = torch.cuda.memory_reserved() // (1024 * 1024)
            print(f"🧹 released model + emptied CUDA cache "
                  f"(reserved: {reserved_before_mb} MB → {reserved_after_mb} MB)")
    elif verbose:
        print("🧹 released Python refs (no CUDA device)")


# ═══════════════════════════════════════════════════════════════════════════════
# run_phase — train + evaluate + save best model (phase 2 only)
# ═══════════════════════════════════════════════════════════════════════════════

def run_phase(*, phase_name: str, train_records: list[dict], eval_records: list[dict],
              eval_split_name: str, save_best_model: bool,
              cfg: Config, run_dir: Path, model_dir: Path, feature_extractor,
              label2id, id2label, device: str) -> tuple[list[dict], dict]:
    udp.banner(f"PHASE: {phase_name}  (train→{eval_split_name})")
    phase_dir = run_dir / phase_name
    phase_dir.mkdir(parents=True, exist_ok=True)

    # print(f"building model config: {cfg.model_name}")
    # # We need hf_config + family BEFORE preprocess to compute per-record output
    # # length. build_model is called for the actual weights next.
    # hf_config_probe = AutoConfig.from_pretrained(cfg.model_name)
    # family = detect_model_family(hf_config_probe)
    # print(f"   model_type = {hf_config_probe.model_type}  → family = {family}")

    # train_items = prepare_dataset_dict(train_records, cfg, label2id)
    # eval_items  = prepare_dataset_dict(eval_records,  cfg, label2id)
    # train_ds = Dataset.from_list(train_items)
    # eval_ds  = Dataset.from_list(eval_items)

    # cpu_max = os.cpu_count() or 1
    # map_num_proc = min(cfg.map_num_proc, cpu_max)
    # dataloader_num_workers = min(cfg.dataloader_num_workers, cpu_max)
    # if map_num_proc < cfg.map_num_proc or dataloader_num_workers < cfg.dataloader_num_workers:
    #     print(f"⚙️  capped CPU workers to os.cpu_count()={cpu_max}: "
    #           f"map_num_proc {cfg.map_num_proc}→{map_num_proc}, "
    #           f"dataloader_num_workers {cfg.dataloader_num_workers}→{dataloader_num_workers}")

    # preprocess_fn = make_preprocess_function(feature_extractor, hf_config_probe, family)
    # print(f"preprocessing {len(train_ds)} train + {len(eval_ds)} eval "
    #       f"(batch_size={cfg.preprocess_batch_size})…")
    # train_ds = train_ds.map(
    #     preprocess_fn, batched=True, batch_size=cfg.preprocess_batch_size,
    #     remove_columns=train_ds.column_names, num_proc=map_num_proc,
    # )
    # eval_ds = eval_ds.map(
    #     preprocess_fn, batched=True, batch_size=cfg.preprocess_batch_size,
    #     remove_columns=eval_ds.column_names, num_proc=map_num_proc,
    # )
    # audio_key = feature_extractor.model_input_names[0]
    # train_ds.set_format(type="torch", columns=[audio_key, "labels"])
    # eval_ds.set_format(type="torch",  columns=[audio_key, "labels"])

    # print(f"building model: {cfg.model_name}")
    # model, family, _ = build_model(cfg, num_labels=len(cfg.label_order),
    #                                label2id=label2id, id2label=id2label)

    # data_collator = DataCollatorForFrame(feature_extractor, cfg.task_type)
    # compute_metrics = compute_frame_metrics

    # steps_per_epoch = max(1, len(train_ds) // (cfg.batch_size * cfg.grad_accum))
    # total_steps = steps_per_epoch * cfg.num_epochs
    # warmup_steps = int(total_steps * cfg.warmup_ratio)

    # if isinstance(cfg.logging_steps, str) and cfg.logging_steps == "auto":
    #     logging_steps = max(1, steps_per_epoch // 10)
    #     print(f"📝 logging_steps=auto → {logging_steps} (~10/epoch, "
    #           f"steps_per_epoch={steps_per_epoch})")
    # else:
    #     logging_steps = int(cfg.logging_steps)

    # _is_ampere = device == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8

    # training_args = TrainingArguments(
    #     output_dir=str(phase_dir / "trainer_tmp"),
    #     eval_strategy="no", save_strategy="no",
    #     logging_strategy="steps", logging_steps=logging_steps,
    #     report_to="none", label_names=["labels"],
    #     per_device_train_batch_size=cfg.batch_size,
    #     per_device_eval_batch_size=cfg.batch_size,
    #     num_train_epochs=cfg.num_epochs,
    #     gradient_accumulation_steps=cfg.grad_accum,
    #     learning_rate=cfg.learning_rate,
    #     warmup_steps=warmup_steps, lr_scheduler_type="linear",
    #     max_grad_norm=cfg.max_grad_norm,
    #     remove_unused_columns=False,
    #     use_cpu=(device == "cpu"),
    #     bf16=(device == "cuda"), tf32=_is_ampere,
    #     dataloader_num_workers=dataloader_num_workers,
    # )

    # callback = EpochCheckpointCallback(
    #     phase_dir=phase_dir, eval_dataset=eval_ds, eval_items=eval_items,
    #     compute_metrics=compute_metrics, data_collator=data_collator, cfg=cfg,
    #     label_order=cfg.label_order, id2label=id2label,
    # )

    # trainer = Trainer(
    #     model=model, args=training_args,
    #     train_dataset=train_ds, eval_dataset=eval_ds,
    #     compute_metrics=compute_metrics,
    #     data_collator=data_collator, callbacks=[callback],
    # )
    # print(f"🚀 training {cfg.num_epochs} epochs "
    #       f"(bs={cfg.batch_size} ga={cfg.grad_accum} lr={cfg.learning_rate})")
    # trainer.train()

    # (phase_dir / "all_epochs_summary.json").write_text(
    #     json.dumps(callback.epoch_results, indent=2)
    # )
    # best = best_epoch_of(callback.epoch_results, cfg)
    # print(f"\n🏆 best epoch in {phase_name}: {best['epoch']}")
    # for k, v in best.items():
    #     if isinstance(v, float):
    #         print(f"   {k}: {v:.4f}")
    #     else:
    #         print(f"   {k}: {v}")

    # if save_best_model:
    #     best_dir = model_dir / "best_model"
    #     best_dir.mkdir(parents=True, exist_ok=True)
    #     model.save_pretrained(best_dir)
    #     feature_extractor.save_pretrained(best_dir)
    #     src = phase_dir / "epoch_logs" / f"epoch_{best['epoch']}"
    #     if src.exists():
    #         for f in src.iterdir():
    #             shutil.copy(f, best_dir / f.name)
    #     (best_dir / "run_info.txt").write_text(
    #         f"run_name: {run_dir.name}\nrun_dir:  {run_dir}\n"
    #         f"phase:    {phase_name}\nepoch:    {best['epoch']}\n"
    #     )
    #     print(f"   saved best model → {best_dir.relative_to(PROJECT_ROOT)}")

    # shutil.rmtree(phase_dir / "trainer_tmp", ignore_errors=True)
    # del trainer, model
    # release_gpu(verbose=True)
    # return callback.epoch_results, best

    print(f"building model config: {cfg.model_name}")
    hf_config_probe = AutoConfig.from_pretrained(cfg.model_name)
    family = detect_model_family(hf_config_probe)
    print(f"   model_type = {hf_config_probe.model_type}  → family = {family}")

    train_items = prepare_dataset_dict(train_records, cfg, label2id)
    eval_items  = prepare_dataset_dict(eval_records,  cfg, label2id)
    train_ds = Dataset.from_list(train_items)
    eval_ds  = Dataset.from_list(eval_items)

    cpu_max = os.cpu_count() or 1
    map_num_proc = min(cfg.map_num_proc, cpu_max)
    dataloader_num_workers = min(cfg.dataloader_num_workers, cpu_max)
    if map_num_proc < cfg.map_num_proc or dataloader_num_workers < cfg.dataloader_num_workers:
        print(f"⚙️  capped CPU workers to os.cpu_count()={cpu_max}: "
              f"map_num_proc {cfg.map_num_proc}→{map_num_proc}, "
              f"dataloader_num_workers {cfg.dataloader_num_workers}→{dataloader_num_workers}")

    preprocess_fn = make_preprocess_function(feature_extractor, hf_config_probe, family)
    print(f"preprocessing {len(train_ds)} train + {len(eval_ds)} eval "
          f"(batch_size={cfg.preprocess_batch_size})…")
    train_ds = train_ds.map(
        preprocess_fn, batched=True, batch_size=cfg.preprocess_batch_size,
        remove_columns=train_ds.column_names, num_proc=map_num_proc,
    )
    eval_ds = eval_ds.map(
        preprocess_fn, batched=True, batch_size=cfg.preprocess_batch_size,
        remove_columns=eval_ds.column_names, num_proc=map_num_proc,
    )
    audio_key = feature_extractor.model_input_names[0]
    train_ds.set_format(type="torch", columns=[audio_key, "labels"])
    eval_ds.set_format(type="torch",  columns=[audio_key, "labels"])


    if torch.cuda.is_available():
        free_b, total_b = torch.cuda.mem_get_info()
        print(f"🧮 GPU free before model build: {free_b/2**30:.1f} / {total_b/2**30:.1f} GiB")

    model = trainer = callback = None
    try:
        print(f"building model: {cfg.model_name}")
        model, family, _ = build_model(cfg, num_labels=len(cfg.label_order),
                                       label2id=label2id, id2label=id2label)

        data_collator = DataCollatorForFrame(feature_extractor, cfg.task_type)
        compute_metrics = compute_frame_metrics

        steps_per_epoch = max(1, len(train_ds) // (cfg.batch_size * cfg.grad_accum))
        total_steps = steps_per_epoch * cfg.num_epochs
        warmup_steps = int(total_steps * cfg.warmup_ratio)

        if isinstance(cfg.logging_steps, str) and cfg.logging_steps == "auto":
            logging_steps = max(1, steps_per_epoch // 10)
            print(f"📝 logging_steps=auto → {logging_steps} (~10/epoch, "
                  f"steps_per_epoch={steps_per_epoch})")
        else:
            logging_steps = int(cfg.logging_steps)

        _is_ampere = device == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8

        training_args = TrainingArguments(
            output_dir=str(phase_dir / "trainer_tmp"),
            eval_strategy="no", save_strategy="no",
            logging_strategy="steps", logging_steps=logging_steps,
            report_to="none", label_names=["labels"],
            per_device_train_batch_size=cfg.batch_size,
            per_device_eval_batch_size=cfg.batch_size,
            num_train_epochs=cfg.num_epochs,
            gradient_accumulation_steps=cfg.grad_accum,
            learning_rate=cfg.learning_rate,
            warmup_steps=warmup_steps, lr_scheduler_type="linear",
            max_grad_norm=cfg.max_grad_norm,
            remove_unused_columns=False,
            use_cpu=(device == "cpu"),
            bf16=(device == "cuda"), tf32=_is_ampere,
            dataloader_num_workers=dataloader_num_workers,
        )

        callback = EpochCheckpointCallback(
            phase_dir=phase_dir, eval_dataset=eval_ds, eval_items=eval_items,
            compute_metrics=compute_metrics, data_collator=data_collator, cfg=cfg,
            label_order=cfg.label_order, id2label=id2label,
            track_best_state=save_best_model,
        )

        trainer = Trainer(
            model=model, args=training_args,
            train_dataset=train_ds, eval_dataset=eval_ds,
            compute_metrics=compute_metrics,
            data_collator=data_collator, callbacks=[callback],
        )
        print(f"🚀 training {cfg.num_epochs} epochs "
              f"(bs={cfg.batch_size} ga={cfg.grad_accum} lr={cfg.learning_rate})")
        trainer.train()

        epoch_results = callback.epoch_results
        (phase_dir / "all_epochs_summary.json").write_text(
            json.dumps(epoch_results, indent=2)
        )
        best = best_epoch_of(epoch_results, cfg)
        print(f"\n🏆 best epoch in {phase_name}: {best['epoch']}")
        for k, v in best.items():
            if isinstance(v, float):
                print(f"   {k}: {v:.4f}")
            else:
                print(f"   {k}: {v}")

        if save_best_model:
            best_dir = model_dir / "best_model"
            best_dir.mkdir(parents=True, exist_ok=True)

            # Restore best-epoch weights before saving. Without this, the model
            # in memory is the LAST epoch (trainer.train() leaves it there), which
            # would silently mislabel last-epoch weights as "best_model/".
            if callback.best_state_path.exists():
                stashed_epoch = callback.best_state_epoch
                print(f"   restoring best-epoch weights (epoch {stashed_epoch}) "
                      f"from {callback.best_state_path.name} before save")
                state = torch.load(callback.best_state_path, map_location="cpu")
                model.load_state_dict(state)
                del state
            else:
                print("   ⚠️  no best-state stash on disk — saving last-epoch weights. "
                      "(This should not happen unless track_best_state was off.)")

            model.save_pretrained(best_dir)
            feature_extractor.save_pretrained(best_dir)
            src = phase_dir / "epoch_logs" / f"epoch_{best['epoch']}"
            if src.exists():
                for f in src.iterdir():
                    shutil.copy(f, best_dir / f.name)
            (best_dir / "run_info.txt").write_text(
                f"run_name: {run_dir.name}\nrun_dir:  {run_dir}\n"
                f"phase:    {phase_name}\nepoch:    {best['epoch']}\n"
            )
            print(f"   saved best model → {best_dir.relative_to(PROJECT_ROOT)}")

        # Tmp state stash — if it exists on disk, drop it now; the save already
        # consumed it (or we failed before reaching save, in which case drop it
        # anyway so the next run starts clean).
        try:
            callback.best_state_path.unlink(missing_ok=True)
        except Exception:
            pass
    finally:
        # Runs on success AND failure. Nulling locals in this frame means a
        # traceback pinning the frame no longer pins the model/optimizer.
        if trainer is not None:
            try:
                trainer.accelerator.free_memory()
            except Exception:
                pass
        trainer = model = callback = None
        shutil.rmtree(phase_dir / "trainer_tmp", ignore_errors=True)
        release_gpu(verbose=True)

    # Chunk 12: mark phase completion. Missing sentinel = "re-run me" signal
    # for sspx run tasklist's skip semantics.
    from sspx._legacy.snapshots import write_done_sentinel
    write_done_sentinel(run_dir, phase_name)

    return epoch_results, best

# ═══════════════════════════════════════════════════════════════════════════════
# Run setup + summary
# ═══════════════════════════════════════════════════════════════════════════════

def model_tag(model_name: str) -> str:
    """Short acronym for a HF model name — goes into run folder names.
    e.g. 'facebook/wav2vec2-xls-r-300m' -> 'xls-r-300m'."""
    s = model_name.split("/")[-1].lower()
    table = {
        "wav2vec2-base": "w2v2-base",
        "wav2vec2-large": "w2v2-large",
        "wav2vec2-large-960h": "w2v2-large-960h",
        "wav2vec2-xls-r-300m": "xls-r-300m",
        "wav2vec2-xls-r-1b": "xls-r-1b",
        "wav2vec2-xls-r-2b": "xls-r-2b",
        "wav2vec2-large-xlsr-53": "xlsr-53",
        "w2v-bert-2.0": "w2v-bert",
        "wav2vec2bertprimarystressaudioframeclassifier": "classla-stress",
        "wav2vecbert2-filledpause": "classla-fp",
    }
    if s in table:
        return table[s]
    return s.replace("wav2vec2", "w2v2")


def _tee_stdout(run_dir: Path) -> None:
    """DISABLED. In-process stdout mirroring interferes with the HF Trainer's
    forked dataloader workers and deadlocks training. For a run.log, tee at
    the shell instead:

        python run_51_classification.py --use_gpu 2>&1 | tee runs/<...>/run.log

    (A fork-safe, buffer-safe in-process alternative is on the backlog.)
    """
    return


BUCKET = "train_frame"   # Chunk 10.5: fixed bucket under runs/ and models/


def make_run_dirs(cfg: Config, train_records: list[dict]) -> tuple[Path, Path, str]:
    # Naming contract (full mode):     runs/train_frame/<session>/{YYYY-MM-DD}_{HHMMSS}_{data}_{model_tag}_{task}/
    # Naming contract (test/demo):     runs/{mode}/{YYYY-MM-DD}_{HHMMSS}_{data}_{model_tag}_{task}/   (nuke-before-create)
    # Timestamp first → chronological sort. Colon-free time keeps the name portable (Windows, URL, CLI).
    dataset_name = train_records[0]["dataset"]
    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    m_tag = model_tag(cfg.model_name)
    run_name = f"{ts}_{dataset_name}_{m_tag}_{cfg.label_key}"
    session = cfg.session or dataset_name
    # Chunk 14.5: SSPX_RUN_ROOT overrides cfg.runs_dir for a wheel install
    # (no REPO_ROOT). Models_dir stays repo-relative per plan §5 scope.
    _run_env = os.environ.get("SSPX_RUN_ROOT")
    _runs_base = Path(_run_env).expanduser().resolve() if _run_env else udp.from_project_relative(cfg.runs_dir)
    if cfg.run_mode in ("test", "demo"):
        # Chunk 11.2 throwaway: flat under cfg.runs_dir (default runs/<mode>/), nuke tree first.
        run_root   = _runs_base
        model_root = udp.from_project_relative(cfg.models_dir)
        if run_root.exists():
            shutil.rmtree(run_root)
        if model_root.exists():
            shutil.rmtree(model_root)
        run_dir   = run_root / run_name
        model_dir = model_root / run_name
    else:
        run_dir   = _runs_base / BUCKET / session / run_name
        model_dir = udp.from_project_relative(cfg.models_dir) / BUCKET / session / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    _tee_stdout(run_dir)   # currently a no-op; see docstring for shell-level tee
    print(f"run_dir   = {run_dir.relative_to(PROJECT_ROOT)}    (per-epoch logs)")
    print(f"model_dir = {model_dir.relative_to(PROJECT_ROOT)}  (best_model goes here)")
    print(f"to capture: python ... 2>&1 | tee {(run_dir / 'run.log').relative_to(PROJECT_ROOT)}")
    (run_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2, default=str))
    return run_dir, model_dir, run_name


def print_run_summary(cfg: Config, run_name: str, run_dir: Path, model_dir: Path,
                      phase1_best: dict, phase2_best: dict) -> None:
    udp.banner(f"RUN SUMMARY: {run_name}")
    print(f"task        : {cfg.task_type}")
    print(f"label_key   : {cfg.label_key}")
    print(f"model       : {cfg.model_name}")
    print(f"epochs      : {cfg.num_epochs}")
    print(f"run_dir     : {run_dir.relative_to(PROJECT_ROOT)}    (logs)")
    print(f"model_dir   : {model_dir.relative_to(PROJECT_ROOT)}  (best model)\n")
    print(f"Phase 1 best (DEV)  — epoch {phase1_best['epoch']}:")
    for k, v in phase1_best.items():
        if isinstance(v, float):
            print(f"   {k}: {v:.4f}")
    print(f"\nPhase 2 best (TEST) — epoch {phase2_best['epoch']}:")
    for k, v in phase2_best.items():
        if isinstance(v, float):
            print(f"   {k}: {v:.4f}")
    print(f"\nbest model: {(model_dir / 'best_model').relative_to(PROJECT_ROOT)}")


def _best_test_predictions_path(run_dir: Path, phase2_best: dict) -> Path:
    """predictions.json for the best phase-2 (TEST) epoch. Raises if missing."""
    p = (run_dir / "phase2_test" / "epoch_logs"
         / f"epoch_{phase2_best['epoch']}" / "predictions.json")
    if not p.exists():
        raise FileNotFoundError(f"expected predictions at {p}")
    return p


def plot_test_confusion(run_dir: Path, phase2_best: dict, label2id: dict,
                        label_order: list, show: bool = True,
                        exclude_background: bool = False) -> None:
    """Frame-level row-normalized confusion matrix on the best phase-2 (TEST)
    epoch — each row sums to 100 (read it as ``of the true X frames, what
    did the model call them?``). Saves to
    ``<run_dir>/confusion_matrix_test.png``. The absolute-counts matrix is
    kept as a CSV sibling for anyone who wants the raw numbers.

    When ``exclude_background=True``, the plotted CM drops the row AND column
    for class 0 (background `"none"`) and re-normalizes against the
    non-background row totals — useful when the silent class dominates and
    squashes the interesting signal. Off by default so the plot matches the
    pre-collapse convention. The full CM (including background) always lands
    in `confusion_matrix_counts.csv` / `confusion_matrix_normalised.csv`."""
    preds_data = json.loads(_best_test_predictions_path(run_dir, phase2_best).read_text())
    y_true = [g for p in preds_data for g in p["gold_raw"]]
    y_pred = [pr for p in preds_data for pr in p["pred_raw"]]

    str_labels = [str(x) for x in label_order]
    n = len(label_order)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(n)))
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_rel = np.divide(cm.astype(float), row_sums,
                       out=np.zeros_like(cm, dtype=float),
                       where=row_sums != 0) * 100.0

    # Build the plot view — drop class 0 (background) when asked and when it
    # actually exists. Re-normalize the kept rows against their own (reduced)
    # totals so the colour scale uses the interesting signal, not the silent
    # majority.
    plot_cm = cm
    plot_labels = str_labels
    if exclude_background and n > 1:
        plot_cm = cm[1:, 1:]
        plot_labels = str_labels[1:]
    plot_row_sums = plot_cm.sum(axis=1, keepdims=True)
    plot_rel = np.divide(plot_cm.astype(float), plot_row_sums,
                         out=np.zeros_like(plot_cm, dtype=float),
                         where=plot_row_sums != 0) * 100.0
    pn = len(plot_labels)

    fig, ax = plt.subplots(figsize=(max(6, pn * 1.1), max(5, pn * 0.9)))
    sns.heatmap(plot_rel, annot=True, fmt=".1f", cmap="viridis",
                xticklabels=plot_labels, yticklabels=plot_labels, ax=ax)
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
    title = f"row-normalized %  — epoch {phase2_best['epoch']} on TEST"
    if exclude_background and n > 1:
        title += f"  (background '{str_labels[0]}' excluded from plot)"
    ax.set_title(title)

    plt.tight_layout()
    out = run_dir / "confusion_matrix_test.png"
    fig.savefig(out, dpi=120, bbox_inches="tight")
    print(f"saved {out.relative_to(PROJECT_ROOT)}")
    if show:
        plt.show()
    else:
        plt.close(fig)

    # Machine-readable twins of the PNG — ALWAYS carry the full CM including
    # the background row/column so a downstream tool can do its own excluding.
    _save_confusion_csvs(run_dir, cm, cm_rel, str_labels)


def _save_confusion_csvs(run_dir: Path, cm: np.ndarray, cm_rel: np.ndarray,
                         str_labels: list[str]) -> None:
    """Write counts + row-normalized confusion matrices as CSVs next to the PNG."""
    def _write(path: Path, matrix: np.ndarray, fmt: str) -> None:
        with path.open("w") as f:
            f.write("," + ",".join(str_labels) + "\n")
            for lbl, row in zip(str_labels, matrix):
                f.write(lbl + "," + ",".join(fmt % v for v in row) + "\n")
        print(f"saved {path.relative_to(PROJECT_ROOT)}")

    _write(run_dir / "confusion_matrix_counts.csv",      cm,     "%d")
    _write(run_dir / "confusion_matrix_normalised.csv",  cm_rel, "%.4f")


def _rank_records_by_error(preds_data: list[dict]) -> list[dict]:
    """Attach `_n_tot`, `_n_mis`, `_err` to each record and return the list."""
    scored = []
    for p in preds_data:
        gold, pred = p["gold_raw"], p["pred_raw"]
        n_tot = len(gold)
        if n_tot == 0:
            continue
        n_mis = sum(1 for g, pr in zip(gold, pred) if g != pr)
        scored.append({**p, "_n_tot": n_tot, "_n_mis": n_mis,
                       "_err": n_mis / n_tot})
    return scored


def plot_test_example_predictions(run_dir: Path, phase2_best: dict, id2label: dict,
                                  n_per_tier: int = 5, seed: int = 0,
                                  show: bool = True) -> None:
    """Gold-over-pred frame strips for a mix of TEST records from the best
    phase-2 epoch:

    - ``n_per_tier`` BEST examples (lowest per-record frame-error rate;
      ties broken by longer clips first — more interesting than a 3-frame
      trivially-correct word).
    - ``n_per_tier`` WORST examples (highest error rate; same tie-break).
    - ``2 * n_per_tier`` RANDOM examples from the rest.

    Ranking is deterministic given the model; only the RANDOM tier depends
    on ``seed`` — bump ``seed`` in the notebook to re-roll the random picks
    without changing best/worst.

    Saves to ``<run_dir>/example_predictions_test.png`` when ``seed=0``, or
    to ``example_predictions_test_seed<N>.png`` for a non-zero seed so
    repeated calls do not overwrite the default plot."""
    preds_data = json.loads(_best_test_predictions_path(run_dir, phase2_best).read_text())
    scored = _rank_records_by_error(preds_data)
    if not scored:
        print("⚠️  no predictions with frames to plot"); return

    # Best / worst: sort by err (asc / desc). Break ties by n_tot desc so a
    # long clip that got everything right beats a 2-frame clip that also did.
    by_best  = sorted(scored, key=lambda r: (r["_err"],  -r["_n_tot"]))
    by_worst = sorted(scored, key=lambda r: (-r["_err"], -r["_n_tot"]))

    best_recs  = by_best[:n_per_tier]
    best_ids   = {r["instance_id"] for r in best_recs}
    worst_recs: list = []
    for r in by_worst:
        if r["instance_id"] in best_ids:
            continue
        worst_recs.append(r)
        if len(worst_recs) >= n_per_tier:
            break
    picked = best_ids | {r["instance_id"] for r in worst_recs}
    rest = [r for r in scored if r["instance_id"] not in picked]
    n_rand = min(2 * n_per_tier, len(rest))
    rand_recs = random.Random(seed).sample(rest, k=n_rand)

    tiers = [
        ("BEST",  best_recs),
        ("WORST", worst_recs),
        ("RAND",  rand_recs),
    ]
    total_rows = sum(len(recs) for _, recs in tiers)
    if total_rows == 0:
        print("⚠️  nothing to plot"); return

    fig, axes = plt.subplots(total_rows, 1,
                             figsize=(10, max(2, 0.85 * total_rows)),
                             squeeze=False)
    axes = axes[:, 0]
    row_i = 0
    for tier_name, recs in tiers:
        for j, p in enumerate(recs, 1):
            strip = _render_gold_pred_pair(p["gold_raw"], p["pred_raw"])
            ax = axes[row_i]
            ax.imshow(strip, aspect="auto", interpolation="nearest")
            _annotate_class_spans(ax, p["gold_raw"], id2label, row_y=0)
            _annotate_class_spans(ax, p["pred_raw"], id2label, row_y=1)
            ax.set_yticks([0, 1]); ax.set_yticklabels(["gold", "pred"], fontsize=8)
            ax.set_xticks([])
            title_id = p["instance_id"]
            title_id = ("..." + title_id[-52:]) if len(title_id) > 55 else title_id
            match = p["_n_tot"] - p["_n_mis"]
            match_pct = 100.0 * match / p["_n_tot"]
            ax.set_title(f"[{tier_name} #{j}] {title_id}   "
                         f"match={match}/{p['_n_tot']} ({match_pct:.1f}%)",
                         fontsize=8, loc="left")
            row_i += 1

    legend_specs = [
        (mcolors.to_rgba(COLOR_GOLD_POS),      "gold: any FP"),
        (mcolors.to_rgba(COLOR_PRED_MATCH),    "pred: correct class"),
        (mcolors.to_rgba(COLOR_PRED_MISMATCH), "pred: wrong class"),
        (mcolors.to_rgba(COLOR_BG),            "silent"),
    ]
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c, _ in legend_specs]
    fig.legend(handles, [l for _, l in legend_specs],
               loc="lower center", ncol=4, fontsize=8,
               bbox_to_anchor=(0.5, -0.01))
    plt.tight_layout(rect=[0, 0.02, 1, 1])
    fname = ("example_predictions_test.png" if seed == 0
             else f"example_predictions_test_seed{seed}.png")
    out = run_dir / fname
    fig.savefig(out, bbox_inches="tight")
    print(f"saved {out.relative_to(PROJECT_ROOT)}  "
          f"({len(best_recs)} best + {len(worst_recs)} worst + "
          f"{len(rand_recs)} random, seed={seed})")
    if show:
        plt.show()
    else:
        plt.close(fig)


def spot_check(run_dir: Path, phase2_best: dict, k: int = 5, seed: int = 0) -> None:
    epoch_dir = run_dir / "phase2_test" / "epoch_logs" / f"epoch_{phase2_best['epoch']}"
    preds_path = epoch_dir / "predictions.json"
    if not preds_path.exists():
        print(f"⚠️  {preds_path} missing — nothing to spot-check")
        return
    rows = json.loads(preds_path.read_text())
    sample = random.Random(seed).sample(rows, k=min(k, len(rows)))
    udp.banner(f"INFERENCE SPOT-CHECK — {len(sample)} random TEST examples")
    for p in sample:
        print(f"  {p['instance_id']}   ({p['n_frames']} frames)")
        gold = p["gold_raw"]; pred = p["pred_raw"]
        matched = sum(1 for g, pr in zip(gold, pred) if g == pr)
        print(f"     frame-match  {matched}/{len(gold)}  "
              f"({100.0 * matched / max(1, len(gold)):.1f}%)")
        if "prob_pos" in p and p["prob_pos"]:
            peak = max(p["prob_pos"])
            print(f"     peak prob_pos = {peak:.3f}")
        print()
