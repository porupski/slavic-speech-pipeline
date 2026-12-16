# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: ssp
#     language: python
#     name: python3
# ---

# %% [markdown]
# # 35 — FP event JSONL → multi-class frame JSONL
#
# Takes the per-event JSONL that `33_tg_to_jsonl.py` produced
# (`data/processed_jsonl/parlaspeech_hr_fp_events.jsonl` — one row per
# annotated FP event, scalar `labels.fp_type` / `labels.fp_phones`) and turns
# it into the per-utterance frame JSONL that `5_frame_models/51_train_frame_
# classification.py` expects (one row per source utterance, label value is a
# 50 Hz list of per-frame class labels).
#
# Mirrors the shape of `34_stress_tg_to_jsonl.py` — same JSONL schema, same
# `frame_rate_hz = 50`, same string-label convention. Background frames carry
# the reserved class `"none"`.
#
# ### Inputs
# - `data/processed_jsonl/parlaspeech_hr_fp_events.jsonl` — Mirna's annotations.
# - `data/processed_jsonl/parlaspeech_v4_hr_utterance_instance.jsonl` — parent
#   HR v4 utterance JSONL (for `audio_length`, `split`, speaker metadata, and
#   the authoritative `audio_path` to the parent utterance WAV).
#
# ### Output
# - `data/processed_jsonl/parlaspeech_hr_fp_frames.jsonl` — one row per source
#   utterance that carries ≥1 FP event. Labels are TWO 50 Hz sequences:
#   `fp_type` (coarse, 9 classes incl. `"none"`) and `fp_phones` (fine, ~76
#   classes incl. `"none"`).
#
# ### Label convention (two collapsed heads)
# - Background frames = string `"none"`.
# - Events that still carry `labels.fp_type: null` (the pending `?` placeholder)
#   contribute NOTHING — their span stays `"none"`. Small cost (15 of 3 361
#   events), avoids throwing away the whole parent utterance.
# - **type** head — 6 classes incl. background. Mirna's raw combos
#   (`NV` / `VNV` / `NVN`) collapse into `VN` so `VN` reads as "any V/N
#   combo". Final set: `none, V, N, VN, O, F`.
# - **phone** head — 12 classes incl. background. Mirna's raw phones map down
#   to single-char vowels (`a/e/i/o/u/@`), single-char nasals (`n/m`), the pure
#   V+N+ pattern (`VN`, e.g. `@m`, `am`, `on`), or the "other" bucket (`O` —
#   Mirna's own `O` plus everything messy: multi-vowel, N-first, interleaved).
#   `F` stays as its own class.

# %% [markdown]
# ## ▼ USER SETTINGS — edit this cell, then run the rest

# %%
from pathlib import Path

# --- WHERE ------------------------------------------------------------------
EVENTS_JSONL = "data/processed_jsonl/parlaspeech_hr_fp_events.jsonl"
PARENT_JSONL = "data/processed_jsonl/parlaspeech_v4_hr_utterance_instance.jsonl"
OUTPUT_JSONL = "data/processed_jsonl/parlaspeech_hr_fp_frames.jsonl"

# --- FRAME RATE -------------------------------------------------------------
FRAME_RATE_HZ = 50   # hard-locked project-wide; matches chapter 5.

# --- LABELS -----------------------------------------------------------------
BACKGROUND_LABEL = "none"   # frames outside every FP event get this

# Letter sets used by `_collapse_phone`. Vowel / nasal letters that may appear
# in the raw phone codes Mirna writes on the fp-annotation tier.
V_LETTERS = set("aeiou@")
N_LETTERS = set("nm")

# --- DATASET TAG ------------------------------------------------------------
DATASET_TAG = "ParlaSpeech-HR-FP"
LANG        = "hr"

# ----------------------------------------------------------------------------


def _collapse_type(raw: str) -> str:
    """Mirna's 8-cls coarse → 5-cls (incl. background handled by caller):
    V/N/O/F pass through; every mixed combo (VN/NV/VNV/NVN) collapses to VN."""
    if raw in ("V", "N", "O", "F"):
        return raw
    return "VN"


def _collapse_phone(raw: str) -> str:
    """Mirna's ~75-cls fine → 11-cls (incl. background handled by caller):
    - single-char vowels (a/e/i/o/u/@) and nasals (n/m) → themselves;
    - `O`, `F` pass through;
    - multi-char codes matching V+N+ (any vowel letters then any nasal letters,
      both non-empty, no interleaving) → `VN`;
    - everything else (multi-vowel, N-first, interleaved, V-N-V, N-V-N) → `O`.
    """
    if raw in ("O", "F"):
        return raw
    if len(raw) == 1:
        if raw in V_LETTERS:
            return raw
        if raw in N_LETTERS:
            return raw
        return "O"   # unexpected single-char — bucket to O
    i, n = 0, len(raw)
    while i < n and raw[i] in V_LETTERS:
        i += 1
    v_count = i
    while i < n and raw[i] in N_LETTERS:
        i += 1
    if i == n and 0 < v_count < n:
        return "VN"
    return "O"

# %% [markdown]
# ## Imports & helpers

# %%
import json
import sys
from collections import Counter, defaultdict

HERE = Path.cwd()
if HERE.name != "3_annotator":
    cand = HERE / "3_annotator"
    if cand.exists():
        HERE = cand
sys.path.insert(0, str(HERE.parent / "1_data_prep"))

import utils_dataprep as udp

PROJECT_ROOT = udp.PROJECT_ROOT
print(f"PROJECT_ROOT = {PROJECT_ROOT}")


# %% [markdown]
# ## Step 1 — Group events by source utterance
#
# Each event record carries `metadata.source_utterance_id` +
# `metadata.event_start_in_utt_s` / `event_end_in_utt_s`. Group by the parent
# ID; we also keep `labels.fp_type` and `labels.fp_phones` per event.

# %%
events_by_utt: dict[str, list[dict]] = defaultdict(list)
n_events_total = 0
n_events_null  = 0
raw_type_counter:   Counter = Counter()
raw_phone_counter:  Counter = Counter()
coll_type_counter:  Counter = Counter()
coll_phone_counter: Counter = Counter()
for r in udp.iter_jsonl(EVENTS_JSONL):
    md = r.get("metadata", {})
    utt_id = md.get("source_utterance_id")
    if not utt_id:
        continue
    labels = r.get("labels", {})
    raw_type   = labels.get("fp_type")
    raw_phone  = labels.get("fp_phones")
    coll_type  = _collapse_type(raw_type)   if raw_type  is not None else None
    coll_phone = _collapse_phone(raw_phone) if raw_phone is not None else None
    events_by_utt[utt_id].append({
        "start_s":    float(md.get("event_start_in_utt_s", r.get("start_t", 0.0))),
        "end_s":      float(md.get("event_end_in_utt_s",   r.get("end_t",   0.0))),
        "fp_type":    coll_type,
        "fp_phone":   coll_phone,
        "raw_type":   raw_type,
        "raw_phone":  raw_phone,
    })
    n_events_total += 1
    if raw_type is None or raw_phone is None:
        n_events_null += 1
    if raw_type is not None:
        raw_type_counter[raw_type]   += 1
        coll_type_counter[coll_type] += 1
    if raw_phone is not None:
        raw_phone_counter[raw_phone]   += 1
        coll_phone_counter[coll_phone] += 1

print(f"events total       : {n_events_total}")
print(f"events null-label  : {n_events_null}  (pending '?' + missing audio — not painted)")
print(f"source utterances  : {len(events_by_utt)}")

udp.banner("type collapse (event counts)", char="-")
for lab in ("V", "N", "VN", "O", "F"):
    raw_total = sum(c for k, c in raw_type_counter.items()
                    if _collapse_type(k) == lab)
    print(f"   {lab:<4}  {coll_type_counter.get(lab, 0):>5d}   "
          f"(raw types collapsed into this: "
          f"{sorted(k for k in raw_type_counter if _collapse_type(k) == lab)})")

udp.banner("phone collapse (event counts)", char="-")
for lab in ("a", "e", "i", "o", "u", "@", "n", "m", "VN", "O", "F"):
    srcs = sorted(k for k in raw_phone_counter if _collapse_phone(k) == lab)
    print(f"   {lab:<4}  {coll_phone_counter.get(lab, 0):>5d}   from {srcs}")


# %% [markdown]
# ## Step 2 — Join with parent utterance JSONL
#
# The event records flatten the parent's rich metadata (file_id, split,
# speaker_info, audio_path to the parent WAV) — but we re-read the parent
# JSONL anyway because it is the authoritative source of `audio_length`, and
# we want the duration from the parent file, not a stale copy. Iterate once
# and index the subset of parent rows whose `ID` matches a group key.

# %%
needed_ids = set(events_by_utt.keys())
parent_by_id: dict[str, dict] = {}
for r in udp.iter_jsonl(PARENT_JSONL):
    if r["instance_id"] in needed_ids:
        parent_by_id[r["instance_id"]] = r
        if len(parent_by_id) == len(needed_ids):
            break   # every parent found — short-circuit

missing_parents = sorted(needed_ids - parent_by_id.keys())
print(f"parent rows resolved: {len(parent_by_id)} / {len(needed_ids)}")
if missing_parents:
    udp.banner("source_utterance_id not in parent JSONL", char="-")
    for mid in missing_parents[:5]:
        print(f"  {mid}")
    if len(missing_parents) > 5:
        print(f"  ... and {len(missing_parents) - 5} more")


# %% [markdown]
# ## Step 3 — Paint per-utterance frame arrays
#
# For each parent utterance:
#   - `n_frames = round(audio_length * 50)`
#   - initial `fp_type` / `fp_phones` arrays filled with `"none"`
#   - for every event: paint `[round(start_s*50), round(end_s*50))` with the
#     event's class strings. Null-label events are skipped — their frames stay
#     `"none"` (tiny cost, documented above).
#
# Clip frame bounds to `[0, n_frames)` so an event that bumps against the
# utterance edge does not overflow.

# %%
rows: list[dict] = []
dropped_empty = 0
coarse_counter: Counter = Counter()
fine_counter:   Counter = Counter()

for utt_id, events in events_by_utt.items():
    parent = parent_by_id.get(utt_id)
    if parent is None:
        continue

    audio_length = float(parent["metadata"]["audio_length"])
    n_frames = int(round(audio_length * FRAME_RATE_HZ))
    if n_frames <= 0:
        dropped_empty += 1
        continue

    fp_type_seq  = [BACKGROUND_LABEL] * n_frames
    fp_phone_seq = [BACKGROUND_LABEL] * n_frames
    n_painted = 0
    n_null    = 0
    event_spans: list[dict] = []
    for ev in events:
        if ev["fp_type"] is None or ev["fp_phone"] is None:
            n_null += 1
            continue
        s = max(0, int(round(ev["start_s"] * FRAME_RATE_HZ)))
        e = min(n_frames, int(round(ev["end_s"] * FRAME_RATE_HZ)))
        if e <= s:
            continue
        for i in range(s, e):
            fp_type_seq[i]  = ev["fp_type"]
            fp_phone_seq[i] = ev["fp_phone"]
        n_painted += 1
        event_spans.append({
            "start_s":   round(ev["start_s"], 4),
            "end_s":     round(ev["end_s"],   4),
            "fp_type":   ev["fp_type"],
            "fp_phone":  ev["fp_phone"],
            "raw_type":  ev["raw_type"],
            "raw_phone": ev["raw_phone"],
        })

    coarse_counter.update(fp_type_seq)
    fine_counter.update(fp_phone_seq)

    parent_md = parent.get("metadata", {}) or {}
    row = {
        "instance_id":   utt_id,
        "dataset":       DATASET_TAG,
        "file_id":       parent.get("file_id", ""),
        "audio_path":    parent["audio_path"],
        "speaker":       parent.get("speaker", ""),
        "split":         parent.get("split", "train"),
        "start_t":       0.0,
        "end_t":         round(audio_length, 3),
        "frame_rate_hz": FRAME_RATE_HZ,
        "labels": {
            "fp_type":  fp_type_seq,
            "fp_phone": fp_phone_seq,
        },
        "metadata": {
            "audio_length":     round(audio_length, 3),
            "lang":             LANG,
            "source_utterance_id": utt_id,
            "n_events":         n_painted,
            "n_null_events":    n_null,
            "event_spans":      event_spans,
            "speaker_info":     parent_md.get("speaker_info", {}),
        },
    }
    rows.append(row)

print(f"rows emitted          : {len(rows)}")
print(f"dropped (zero-frame)  : {dropped_empty}")

# Split tally
split_counts = Counter(r["split"] for r in rows)
print(f"split counts          : {dict(split_counts)}")

# Frame-level class distribution (top for each head)
print(f"\nfp_type frame counts  (incl. background):")
for lab, n in coarse_counter.most_common():
    print(f"   {str(lab):<10}  {n:>12d}")
print(f"\nfp_phone frame counts (incl. background):")
for lab, n in fine_counter.most_common():
    print(f"   {str(lab):<10}  {n:>12d}")
print(f"fp_phone distinct classes (incl. background): {len(fine_counter)}")


# %% [markdown]
# ## Step 4 — Write JSONL + sanity-check
#
# `validate_jsonl` is the generic instance validator. It walks each record
# through `validate_instance` which (as of 2026-12) permits dict-of-lists
# labels and checks the frame-rate invariant when `frame_rate_hz` is set.

# %%
n_written = udp.write_jsonl(rows, OUTPUT_JSONL)
print(f"wrote {n_written} rows → {OUTPUT_JSONL}")

reread = udp.read_jsonl(OUTPUT_JSONL)
n_tot, n_valid, errs = udp.validate_jsonl(reread)
tag = "OK" if not errs else "WARN"
print(f"[{tag}] validated: {n_valid}/{n_tot}")
for e in errs[:5]:
    print(f"   {e}")

if reread:
    udp.banner("first record (summary)", char="-")
    r = reread[0]
    summary = {
        "instance_id": r["instance_id"],
        "split":       r["split"],
        "audio_path":  r["audio_path"],
        "audio_length": r["metadata"]["audio_length"],
        "frame_rate_hz": r["frame_rate_hz"],
        "n_events":    r["metadata"]["n_events"],
        "n_frames":    len(r["labels"]["fp_type"]),
        "fp_type_unique":  sorted(set(r["labels"]["fp_type"])),
        "fp_phone_unique": sorted(set(r["labels"]["fp_phone"])),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))


# %% [markdown]
# ## Next
#
# - Register two ch5 frame targets off this JSONL in
#   `5_frame_models/utils_frame_train.py`:
#     - `parlaspeech_hr_fp_type_frames`  (label_key=`fp_type`,  6-cls incl. `"none"`)
#     - `parlaspeech_hr_fp_phone_frames` (label_key=`fp_phone`, 12-cls incl. `"none"`)
# - Two task-list prep files (one per head, so both run in parallel on
#   separate GPUs): `5_frame_models/task_list_fp_type_prep.json` +
#   `.../task_list_fp_phone_prep.json`.
