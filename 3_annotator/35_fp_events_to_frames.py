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
# ### Label convention
# - Background frames = string `"none"`.
# - FP event frames take the event's `labels.fp_type` / `labels.fp_phones`.
# - Events that still carry `labels.fp_type: null` (the pending `?` placeholder)
#   contribute NOTHING — their span stays `"none"`. This is a small mislabel
#   cost (15 of 3 361 events) that keeps the dataset usable instead of dropping
#   the whole parent utterance.
# - The TARGETS preset in `5_frame_models/utils_frame_train.py` declares the
#   fp_type `label_order` statically (`["none","V","N","VN","NV","VNV","NVN",
#   "O","F"]`) and leaves fp_phones `label_order=None` so the ch5 engine builds
#   it from the data union at load time.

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

# --- DATASET TAG ------------------------------------------------------------
DATASET_TAG = "ParlaSpeech-HR-FP"
LANG        = "hr"

# ----------------------------------------------------------------------------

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
for r in udp.iter_jsonl(EVENTS_JSONL):
    md = r.get("metadata", {})
    utt_id = md.get("source_utterance_id")
    if not utt_id:
        continue
    labels = r.get("labels", {})
    fp_type   = labels.get("fp_type")
    fp_phones = labels.get("fp_phones")
    events_by_utt[utt_id].append({
        "start_s":   float(md.get("event_start_in_utt_s", r.get("start_t", 0.0))),
        "end_s":     float(md.get("event_end_in_utt_s",   r.get("end_t",   0.0))),
        "fp_type":   fp_type,
        "fp_phones": fp_phones,
    })
    n_events_total += 1
    if fp_type is None or fp_phones is None:
        n_events_null += 1

print(f"events total       : {n_events_total}")
print(f"events null-label  : {n_events_null}  (pending '?' + missing audio — not painted)")
print(f"source utterances  : {len(events_by_utt)}")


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

    fp_type_seq   = [BACKGROUND_LABEL] * n_frames
    fp_phones_seq = [BACKGROUND_LABEL] * n_frames
    n_painted = 0
    n_null    = 0
    event_spans: list[dict] = []
    for ev in events:
        if ev["fp_type"] is None or ev["fp_phones"] is None:
            n_null += 1
            continue
        s = max(0, int(round(ev["start_s"] * FRAME_RATE_HZ)))
        e = min(n_frames, int(round(ev["end_s"] * FRAME_RATE_HZ)))
        if e <= s:
            continue
        for i in range(s, e):
            fp_type_seq[i]   = ev["fp_type"]
            fp_phones_seq[i] = ev["fp_phones"]
        n_painted += 1
        event_spans.append({
            "start_s":   round(ev["start_s"], 4),
            "end_s":     round(ev["end_s"],   4),
            "fp_type":   ev["fp_type"],
            "fp_phones": ev["fp_phones"],
        })

    coarse_counter.update(fp_type_seq)
    fine_counter.update(fp_phones_seq)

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
            "fp_type":   fp_type_seq,
            "fp_phones": fp_phones_seq,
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
print(f"\nfp_phones frame counts — top 15:")
for lab, n in fine_counter.most_common(15):
    print(f"   {str(lab):<10}  {n:>12d}")
print(f"fp_phones distinct classes (incl. background): {len(fine_counter)}")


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
        "fp_type_unique":   sorted(set(r["labels"]["fp_type"])),
        "fp_phones_unique": sorted(set(r["labels"]["fp_phones"])),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))


# %% [markdown]
# ## Next
#
# - Register two ch5 frame targets off this JSONL in
#   `5_frame_models/utils_frame_train.py`:
#     - `parlaspeech_hr_fp_type_frames`   (label_key=`fp_type`,   9-cls incl. `"none"`)
#     - `parlaspeech_hr_fp_phones_frames` (label_key=`fp_phones`, ~76-cls built from data)
# - Build `5_frame_models/task_list.json` around classla fp warm-start +
#   w2v-bert-2 (± xls-r), mirroring the `fp_hr_classla_fp_lr1e5` entries from
#   `task_list_REF-2026-11-04.json`.
