# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # 31b — Mint FP Annotation Set (multi-lang)
#
# Build a **balanced, numbered annotation pack** of filled-pause utterances for a
# human annotator. TextGrids are minted directly from the ParlaSpeech v4 JSONL —
# no pre-existing per-layer `.TextGrid` files required.
#
# Supports any ParlaSpeech-v4 language (hr / rs / cz / pl / si). Default: **SI**.
#
# 1. Stream the master **JSONL**, keep utterances with at least `REQUIRE_MIN_FP`
#    filled-pause events (+ optional duration filters);
# 2. **Balance** to a fixed per-gender quota (default 500 M / 500 F = **1 000 total**),
#    spreading across as many distinct `Speaker_ID`s as possible (wide before deep).
#    Within each speaker, clips are ordered by FP count descending so the first
#    picks have the most pauses (more FPs preferred);
# 3. **Number** the selected clips `0000…N-1`, interleaving genders so the set is
#    order-blind, and split them into **`batch_00 … batch_09`** folders of
#    `PER_FOLDER` (100) clips each;
# 4. **Mint** each clip's merged TextGrid directly from the JSONL timing fields
#    (Words + FilledPauses + blank `fp-annotation` tier + instructions tier)
#    and copy its **`.wav`** (converted from processed audio, resampled) beside it;
# 5. Write a top-level **`_README.txt`** and **`_manifest.tsv` / `.jsonl`** that
#    map every index back to speaker / gender / FP count — the ground-truth key.
#
# Output layout (gender is **not** in the filename — only in the manifest):
# ```
# OUT_DIR/
#   _README.txt   _manifest.tsv   _manifest.jsonl
#   batch_00/
#     0000_<stem>_fp3.merged.TextGrid  + 0000_<stem>_fp3.wav
#     0001_<stem>_fp1.merged.TextGrid  + 0001_<stem>_fp1.wav
#   batch_01/  …
# ```
#
# **`DRY_RUN = True` by default**: does the whole scan / balance / numbering,
# checks that every selected clip has audio on disk, and writes the manifest of
# *what it would mint* — but skips the expensive TG building / wav converting.
# Eyeball the plan, then set `DRY_RUN = False` to actually mint.

# %% [markdown]
# ## ▼ USER SETTINGS — edit this cell, then run the rest

# %%
import os
from pathlib import Path

# --- LANGUAGE SELECTION -------------------------------------------------------
# Valid codes:  hr  rs  cz  pl  si   (si = Slovenian, default)
# Override at runtime:  export TARGET_LANG=hr   (or set it here)
TARGET_LANG = os.environ.get("TARGET_LANG", "si").lower()
assert TARGET_LANG in {"hr", "rs", "cz", "pl", "si"}, \
    f"Unknown TARGET_LANG {TARGET_LANG!r}. Valid: hr rs cz pl si"

_SSP_DATA    = Path(os.environ.get(
    "SSP_DATA_ROOT",
    "/cache/ivanp/projects/slavic-speech-pipeline/data"))
_LANG_UPPER  = TARGET_LANG.upper()
_DATASET     = f"ParlaSpeech-{_LANG_UPPER}-v4"
_JSONL_INNER = f"ParlaSpeech-{_LANG_UPPER}.v4.0"

# --- WHERE (defaults derived from TARGET_LANG; override with env vars) ---------------
# Master JSONL: filled-pause + speaker info read from here (two passes).
JSONL_PATH = Path(os.environ.get(
    "JSONL_PATH",
    str(_SSP_DATA / f"unpacked/{_DATASET}/{_JSONL_INNER}/{_JSONL_INNER}.jsonl")))

# Processed audio root: {AUDIO_DIR}/{bucket}/{stem}.wav (or .flac).
# Buckets = first path component of the JSONL 'audio' field (hash for HR/RS,
# session-prefix for CZ/PL/SI). Produced by 11c_prep_parlaspeech.py.
AUDIO_DIR = Path(os.environ.get(
    "AUDIO_DIR",
    str(_SSP_DATA / f"processed_audio/{_DATASET}")))

# Where the numbered annotation pack is written.
OUT_DIR = Path(os.environ.get("OUT_DIR", f"fp_annotation_set_{TARGET_LANG}"))

AUDIO_SRC_EXTS   = [".wav", ".flac"]   # looked for in this order
TARGET_SR        = 16000
COPY_AUDIO       = True
OUTPUT_AUDIO_EXT = ".wav"

# --- SELECTION ----------------------------------------------------------------
REQUIRE_MIN_FP = 1        # keep only utterances with >= this many FP events
MIN_DURATION_S = None     # drop clips shorter than this (seconds); None = off
MAX_DURATION_S = None     # drop clips longer  than this (seconds); None = off

# --- BALANCE ------------------------------------------------------------------
#   500 M + 500 F = 1 000 clips total; 10 batches of 100.
GENDER_QUOTAS    = {"M": 500, "F": 500}
MAX_PER_SPEAKER  = 5      # ideal ceiling per speaker (soft; relaxes to hit quota)
SPEAKER_ID_FIELD = "Speaker_ID"
GENDER_FIELD     = "Speaker_gender"
GENDER_MAP = {            # normalise raw values -> quota keys
    "m": "M", "male": "M", "muski": "M", "muški": "M", "moški": "M",
    "f": "F", "female": "F", "z": "F", "zenski": "F", "ženski": "F", "ženska": "F",
}
SEED           = 42
PREFER_MORE_FP = True     # sort each speaker's clips by fp_count desc before selection

# --- NUMBERING & FOLDERING ---------------------------------------------------
PER_FOLDER         = 100   # clips per batch folder  (1 000 / 100 = 10 folders)
FOLDER_PREFIX      = "batch_"
FOLDER_WIDTH       = 2     # batch_00 … batch_09
INDEX_WIDTH        = 4     # 0000 … 0999
INTERLEAVE_GENDERS = True  # alternate M/F in the numbering so the set is order-blind

# --- TEXTGRID TIER SETTINGS --------------------------------------------------
#   TextGrids are built directly from the JSONL timing fields — no pre-existing
#   per-layer .TextGrid files are needed.
#
#   Tier order in the output:
#     1. Words          (word-level intervals from JSONL 'words' / 'words_align')
#     2. FilledPauses   (from JSONL 'filled_pauses')
#     3. fp-annotation  (blank mimic of FilledPauses — the annotator fills this)
#     4. instructions   (label legend, spans the whole utterance)

ADD_MIMIC_TIER        = True
MIMIC_NEW_TIER        = "fp-annotation"
ANNOT_PRE_LABEL       = "?"

ADD_INSTRUCTION_TIER  = True
INSTRUCTION_TIER_NAME = "instructions"
INSTRUCTION_TEXT      = "Valid labels: Vocal(aeiou@), Nasal(nm), V+N, Other(O), FalsePositive(F)"

# --- README handed to the annotator (top of OUT_DIR) -------------------------
WRITE_README = True
README_TEXT = """FILLED-PAUSE ANNOTATION SET
===========================

Each numbered item is one utterance: a merged .TextGrid + its .wav, side by side.
Open the .TextGrid in Praat with its matching .wav.

Folders
  batch_00, batch_01, … each hold {per_folder} items. Work through one folder at a
  time — they are independent bites.

File names
  <index>_<clip-id>_fp<N>.merged.TextGrid   (+ the same name with .wav)
  - <index>  : global running number, 0000 upward (unique across the whole set)
  - <clip-id>: source clip id (audio stem) — do not edit
  - fp<N>    : how many filled-pause events this clip contains

Tiers (top to bottom)
  - Words                               — word-level alignment (reference only)
  - FilledPauses                        — automatically detected pauses
  - {mimic_tier}                        — YOUR tier. Every '{pre_label}' marks a
                                          detected pause; replace it with a label.
  - {instr_tier}                        — the label legend, for glance-down

Labels
  {instr_text}

The _manifest.tsv maps every <index> back to speaker, gender, duration and FP
count. Please do not rename or move files — the index is how everything is tracked.
"""

# --- RUN OPTIONS -------------------------------------------------------------
DRY_RUN = False   # True = plan only (no TG build / wav copy); flip to False to mint
# ----------------------------------------------------------------------------

# %% [markdown]
# ## Imports & helpers

# %%
import csv
import json
import random
import itertools
from collections import defaultdict, Counter

import pandas as pd
from praatio import textgrid as tgio
from praatio.utilities.constants import Interval, INTERVAL_TIER


# ---- TG save ----------------------------------------------------------------
def save_tg(tg, path):
    tg.save(str(path), format="long_textgrid", includeBlankSpaces=True,
            reportingMode="silence")


# ---- Misc helpers -----------------------------------------------------------
def norm(tok):
    return (tok or "").strip().lower()


def make_mimic_tier(src, new_name, pre_label):
    """Copy a tier's interval structure; pre-mark non-empty intervals."""
    if src.tierType == INTERVAL_TIER:
        entries = [Interval(e.start, e.end,
                            pre_label if (e.label or "").strip() else "")
                   for e in src.entries]
        return tgio.IntervalTier(new_name, entries, src.minTimestamp, src.maxTimestamp)
    entries = [Interval(e.start, e.end, pre_label if (e.label or "").strip() else "")
               for e in src.entries]
    return tgio.IntervalTier(new_name, entries, src.minTimestamp, src.maxTimestamp)


def make_instruction_tier(name, text, t0, t1):
    return tgio.IntervalTier(name, [Interval(t0, t1, text)], t0, t1)


# ---- Audio helpers ----------------------------------------------------------
_RESAMPLER_NOTE = {"printed": False}


def _resample(data, sr, target_sr):
    if not target_sr or sr == target_sr:
        return data, sr
    try:
        import soxr
        return soxr.resample(data, sr, target_sr), target_sr
    except Exception:
        pass
    try:
        from math import gcd
        from scipy.signal import resample_poly
        g = gcd(int(sr), int(target_sr))
        return resample_poly(data, target_sr // g, sr // g, axis=0), target_sr
    except Exception:
        pass
    if not _RESAMPLER_NOTE["printed"]:
        print("  ! no resampler (soxr/scipy) found — keeping source sample rate")
        _RESAMPLER_NOTE["printed"] = True
    return data, sr


def make_wav(src, dst, target_sr):
    """Read src (flac/wav), optionally resample, write 16-bit PCM wav to dst."""
    import soundfile as sf
    data, sr = sf.read(src)
    data, sr = _resample(data, sr, target_sr)
    sf.write(dst, data, sr, subtype="PCM_16")
    return sr


# ---- Audio path helpers — processed_audio bucket layout ---------------------
def _audio_bucket(audio_rel):
    """Subfolder (bucket) for a clip in the processed_audio directory.

    HR/RS: audio_rel = '<hash>/<hash>_<times>.flac'       -> bucket = <hash>
    SI/CZ/PL: audio_rel = 'audio/<session>_<times>.flac'  -> bucket = <session-prefix>
    """
    if not audio_rel:
        return "misc"
    p = Path(audio_rel)
    stem = p.stem
    parts = p.parts
    if parts and parts[0] not in ("", "audio"):
        return parts[0]
    return stem.rsplit("_", 1)[0] if "_" in stem else (stem[:2] if len(stem) >= 2 else "misc")


def find_audio_processed(audio_dir, audio_rel):
    """Locate clip in {audio_dir}/{bucket}/{stem}.ext (processed_audio layout)."""
    if not audio_rel:
        return None
    stem = Path(audio_rel).stem
    bucket = _audio_bucket(audio_rel)
    for ext in AUDIO_SRC_EXTS:
        cand = Path(audio_dir) / bucket / (stem + ext)
        if cand.exists():
            return str(cand)
    return None


# ---- TextGrid builder from JSONL entry --------------------------------------
def _build_intervals(items, t0, t1):
    """Fill gaps in a list of (time_s, time_e, label) with empty intervals.

    items must already be sorted by time_s. Overlapping or zero-duration items
    are silently skipped.
    """
    items = sorted(items, key=lambda x: x[0])
    out = []
    prev = t0
    for ts, te, label in items:
        ts = max(float(ts), prev)
        te = float(te)
        if ts > prev + 1e-6:
            out.append(Interval(round(prev, 6), round(ts, 6), ""))
        if te > ts + 1e-9:
            out.append(Interval(round(ts, 6), round(te, 6), label))
            prev = te
    if prev < t1 - 1e-6:
        out.append(Interval(round(prev, 6), round(t1, 6), ""))
    return out


def mint_tg_from_entry(tg_data):
    """Build a merged TextGrid from one clip's tg_data dict.

    tg_data keys: duration, words_align, words, filled_pauses, text, audio_start

    Tier order: Words -> FilledPauses -> fp-annotation (mimic) -> instructions.
    Returns (Textgrid, [warning_strings]).
    """
    duration = float(tg_data.get("duration") or 0)
    t0, t1 = 0.0, duration
    utt_text = tg_data.get("text") or ""
    audio_start = float(tg_data.get("audio_start") or 0)
    warns = []

    merged = tgio.Textgrid(minTimestamp=t0, maxTimestamp=t1)

    # --- Words tier ----------------------------------------------------------
    # Try words_align first (HR/RS: has 'text', 'time_s', 'time_e').
    # Fall back to words with char_s/char_e offsets into utt_text (SI/CZ/PL).
    words_align = None #tg_data.get("words_align")
    # TODO purge out words_align or wait for the new MFA alignemnt (will take months)
    words_raw   = tg_data.get("words") or []

    if words_align:
        word_items = [(float(w.get("time_s") or 0),
                       float(w.get("time_e") or 0),
                       (w.get("text") or "").strip())
                      for w in words_align]
    elif words_raw:
        def _word_text(w):
            cs, ce = w.get("char_s"), w.get("char_e")
            return utt_text[cs:ce].strip() if cs is not None and ce is not None else ""
        word_items = [(float(w.get("time_s") or 0),
                       float(w.get("time_e") or 0),
                       _word_text(w))
                      for w in words_raw]
    else:
        word_items = []

    if word_items:
        # Detect absolute times: last word end >> duration (absolute - audio_start would fit).
        last_te = word_items[-1][1] if word_items else 0
        if last_te > t1 * 1.1 + 1.0 and audio_start > 0:
            word_items = [(ts - audio_start, te - audio_start, lab)
                          for ts, te, lab in word_items]
        try:
            merged.addTier(tgio.IntervalTier(
                "Words", _build_intervals(word_items, t0, t1), t0, t1))
        except Exception as ex:
            warns.append(f"Words tier: {ex}")

    # --- FilledPauses tier ---------------------------------------------------
    fps = tg_data.get("filled_pauses") or []
    fp_items = [(float(fp.get("time_s") or 0),
                 float(fp.get("time_e") or 0),
                 fp.get("label") or "FP")
                for fp in fps]
    if fp_items:
        try:
            fp_tier = tgio.IntervalTier(
                "FilledPauses", _build_intervals(fp_items, t0, t1), t0, t1)
            merged.addTier(fp_tier)
            if ADD_MIMIC_TIER:
                merged.addTier(make_mimic_tier(fp_tier, MIMIC_NEW_TIER, ANNOT_PRE_LABEL))
        except Exception as ex:
            warns.append(f"FilledPauses tier: {ex}")
    else:
        warns.append("no filled_pauses in entry")

    if ADD_INSTRUCTION_TIER:
        merged.addTier(make_instruction_tier(INSTRUCTION_TIER_NAME, INSTRUCTION_TEXT, t0, t1))

    return merged, warns


# ---- Selection helpers -------------------------------------------------------
def gender_of(info):
    return GENDER_MAP.get(norm(info.get(GENDER_FIELD)))


def speaker_of(info):
    return (info.get(SPEAKER_ID_FIELD) or info.get("Speaker_name") or "UNKNOWN")


MANIFEST_COLUMNS = [
    "annot_index", "batch_folder", "output_stem",
    "base", "utterance_id", "duration_s", "fp_count",
    "speaker_id", "speaker_name", "speaker_gender", "speaker_party", "party_status",
    "sentiment_3", "sentiment_6",
    "merged_tg", "audio_copied", "audio_src", "audio_rel", "minted", "text",
]


def find_eligibles(jsonl_path):
    """Stream JSONL once; return (pool, stats). Minimal per-entry data stored
    (no word/FP timing — that is loaded in a second pass for selected clips only)."""
    pool, stats = [], Counter()
    with open(jsonl_path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            stats["lines"] += 1
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                stats["bad_json"] += 1
                continue

            fps = entry.get("filled_pauses") or []
            if len(fps) < REQUIRE_MIN_FP:
                continue
            stats["has_min_fp"] += 1

            dur = entry.get("audio_length")
            try:
                dur_f = float(dur)
            except (TypeError, ValueError):
                dur_f = None
            if dur_f is not None:
                if MIN_DURATION_S is not None and dur_f < MIN_DURATION_S:
                    stats["skipped_short"] += 1
                    continue
                if MAX_DURATION_S is not None and dur_f > MAX_DURATION_S:
                    stats["skipped_long"] += 1
                    continue

            info = entry.get("speaker_info") or {}
            gender = gender_of(info)
            if gender not in GENDER_QUOTAS:
                stats["skipped_gender_unknown_or_offquota"] += 1
                continue
            spk = speaker_of(info)
            if not info.get(SPEAKER_ID_FIELD):
                stats["no_speaker_id_fell_back"] += 1

            audio_rel = entry.get("audio", "")
            stem = Path(audio_rel).stem if audio_rel else entry.get("id", "unknown")

            sent = entry.get("sentiment") or {}
            pool.append({
                "base": stem,
                "audio_rel": audio_rel,
                "gender": gender,
                "speaker": spk,
                "fp_count": len(fps),
                "row": {
                    "base": stem, "utterance_id": entry.get("id", ""),
                    "duration_s": dur_f if dur_f is not None else "",
                    "fp_count": len(fps),
                    "speaker_id": info.get(SPEAKER_ID_FIELD, ""),
                    "speaker_name": info.get("Speaker_name", ""),
                    "speaker_gender": gender,
                    "speaker_party": info.get("Speaker_party", ""),
                    "party_status": info.get("Party_status", ""),
                    "sentiment_3": sent.get("ParlaSent_3", ""),
                    "sentiment_6": sent.get("ParlaSent_6", ""),
                    "merged_tg": "", "audio_copied": "",
                    "audio_src": "", "audio_rel": audio_rel,
                    "minted": False, "text": entry.get("text", ""),
                },
            })
            stats["eligible"] += 1
            stats[f"eligible::{gender}"] += 1
    return pool, stats


def select_balanced(pool, quotas, ideal_max_per_speaker, seed, prefer_more_fp):
    """Per-gender round-robin over shuffled speakers (wide before deep).

    If prefer_more_fp=True, clips within each speaker are sorted by fp_count
    descending so the first picks carry the most pauses. Speaker order is still
    randomised (via seed) for variety. The cap is only an ideal — deeper passes
    run until the quota is met or the pool is exhausted.
    """
    rng = random.Random(seed)
    per_gender, report = {}, {}
    for g, quota in quotas.items():
        by_spk = defaultdict(list)
        for u in pool:
            if u["gender"] == g:
                by_spk[u["speaker"]].append(u)
        speakers = list(by_spk)
        rng.shuffle(speakers)
        for s in speakers:
            if prefer_more_fp:
                by_spk[s].sort(key=lambda x: x["fp_count"], reverse=True)
            else:
                rng.shuffle(by_spk[s])

        chosen, taken = [], Counter()
        level = 0
        while len(chosen) < quota:
            level += 1
            progressed = False
            for s in speakers:
                if len(chosen) >= quota:
                    break
                if taken[s] < level and taken[s] < len(by_spk[s]):
                    chosen.append(by_spk[s][taken[s]])
                    taken[s] += 1
                    progressed = True
            if not progressed:
                break

        per_gender[g] = chosen
        counts = [c for c in taken.values() if c > 0]
        report[g] = {
            "eligible": sum(len(v) for v in by_spk.values()),
            "speakers_in_pool": len(speakers),
            "selected": len(chosen), "quota": quota,
            "quota_met": len(chosen) >= quota,
            "speakers_used": len(counts),
            "max_per_speaker": max(counts) if counts else 0,
            "median_per_speaker": float(pd.Series(counts).median()) if counts else 0.0,
            "over_ideal_speakers": sum(1 for c in counts if c > ideal_max_per_speaker),
        }
    return per_gender, report


def order_and_number(per_gender, interleave, per_folder, folder_prefix,
                     folder_width, index_width):
    """Flatten per-gender lists into one numbered, foldered sequence."""
    if interleave:
        lists = [per_gender[g] for g in per_gender]
        ordered = [x for x in itertools.chain.from_iterable(itertools.zip_longest(*lists))
                   if x is not None]
    else:
        ordered = [x for g in per_gender for x in per_gender[g]]
    for i, u in enumerate(ordered):
        u["annot_index"] = i
        u["batch_folder"] = f"{folder_prefix}{i // per_folder:0{folder_width}d}"
        u["output_stem"] = f"{i:0{index_width}d}_{u['base']}_fp{u['fp_count']}"
    return ordered


def load_tg_data(jsonl_path, selected):
    """Second JSONL pass: load timing data for selected clips only.

    Keys on tg_data: duration, words_align, words, filled_pauses, text, audio_start.
    Looked up by the JSONL 'audio' field (audio_rel), which is unique per clip.
    """
    needed = {u["audio_rel"]: u for u in selected if u.get("audio_rel")}
    if not needed:
        return
    found = 0
    with open(jsonl_path, "r", encoding="utf-8") as fh:
        for line in fh:
            if not needed:
                break
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            key = entry.get("audio", "")
            if key in needed:
                u = needed.pop(key)
                u["tg_data"] = {
                    "duration":      float(entry.get("audio_length") or 0),
                    "audio_start":   float(entry.get("audio_start") or 0),
                    "words_align":   entry.get("words_align"),
                    "words":         entry.get("words") or [],
                    "filled_pauses": entry.get("filled_pauses") or [],
                    "text":          entry.get("text", ""),
                }
                found += 1
    if needed:
        print(f"  ! {len(needed)} selected clip(s) not found in second JSONL pass: "
              f"{list(needed)[:3]}")
    print(f"  tg_data loaded for {found}/{len(selected)} selected clips")


# %% [markdown]
# ## Step A — Scan the JSONL, balance, number
#
# Two passes over the JSONL:
# 1. Eligibility scan + balance (all utterances with >= REQUIRE_MIN_FP FPs and
#    known gender). Within each speaker, clips are ordered by FP count descending
#    so the first picks carry the most filled pauses.
# 2. Load word/FP timing data for the 1 000 selected clips only (memory-efficient).

# %%
if not JSONL_PATH.exists():
    print(f"!! JSONL not found: {JSONL_PATH}\n   Set JSONL_PATH env var or check TARGET_LANG setting.")
    POOL, POOL_STATS, SELECTED, BAL_REPORT = [], Counter(), [], {}
else:
    print(f"Pass 1 — scanning {JSONL_PATH} …")
    POOL, POOL_STATS = find_eligibles(JSONL_PATH)
    print(f"  lines scanned           : {POOL_STATS['lines']:,}")
    print(f"  >= {REQUIRE_MIN_FP} filled pause(s)    : {POOL_STATS['has_min_fp']:,}")
    if POOL_STATS.get("skipped_short") or POOL_STATS.get("skipped_long"):
        print(f"  duration-filtered       : {POOL_STATS.get('skipped_short', 0):,} short, "
              f"{POOL_STATS.get('skipped_long', 0):,} long")
    if POOL_STATS.get("skipped_gender_unknown_or_offquota"):
        print(f"  gender unknown/off-quota: {POOL_STATS['skipped_gender_unknown_or_offquota']:,}")
    if POOL_STATS.get("no_speaker_id_fell_back"):
        print(f"  ! {POOL_STATS['no_speaker_id_fell_back']:,} had no {SPEAKER_ID_FIELD}; "
              f"fell back to Speaker_name")
    print(f"  eligible pool           : {POOL_STATS['eligible']:,}  "
          + "  ".join(f"{g}={POOL_STATS.get(f'eligible::{g}', 0):,}" for g in GENDER_QUOTAS))

    PER_GENDER, BAL_REPORT = select_balanced(
        POOL, GENDER_QUOTAS, MAX_PER_SPEAKER, SEED, PREFER_MORE_FP)
    SELECTED = order_and_number(PER_GENDER, INTERLEAVE_GENDERS, PER_FOLDER,
                                FOLDER_PREFIX, FOLDER_WIDTH, INDEX_WIDTH)

    print("\n  balance report:")
    for g, r in BAL_REPORT.items():
        flag = "" if r["quota_met"] else "  << QUOTA NOT MET (pool too small)"
        print(f"    {g}: {r['selected']:,}/{r['quota']:,} from {r['speakers_used']:,} speakers"
              f"  (max {r['max_per_speaker']}/speaker, median {r['median_per_speaker']:g}, "
              f"{r['over_ideal_speakers']} over ideal {MAX_PER_SPEAKER}){flag}")
    n_batches = (len(SELECTED) + PER_FOLDER - 1) // PER_FOLDER
    print(f"\n  total selected: {len(SELECTED):,}  ->  {n_batches} batch folder(s) of up to {PER_FOLDER}")

    if SELECTED:
        fp_counts = [u["fp_count"] for u in SELECTED]
        print(f"  FP count — min: {min(fp_counts)}  median: {pd.Series(fp_counts).median():.1f}"
              f"  max: {max(fp_counts)}")
        print(f"  first: {SELECTED[0]['batch_folder']}/{SELECTED[0]['output_stem']}")
        print(f"  last : {SELECTED[-1]['batch_folder']}/{SELECTED[-1]['output_stem']}")

        print(f"\nPass 2 — loading TG data for {len(SELECTED)} selected clips …")
        load_tg_data(JSONL_PATH, SELECTED)

# %% [markdown]
# ## Step B — Preview: mint one TextGrid from JSONL data
#
# Finds the first selected clip that has tg_data loaded and mints its TextGrid
# in memory, printing the tier structure so you can verify the recipe.

# %%
preview = next((u for u in SELECTED if u.get("tg_data")), None)
if preview is None:
    print("!! No selected clip has tg_data. Check JSONL_PATH and re-run Step A.")
else:
    try:
        merged, warns = mint_tg_from_entry(preview["tg_data"])
    except Exception as ex:
        merged, warns = None, [f"mint failed: {ex}"]
    if merged is None:
        print(f"Preview {preview['base']} failed: {warns}")
    else:
        print(f"Preview clip : {preview['batch_folder']}/{preview['output_stem']}")
        print(f"Speaker/gender: {preview['speaker']} / {preview['gender']}"
              f"  (fp_count={preview['fp_count']}, dur={preview['tg_data']['duration']:.2f}s)")
        print("Output tiers (in order):")
        for i, name in enumerate(merged.tierNames, 1):
            t = merged.getTier(name)
            print(f"  {i}. {name}  [{t.tierType}, {len(t.entries)} interval(s)]")
        if ADD_MIMIC_TIER and MIMIC_NEW_TIER in merged.tierNames:
            ann = merged.getTier(MIMIC_NEW_TIER)
            pre = sum(1 for e in ann.entries if (e.label or "").strip())
            print(f"\n  '{MIMIC_NEW_TIER}': {pre} interval(s) pre-marked '{ANNOT_PRE_LABEL}'")
        if warns:
            print("  warnings:", warns)

# %% [markdown]
# ## Step C — Mint into numbered batch folders (+ copy wav)
#
# **`DRY_RUN = True`** plans only: checks each selected clip's audio on disk,
# computes destination paths, and writes the manifest of what it *would* mint —
# but does not build TextGrids or copy audio. Set `DRY_RUN = False` to write.
# Re-running is idempotent (existing files are kept).

# %%
OUT_DIR.mkdir(parents=True, exist_ok=True)
print(("DRY RUN — planning only, no files minted. "
       "Set DRY_RUN=False to write.") if DRY_RUN else "MINTING for real.")
if COPY_AUDIO:
    print(f"Audio dir  : {AUDIO_DIR}")
    print(f"Audio exts : {AUDIO_SRC_EXTS}")

tally = Counter()
warn_summary = defaultdict(list)
sample_paths = []

for u in SELECTED:
    audio_src = find_audio_processed(AUDIO_DIR, u["audio_rel"]) if COPY_AUDIO else None
    tg_data   = u.get("tg_data")
    bdir      = OUT_DIR / u["batch_folder"]
    tg_path   = bdir / f"{u['output_stem']}.merged.TextGrid"
    wav_path  = bdir / f"{u['output_stem']}{OUTPUT_AUDIO_EXT}"

    row = u["row"]
    row["annot_index"]  = u["annot_index"]
    row["batch_folder"] = u["batch_folder"]
    row["output_stem"]  = u["output_stem"]
    row["audio_src"]    = audio_src or ""
    row["merged_tg"]    = str(tg_path)
    row["audio_copied"] = wav_path.name if audio_src else ""
    row["minted"]       = False

    if tg_data is None:
        tally["missing_tg_data"] += 1
        warn_summary["missing_tg_data"].append(u["base"])
        continue

    tally["tg_data_ok"] += 1
    tally["audio_found" if audio_src else "audio_missing"] += 1
    if len(sample_paths) < 5:
        sample_paths.append(f"{u['batch_folder']}/{u['output_stem']}"
                            + ("  (+wav)" if audio_src else "  (NO AUDIO)"))

    if DRY_RUN:
        tally["would_mint"] += 1
        continue

    try:
        merged, warns = mint_tg_from_entry(tg_data)
    except Exception as ex:
        warn_summary["mint_error"].append(f"{u['base']}: {ex}")
        continue
    for w in warns:
        warn_summary[w.split(":")[0]].append(u["base"])

    bdir.mkdir(parents=True, exist_ok=True)
    if not tg_path.exists():
        save_tg(merged, tg_path)
    if audio_src:
        try:
            if not wav_path.exists():
                make_wav(audio_src, wav_path, TARGET_SR)
        except Exception as ex:
            warn_summary["audio_convert_error"].append(f"{u['base']}: {ex}")
            row["audio_copied"] = ""
    row["minted"] = True
    tally["minted"] += 1

print(f"\nTG data OK   : {tally['tg_data_ok']:,}    missing: {tally['missing_tg_data']:,}")
if COPY_AUDIO:
    print(f"Audio found  : {tally['audio_found']:,}    missing: {tally['audio_missing']:,}"
          + ("  (none matched — check AUDIO_DIR / audio bucket layout)"
             if tally["audio_found"] == 0 else ""))
if DRY_RUN:
    print(f"Would mint   : {tally['would_mint']:,}  ->  {OUT_DIR}")
    if sample_paths:
        print("Sample destinations:")
        for s in sample_paths:
            print(f"  {s}")
else:
    print(f"Minted       : {tally['minted']:,}  ->  {OUT_DIR}")
if warn_summary:
    print("Warning summary (type -> #clips):")
    for k, v in warn_summary.items():
        print(f"  {k}: {len(v)}   e.g. {v[:2]}")

# Manifest — always written (it IS the plan); minted marks whether files were
# actually written this run.
tsv_path = OUT_DIR / "_manifest.tsv"
with open(tsv_path, "w", encoding="utf-8", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=MANIFEST_COLUMNS, delimiter="\t", extrasaction="ignore")
    w.writeheader()
    for u in SELECTED:
        w.writerow(u["row"])
with open(OUT_DIR / "_manifest.jsonl", "w", encoding="utf-8") as fh:
    for u in SELECTED:
        fh.write(json.dumps(u["row"], ensure_ascii=False) + "\n")
print(f"Manifest     : {tsv_path}  ({len(SELECTED):,} rows)")

# README — only on a real mint (it's part of the deliverable, not the plan).
if WRITE_README and not DRY_RUN:
    (OUT_DIR / "_README.txt").write_text(
        README_TEXT.format(per_folder=PER_FOLDER, mimic_tier=MIMIC_NEW_TIER,
                           pre_label=ANNOT_PRE_LABEL, instr_tier=INSTRUCTION_TIER_NAME,
                           instr_text=INSTRUCTION_TEXT),
        encoding="utf-8")
    print(f"README       : {OUT_DIR / '_README.txt'}")

# %% [markdown]
# ## Step D — Verify outputs + final balance
#
# The balance summary is derived from the selection, so it prints in dry-run too.
# On a real mint it also spot-checks that files are readable and wav-paired.

# %%
if BAL_REPORT:
    print("Final balance (from selection):")
    for g, r in BAL_REPORT.items():
        print(f"  {g}: {r['selected']:,} clips, {r['speakers_used']:,} distinct speakers "
              f"(max {r['max_per_speaker']}/speaker)")
    per_folder_counts = Counter(u["batch_folder"] for u in SELECTED)
    print("Per-folder counts:",
          ", ".join(f"{k}={v}" for k, v in sorted(per_folder_counts.items())))

if not DRY_RUN:
    n = 0
    for p in sorted(OUT_DIR.glob("*/*.merged.TextGrid")):
        tg = tgio.openTextgrid(str(p), includeEmptyIntervals=True, reportingMode="silence")
        rel = p.relative_to(OUT_DIR)
        wav = p.parent / p.name.replace(".merged.TextGrid", OUTPUT_AUDIO_EXT)
        tag = "+wav" if wav.exists() else "no-wav"
        print(f"{rel}: {list(tg.tierNames)}  [{tag}]")
        with open(p, encoding="utf-8") as f:
            f.read()
        n += 1
        if n >= 5:
            break
    print(f"\nVerified {n} merged file(s) readable, UTF-8." if n else "No merged files to verify.")
else:
    print("\n(dry run — no files on disk to verify; flip DRY_RUN=False to mint)")
