#!/usr/bin/env python3
"""extract_unlabeled_fp_intervals — dump unlabeled FP intervals from ParlaSpeech.

Walks the raw ParlaSpeech JSONL (where `filled_pauses` intervals still exist
before 11c strips them on write), excludes utterances already annotated in
parlaspeech_hr_fp_events.jsonl, and writes one row per detected FP interval
to data/processed_jsonl/unlabeled_fp_intervals.jsonl.

Output rows carry just enough to slice audio and compute embeddings later;
they are NOT canonical training records (no `labels`). Downstream:
  bootstrap_fp_embeddings.py reads them + the labeled events file to build
  a shared embedding cache.
  bootstrap_fp_knn.py assigns pseudo-labels and writes a *_bootstrap.jsonl
  that the trainer CAN consume.

Usage
-----
  python extract_unlabeled_fp_intervals.py
  python extract_unlabeled_fp_intervals.py \\
      --raw_jsonl /cache/ivanp/projects/slavic-speech-pipeline/data/unpacked/ParlaSpeech-HR-v4/ParlaSpeech-HR.v4.0/ParlaSpeech-HR.v4.0.jsonl
  python extract_unlabeled_fp_intervals.py --limit 50000      # smoke test

Assumes:
  - Raw ParlaSpeech JSONL has one row per utterance with fields:
    `id`, `audio`, `audio_length`, `filled_pauses` (list of {time_s, time_e}),
    `speaker_info`.
  - parlaspeech_hr_fp_events.jsonl is the LABELED set; its
    `metadata.source_utterance_id` names every utterance Mirna already covered
    end-to-end (so no "unlabeled FPs" live inside those utterances).
  - Processed utterance WAVs are at data/processed_audio/ParlaSpeech-HR-v4/
    <file_id>/<stem>.wav (the 11c output layout). We write both the 11c-style
    processed path and the raw `audio` field so embeddings code can fall back.

Plan source: ref_files/2026-12-16_fp_bootstrap_plan.md (step 1).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from utils_dataprep import (  # noqa: E402
    PROJECT_ROOT,
    iter_jsonl,
    write_jsonl,
    from_project_relative,
    to_project_relative,
)

DEFAULT_RAW_JSONL = "data/unpacked/ParlaSpeech-HR-v4/ParlaSpeech-HR.v4.0/ParlaSpeech-HR.v4.0.jsonl"
DEFAULT_LABELED   = "data/processed_jsonl/parlaspeech_hr_fp_events.jsonl"
DEFAULT_OUT       = "data/processed_jsonl/unlabeled_fp_intervals.jsonl"
DEFAULT_WAV_DIR   = "data/processed_audio/ParlaSpeech-HR-v4"
DATASET           = "ParlaSpeech-HR-v4"
MIN_FP_DURATION_S = 0.08


def audio_bucket(raw_audio: str | None, stem: str) -> str:
    """Mirror of 11c_prep_parlaspeech.audio_bucket — keep output file_ids
    identical to the processed layout so joins work."""
    if raw_audio:
        parts = Path(raw_audio).parts
        if parts and parts[0] not in ("", "audio"):
            return parts[0]
    if "_" in stem:
        return stem.rsplit("_", 1)[0]
    return stem[:2] if len(stem) >= 2 else "misc"


def load_labeled_utterance_ids(labeled_jsonl: Path) -> set[str]:
    ids: set[str] = set()
    for r in iter_jsonl(labeled_jsonl):
        src = (r.get("metadata") or {}).get("source_utterance_id")
        if src:
            ids.add(src)
    return ids


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--raw_jsonl", default=DEFAULT_RAW_JSONL,
                   help="raw ParlaSpeech JSONL with un-stripped `filled_pauses` field")
    p.add_argument("--labeled_jsonl", default=DEFAULT_LABELED,
                   help="path to the labeled FP events jsonl (excluded from the unlabeled pool)")
    p.add_argument("--out", default=DEFAULT_OUT,
                   help="output JSONL for unlabeled FP intervals")
    p.add_argument("--wav_dir", default=DEFAULT_WAV_DIR,
                   help="processed-audio root used to render utterance_audio_path")
    p.add_argument("--min_fp_duration_s", type=float, default=MIN_FP_DURATION_S,
                   help="drop FP intervals shorter than this (too short for wav2vec2)")
    p.add_argument("--limit", type=int, default=0,
                   help="cap on raw-jsonl rows scanned (0 = all); for smoke tests")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    raw     = from_project_relative(args.raw_jsonl)
    labeled = from_project_relative(args.labeled_jsonl)
    out     = from_project_relative(args.out)
    wav_dir = args.wav_dir

    if not raw.exists():
        raise SystemExit(
            f"❌ raw ParlaSpeech JSONL not found: {raw}\n"
            f"   Run 1_data_prep/10_download_data_clarin.py first, or override "
            f"--raw_jsonl with the on-disk path (remote cache typically has it)."
        )
    if not labeled.exists():
        raise SystemExit(f"❌ labeled events JSONL not found: {labeled}")

    print(f"🔎 Reading labeled utterance IDs from {to_project_relative(labeled)}")
    labeled_ids = load_labeled_utterance_ids(labeled)
    print(f"   → {len(labeled_ids)} labeled utterances will be EXCLUDED from the pool\n")

    print(f"📥 Streaming raw ParlaSpeech JSONL: {to_project_relative(raw)}")
    if args.limit:
        print(f"   ⚠️  --limit {args.limit} active; only the first N rows will be scanned")

    n_scanned = 0
    n_labeled_skipped = 0
    n_no_fp = 0
    n_fps_total = 0
    n_fps_too_short = 0
    rows_out: list[dict] = []

    for r in iter_jsonl(raw):
        n_scanned += 1
        if args.limit and n_scanned > args.limit:
            break

        utt_id = r["id"]
        if utt_id in labeled_ids:
            n_labeled_skipped += 1
            continue

        fps = r.get("filled_pauses")
        if not fps:
            n_no_fp += 1
            continue

        raw_audio = r.get("audio")
        stem      = Path(raw_audio).stem if raw_audio else utt_id
        file_id   = audio_bucket(raw_audio, stem)
        processed = f"{wav_dir}/{file_id}/{stem}.wav"
        speaker   = (r.get("speaker_info") or {}).get("Speaker_ID", "unknown")
        lang      = (r.get("speaker_info") or {}).get("Lang")
        utt_dur   = round(float(r.get("audio_length", 0.0)), 3)

        for i, fp in enumerate(fps):
            s = float(fp.get("time_s", 0.0))
            e = float(fp.get("time_e", 0.0))
            dur = round(e - s, 3)
            n_fps_total += 1
            if dur < args.min_fp_duration_s:
                n_fps_too_short += 1
                continue
            rows_out.append({
                "fp_id": f"{utt_id}__un_ev{i:02d}__{s:.3f}-{e:.3f}",
                "dataset": DATASET,
                "file_id": file_id,
                "source_utterance_id": utt_id,
                "utterance_audio_path": processed,
                "raw_audio": raw_audio,
                "event_index": i,
                "event_start_in_utt_s": round(s, 3),
                "event_end_in_utt_s": round(e, 3),
                "audio_length": dur,
                "utterance_audio_length": utt_dur,
                "speaker": speaker,
                "lang": lang,
                "split": "train",
                "pseudo_label": None,
            })

        if n_scanned % 50000 == 0:
            print(f"   … {n_scanned:>7} rows scanned, "
                  f"{len(rows_out):>7} unlabeled FP intervals collected")

    print(f"\n📝 Writing {len(rows_out)} rows → {to_project_relative(out)}")
    written = write_jsonl(rows_out, out)
    assert written == len(rows_out)

    print("\n" + "=" * 70)
    print("ParlaSpeech (PS) unlabeled FP extraction summary")
    print("=" * 70)
    print(f"  raw utterances scanned     : {n_scanned}")
    print(f"  excluded (in labeled set)  : {n_labeled_skipped}")
    print(f"  no filled_pauses           : {n_no_fp}")
    print(f"  FP intervals seen          : {n_fps_total}")
    print(f"  FP intervals too short     : {n_fps_too_short}  (< {args.min_fp_duration_s:.2f} s)")
    print(f"  FP intervals written       : {len(rows_out)}")
    print(f"  output                     : {to_project_relative(out)}")
    print("=" * 70)


if __name__ == "__main__":
    main()
