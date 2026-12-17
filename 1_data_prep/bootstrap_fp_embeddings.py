#!/usr/bin/env python3
"""bootstrap_fp_embeddings — wav2vec2 mean-pooled embeddings for labeled + unlabeled FPs.

For every FP interval (labeled from parlaspeech_hr_fp_events.jsonl and
unlabeled from unlabeled_fp_intervals.jsonl), slice the 16 kHz utterance
audio, feed the slice to a PRE-TRAINED (non-fine-tuned) wav2vec2 encoder,
mean-pool the last hidden state over time, and cache the resulting vector
to disk.

Labeled events have their own per-event WAV already cut at
data/processed_audio/ParlaSpeech-HR-FP/... — we load those directly.
Unlabeled intervals point at the full utterance WAV at
data/processed_audio/ParlaSpeech-HR-v4/... and we slice in-memory.

Output cache (two npz files per model):
  data/fp_embeddings/<model_tag>/labeled.npz
    emb (N, D) float32, fp_id (N,) U-str, label (N,) U-str, speaker (N,) U-str
  data/fp_embeddings/<model_tag>/unlabeled.npz
    emb (M, D) float32, fp_id (M,) U-str, speaker (M,) U-str

Resume behaviour: if a target npz exists AND its row count matches the
input jsonl's row count, the pass is skipped. Delete the file to force a
re-embed. Partial progress is NOT kept — interrupting mid-pass means
restart from zero.

Why pre-trained (not the fine-tuned classla-fp): fine-tuned encoders
inherit the V-biased label geometry of the small labeled set. A
pre-trained encoder reflects acoustics, not FP-class priors — the right
feature space for a safe k-NN. See ref_files/2026-12-16_fp_bootstrap_plan.md
"Why NOT model-based pseudo-labeling as a first pass".

Usage
-----
  python bootstrap_fp_embeddings.py                           # both passes, wav2vec2-base
  python bootstrap_fp_embeddings.py --only labeled            # labeled only
  python bootstrap_fp_embeddings.py --only unlabeled          # unlabeled only
  python bootstrap_fp_embeddings.py --model facebook/w2v-bert-2.0 \\
      --model_tag w2v-bert-2.0                                # second feature space
  python bootstrap_fp_embeddings.py --limit 500               # smoke test
  CUDA_VISIBLE_DEVICES=3 python bootstrap_fp_embeddings.py    # pick GPU

Plan source: ref_files/2026-12-16_fp_bootstrap_plan.md (step 1, part 2).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Iterable

import numpy as np
import soundfile as sf
import torch
from transformers import AutoFeatureExtractor, AutoModel

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from utils_dataprep import (  # noqa: E402
    iter_jsonl,
    from_project_relative,
    to_project_relative,
)

SR_TARGET = 16000
DEFAULT_MODEL     = "facebook/wav2vec2-base"
DEFAULT_MODEL_TAG = "wav2vec2-base"
DEFAULT_LABELED   = "data/processed_jsonl/parlaspeech_hr_fp_events.jsonl"
DEFAULT_UNLABELED = "data/processed_jsonl/unlabeled_fp_intervals.jsonl"
DEFAULT_CACHE_DIR = "data/fp_embeddings"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--model",     default=DEFAULT_MODEL,
                   help="HF model id — PRE-TRAINED encoder only (no FP head)")
    p.add_argument("--model_tag", default=DEFAULT_MODEL_TAG,
                   help="short tag used for the cache subfolder")
    p.add_argument("--labeled_jsonl",   default=DEFAULT_LABELED)
    p.add_argument("--unlabeled_jsonl", default=DEFAULT_UNLABELED)
    p.add_argument("--cache_dir", default=DEFAULT_CACHE_DIR)
    p.add_argument("--only", choices=["labeled", "unlabeled", "both"], default="both",
                   help="run one pass or both")
    p.add_argument("--batch_size", type=int, default=16,
                   help="FPs per forward pass (small — intervals are short but padded)")
    p.add_argument("--limit", type=int, default=0,
                   help="cap on rows per pass (0 = all); for smoke tests")
    p.add_argument("--max_fp_s", type=float, default=2.0,
                   help="truncate FP audio to this length before embedding (safety net)")
    return p.parse_args()


def load_slice(utterance_path: Path, start_s: float, end_s: float,
               max_s: float) -> np.ndarray | None:
    """Load the utterance WAV and return the mono 16 kHz slice [start_s, end_s].
    Returns None if the file is missing or unreadable."""
    try:
        data, sr = sf.read(str(utterance_path), dtype="float32", always_2d=False)
    except (RuntimeError, sf.LibsndfileError, FileNotFoundError):
        return None
    if data.ndim > 1:
        data = data.mean(axis=1)
    if sr != SR_TARGET:
        # Resampling path — kept simple (linear). FP intervals are small and
        # wav2vec2 tolerates minor artefacts; proper resampling is left to
        # whatever pre-processed the audio upstream.
        import librosa
        data = librosa.resample(data, orig_sr=sr, target_sr=SR_TARGET)
    n = len(data)
    i0 = max(0, int(round(start_s * SR_TARGET)))
    i1 = min(n, int(round(end_s * SR_TARGET)))
    if i1 - i0 < int(0.04 * SR_TARGET):  # <40 ms → useless
        return None
    clip = data[i0:i1]
    if len(clip) > int(max_s * SR_TARGET):
        clip = clip[: int(max_s * SR_TARGET)]
    return clip.astype(np.float32, copy=False)


def iter_labeled(path: Path, limit: int) -> Iterable[dict]:
    """Labeled events — slice [event_start, event_end] out of the source
    utterance WAV. The per-event WAV (data/processed_audio/ParlaSpeech-HR-FP/...)
    is NOT required to exist on disk; unifies with the unlabeled loader so
    only ParlaSpeech-HR-v4/ utterance WAVs are needed on remote."""
    for i, r in enumerate(iter_jsonl(path)):
        if limit and i >= limit:
            break
        md = r.get("metadata") or {}
        src = md.get("source_audio")
        if not src:
            continue
        yield {
            "fp_id":   r["instance_id"],
            "audio":   from_project_relative(src),
            "start_s": float(md.get("event_start_in_utt_s", 0.0)),
            "end_s":   float(md.get("event_end_in_utt_s", 0.0)),
            "label":   r.get("labels", {}).get("fp_type") or "UNK",
            "speaker": (md.get("speaker_info") or {}).get("Speaker_ID") or "unknown",
        }


def iter_unlabeled(path: Path, limit: int) -> Iterable[dict]:
    """Unlabeled intervals — slice from the full utterance WAV."""
    for i, r in enumerate(iter_jsonl(path)):
        if limit and i >= limit:
            break
        utt_path = from_project_relative(r["utterance_audio_path"])
        yield {
            "fp_id":   r["fp_id"],
            "audio":   utt_path,
            "start_s": float(r["event_start_in_utt_s"]),
            "end_s":   float(r["event_end_in_utt_s"]),
            "label":   None,
            "speaker": r.get("speaker") or "unknown",
        }


def embed_pass(rows: list[dict], *, model, fe, device, batch_size: int,
               max_s: float, pass_name: str) -> tuple[np.ndarray, list[str], list[str], list[str]]:
    """Run model over rows in batches. Returns (emb, fp_ids, labels, speakers)
    where missing-audio rows are dropped (and their fp_id logged)."""
    emb_rows: list[np.ndarray] = []
    kept_fp_ids:   list[str] = []
    kept_labels:   list[str] = []
    kept_speakers: list[str] = []
    dropped = 0
    t0 = time.time()
    model.eval()

    def flush(batch: list[tuple[str, str, str, np.ndarray]]):
        if not batch:
            return
        waves = [b[3] for b in batch]
        inputs = fe(waves, sampling_rate=SR_TARGET, padding=True,
                    return_tensors="pt", return_attention_mask=True)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.inference_mode():
            out = model(**inputs)
        hidden = out.last_hidden_state                 # (B, T_out, D) — frame-rate ≈ 50 Hz
        T_out = hidden.shape[1]
        mask_in = inputs.get("attention_mask")         # (B, T_in)   — sample-rate 16 kHz
        if mask_in is not None and hasattr(model, "_get_feat_extract_output_lengths"):
            in_lens  = mask_in.sum(dim=-1)
            out_lens = model._get_feat_extract_output_lengths(in_lens).to(torch.long).clamp(max=T_out)
            idx      = torch.arange(T_out, device=hidden.device).unsqueeze(0).expand(hidden.shape[0], T_out)
            frame_mask = (idx < out_lens.unsqueeze(-1)).to(hidden.dtype).unsqueeze(-1)
            pooled = (hidden * frame_mask).sum(dim=1) / frame_mask.sum(dim=1).clamp(min=1)
        else:
            pooled = hidden.mean(dim=1)
        pooled = pooled.detach().to("cpu").numpy().astype(np.float32, copy=False)
        for (fid, lab, spk, _), vec in zip(batch, pooled):
            emb_rows.append(vec)
            kept_fp_ids.append(fid)
            kept_labels.append(lab if lab is not None else "")
            kept_speakers.append(spk)

    batch: list[tuple[str, str, str, np.ndarray]] = []
    for i, r in enumerate(rows, start=1):
        end_s = r["end_s"] if r["end_s"] is not None else r["start_s"] + max_s
        clip = load_slice(r["audio"], r["start_s"], end_s, max_s)
        if clip is None:
            dropped += 1
            continue
        batch.append((r["fp_id"], r["label"] or "", r["speaker"], clip))
        if len(batch) >= batch_size:
            flush(batch)
            batch = []
        if i % 500 == 0:
            rate = i / max(time.time() - t0, 1e-6)
            print(f"   [{pass_name}] {i:>6} rows processed ({rate:.1f}/s), "
                  f"{dropped} dropped")
    flush(batch)

    print(f"   [{pass_name}] done: {len(emb_rows)} embedded, {dropped} dropped "
          f"in {time.time()-t0:.1f}s")
    emb = np.stack(emb_rows, axis=0) if emb_rows else np.zeros((0, 0), dtype=np.float32)
    return emb, kept_fp_ids, kept_labels, kept_speakers


def save_pass(out: Path, emb: np.ndarray, fp_ids: list[str],
              labels: list[str], speakers: list[str]) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    kwargs = dict(
        emb=emb,
        fp_id=np.array(fp_ids, dtype=object),
        speaker=np.array(speakers, dtype=object),
    )
    if any(labels):
        kwargs["label"] = np.array(labels, dtype=object)
    np.savez(out, **kwargs)
    print(f"💾 wrote {out}  ({emb.shape[0]} rows × {emb.shape[1]} dim)")


def already_cached(out: Path, expected_n: int) -> bool:
    if not out.exists():
        return False
    try:
        with np.load(out, allow_pickle=True) as z:
            n = z["emb"].shape[0]
    except Exception:
        return False
    if n == expected_n:
        print(f"⏭  cache hit — {out} already has {n} rows; skipping")
        return True
    print(f"⚠️  cache at {out} has {n} rows but expected {expected_n}; re-embedding")
    return False


def count_lines(path: Path) -> int:
    n = 0
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                n += 1
    return n


def main() -> None:
    args = parse_args()
    labeled_path   = from_project_relative(args.labeled_jsonl)
    unlabeled_path = from_project_relative(args.unlabeled_jsonl)
    cache_dir      = from_project_relative(args.cache_dir) / args.model_tag

    if args.only in ("labeled", "both") and not labeled_path.exists():
        raise SystemExit(f"❌ labeled jsonl missing: {labeled_path}")
    if args.only in ("unlabeled", "both") and not unlabeled_path.exists():
        raise SystemExit(f"❌ unlabeled jsonl missing: {unlabeled_path}\n"
                         f"   Run extract_unlabeled_fp_intervals.py first.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"🧠 loading {args.model} on {device} …")
    fe    = AutoFeatureExtractor.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model).to(device)
    print(f"   model loaded, hidden_size = {model.config.hidden_size}\n")

    if args.only in ("labeled", "both"):
        out = cache_dir / "labeled.npz"
        expected = min(args.limit or 10**9, count_lines(labeled_path))
        if not already_cached(out, expected):
            print(f"🎯 LABELED pass — reading {to_project_relative(labeled_path)}")
            rows = list(iter_labeled(labeled_path, args.limit))
            emb, ids, labs, spks = embed_pass(
                rows, model=model, fe=fe, device=device,
                batch_size=args.batch_size, max_s=args.max_fp_s,
                pass_name="labeled")
            save_pass(out, emb, ids, labs, spks)

    if args.only in ("unlabeled", "both"):
        out = cache_dir / "unlabeled.npz"
        expected = min(args.limit or 10**9, count_lines(unlabeled_path))
        if not already_cached(out, expected):
            print(f"\n🎯 UNLABELED pass — reading {to_project_relative(unlabeled_path)}")
            rows = list(iter_unlabeled(unlabeled_path, args.limit))
            emb, ids, labs, spks = embed_pass(
                rows, model=model, fe=fe, device=device,
                batch_size=args.batch_size, max_s=args.max_fp_s,
                pass_name="unlabeled")
            save_pass(out, emb, ids, labs, spks)

    print("\n✅ ParlaSpeech (PS) FP embedding cache ready at:")
    print(f"   {to_project_relative(cache_dir)}")


if __name__ == "__main__":
    main()
