#!/usr/bin/env python3
"""bootstrap_fp_knn — k-NN attribution, UMAP viz, concat WAVs, bootstrap jsonl.

Final stage of the FP bootstrap pipeline. Reads the cached embeddings
(labeled + unlabeled) from bootstrap_fp_embeddings.py and the unlabeled
interval table from extract_unlabeled_fp_intervals.py. For every unlabeled
FP:

  1. Find the 5 nearest LABELED neighbours. Default distance is cosine on
     the raw 768-D (or 1024-D) embedding; pass --lda to first rotate both
     labeled and unlabeled into a (C-1)-D LDA subspace fit on the labeled
     FP_CLASSES (shrinkage="auto"), then use Euclidean distance there.
     Per-speaker when the unlabeled FP's speaker is also in the labeled
     set; otherwise pooled across all labeled.
  2. Attribute to the majority class iff BOTH:
       - at least 4 of 5 neighbours agree, AND
       - nearest-neighbour distance is BELOW the median labeled-to-labeled
         distance WITHIN that class (same metric as step 1).
     Else leave unlabeled.

Why LDA (2026-12-17 update): raw-cosine kNN starves minority classes.
LOO on the labeled set showed N recall 0.00 → 0.45, F 0.01 → 0.21,
VN 0.16 → 0.59 just from swapping the metric to LDA-Euclidean. See
ref_files/2026-12-16_fp_bootstrap_plan.md "LDA upgrade" section.

Sanity-check artifacts:

  * data/fp_embeddings/<model_tag>/umap.png
      UMAP (or PCA fallback) of labeled (coloured by class) + unlabeled
      (gray if unconfident, coloured by attributed class if confident).
      F and O will spread wider — that is EXPECTED (they are the messy
      catch-all categories). V should cluster tight. N/VN should form
      their own region.

  * data/fp_cluster_wavs/<class>__N{count}.wav
      Up to N attributed-FP snippets per class concatenated with a short
      silent spacer. The user listens: if N sounds like Ns and F sounds
      like weird garbage (expected), the attributions are trustworthy.

Train-set expansion (one-way, dev/test untouched):

  * data/processed_jsonl/parlaspeech_hr_fp_frames_bootstrap.jsonl
      Same schema as parlaspeech_hr_fp_frames.jsonl. One row per
      unlabeled utterance that has ≥1 confident attribution. All rows
      split=train. `metadata.pseudo_label=true`, `metadata.bootstrap_tag`
      records the embedding model used.

NOTE: `labels.fp_phone` is filled with "none" everywhere — this file is
for the fp_type target only. Do NOT point a phone-target training task
at the bootstrap jsonl.

Usage
-----
  python bootstrap_fp_knn.py                            # raw cosine (legacy)
  python bootstrap_fp_knn.py --lda                      # LDA-space Euclidean (recommended)
  python bootstrap_fp_knn.py --lda --out_suffix lda     # tag the bootstrap jsonl and WAVs
  python bootstrap_fp_knn.py --model_tag w2v-bert-2.0
  python bootstrap_fp_knn.py --k 5 --min_agree 4 --max_concat_per_class 40
  python bootstrap_fp_knn.py --no_wavs      # skip the concat WAV sanity check
  python bootstrap_fp_knn.py --no_plot      # skip the UMAP/LDA viz

Plan source: ref_files/2026-12-16_fp_bootstrap_plan.md (steps 2 – 4,
plus the 2026-12-17 LDA upgrade).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from utils_dataprep import (  # noqa: E402
    iter_jsonl,
    write_jsonl,
    from_project_relative,
    to_project_relative,
)

SR_TARGET = 16000
DEFAULT_MODEL_TAG   = "wav2vec2-base"
DEFAULT_CACHE_DIR   = "data/fp_embeddings"
DEFAULT_UNLABELED_JSONL = "data/processed_jsonl/unlabeled_fp_intervals.jsonl"
DEFAULT_FRAMES_JSONL    = "data/processed_jsonl/parlaspeech_hr_fp_frames.jsonl"
DEFAULT_LABELED_JSONL   = "data/processed_jsonl/parlaspeech_hr_fp_events.jsonl"
DEFAULT_WAV_OUT_DIR = "data/fp_cluster_wavs"
DEFAULT_BOOTSTRAP_JSONL = "data/processed_jsonl/parlaspeech_hr_fp_frames_bootstrap.jsonl"

FP_CLASSES = ["V", "N", "VN", "O", "F"]
CLASS_COLORS = {
    "V":  "#f28e2b",   # orange
    "N":  "#4e79a7",   # blue
    "VN": "#59a14f",   # green
    "O":  "#b07aa1",   # purple
    "F":  "#e15759",   # red
    "none": "#bab0ac", # gray (not attributed)
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--model_tag",         default=DEFAULT_MODEL_TAG)
    p.add_argument("--cache_dir",         default=DEFAULT_CACHE_DIR)
    p.add_argument("--unlabeled_jsonl",   default=DEFAULT_UNLABELED_JSONL)
    p.add_argument("--labeled_jsonl",     default=DEFAULT_LABELED_JSONL)
    p.add_argument("--frames_jsonl",      default=DEFAULT_FRAMES_JSONL)
    p.add_argument("--out_bootstrap",     default=DEFAULT_BOOTSTRAP_JSONL)
    p.add_argument("--wav_out_dir",       default=DEFAULT_WAV_OUT_DIR)
    p.add_argument("--k",                 type=int, default=5,
                   help="neighbours per query")
    p.add_argument("--min_agree",         type=int, default=4,
                   help="minimum neighbours that must share the top class")
    p.add_argument("--per_speaker",       action="store_true", default=True,
                   help="prefer per-speaker neighbours when the speaker is in the labeled set")
    p.add_argument("--max_concat_per_class", type=int, default=40)
    p.add_argument("--concat_spacer_s",   type=float, default=0.15)
    p.add_argument("--no_wavs",           action="store_true")
    p.add_argument("--no_plot",           action="store_true")
    p.add_argument("--lda",               action="store_true",
                   help="rotate labeled+unlabeled into a (C-1)-D LDA subspace fit on "
                        "labeled FP_CLASSES, then run kNN in Euclidean distance there. "
                        "Recommended — fixes minority-class starvation (LOO N 0.00→0.45, "
                        "VN 0.16→0.59). See the plan doc 'LDA upgrade' section.")
    p.add_argument("--lda_shrinkage",     default="auto",
                   help="shrinkage for LDA ('auto' = Ledoit-Wolf; else a float in [0,1])")
    p.add_argument("--out_suffix",        default="",
                   help="suffix appended to the bootstrap jsonl stem and WAV subfolder "
                        "so --lda runs don't overwrite raw-mode outputs. e.g. 'lda'")
    p.add_argument("--no_umap",           action="store_true",
                   help="force PCA for the unsupervised panel even if umap-learn is installed")
    return p.parse_args()


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------

def load_cache(cache_dir: Path) -> tuple[dict, dict]:
    lab_path = cache_dir / "labeled.npz"
    unl_path = cache_dir / "unlabeled.npz"
    if not lab_path.exists():
        raise SystemExit(f"❌ missing cache: {lab_path} — run bootstrap_fp_embeddings.py first")
    if not unl_path.exists():
        raise SystemExit(f"❌ missing cache: {unl_path} — run bootstrap_fp_embeddings.py first")
    with np.load(lab_path, allow_pickle=True) as z:
        labeled = {k: z[k] for k in z.files}
    with np.load(unl_path, allow_pickle=True) as z:
        unlabeled = {k: z[k] for k in z.files}
    return labeled, unlabeled


def l2_normalise(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return x / n


# ---------------------------------------------------------------------------
# k-NN attribution
# ---------------------------------------------------------------------------

def _pairwise_dist(A: np.ndarray, B: np.ndarray, metric: str) -> np.ndarray:
    """(nA, nB) distance matrix. cosine assumes A and B are L2-normalised."""
    if metric == "cosine":
        return 1.0 - A @ B.T
    if metric == "euclidean":
        a2 = (A * A).sum(axis=1, keepdims=True)
        b2 = (B * B).sum(axis=1, keepdims=True).T
        d2 = np.maximum(a2 - 2.0 * (A @ B.T) + b2, 0.0)
        return np.sqrt(d2, dtype=np.float32)
    raise ValueError(f"unknown metric: {metric}")


def class_median_distance(lab_emb: np.ndarray, lab_lab: np.ndarray,
                          metric: str) -> dict[str, float]:
    """Median within-class nearest-neighbour distance. Attribution accepts an
    unlabeled match iff its nearest distance < this per class."""
    out: dict[str, float] = {}
    for c in np.unique(lab_lab):
        if c not in FP_CLASSES:
            continue
        idx = np.where(lab_lab == c)[0]
        if len(idx) < 2:
            out[str(c)] = float("inf")
            continue
        D = _pairwise_dist(lab_emb[idx], lab_emb[idx], metric)
        np.fill_diagonal(D, np.inf)
        out[str(c)] = float(np.median(D.min(axis=1)))
    return out


def attribute(lab_emb: np.ndarray, lab_lab: np.ndarray, lab_spk: np.ndarray,
              unl_emb: np.ndarray, unl_spk: np.ndarray,
              k: int, min_agree: int, per_speaker: bool,
              class_med: dict[str, float],
              metric: str = "cosine") -> tuple[list[str | None], list[float]]:
    """Returns (attributions, nn_distances). attributions[i] is a class name
    when attribution succeeded, None otherwise. metric is "cosine" (expects
    L2-normalised vectors) or "euclidean" (LDA space)."""
    attributions: list[str | None] = []
    nn_dists:     list[float]      = []

    speaker_idx: dict[str, np.ndarray] = {}
    if per_speaker:
        for s in np.unique(lab_spk):
            speaker_idx[str(s)] = np.where(lab_spk == s)[0]

    for i in range(unl_emb.shape[0]):
        q = unl_emb[i:i + 1]
        spk = str(unl_spk[i]) if per_speaker else None
        pool_idx = speaker_idx.get(spk) if spk else None
        if pool_idx is None or len(pool_idx) < k:
            pool_idx = np.arange(lab_emb.shape[0])
        E = lab_emb[pool_idx]
        D = _pairwise_dist(q, E, metric).ravel()
        top = np.argpartition(D, k - 1)[:k]
        top_sorted = top[np.argsort(D[top])]
        nn_dist = float(D[top_sorted[0]])
        nn_dists.append(nn_dist)
        classes = lab_lab[pool_idx[top_sorted]]
        votes = Counter([str(c) for c in classes])
        top_cls, top_n = votes.most_common(1)[0]
        if top_n < min_agree:
            attributions.append(None)
            continue
        if top_cls not in FP_CLASSES:
            attributions.append(None)
            continue
        if nn_dist > class_med.get(top_cls, float("inf")):
            attributions.append(None)
            continue
        attributions.append(top_cls)
    return attributions, nn_dists


# ---------------------------------------------------------------------------
# UMAP|LDA dual-panel viz
# ---------------------------------------------------------------------------

def unsupervised_2d(lab_raw: np.ndarray, unl_raw: np.ndarray,
                    use_umap: bool) -> tuple[np.ndarray, np.ndarray, str]:
    """Unsupervised projection to 2D. UMAP if available and not disabled,
    else PCA. Fit on labeled+unlabeled jointly."""
    all_emb = np.concatenate([lab_raw, unl_raw], axis=0)
    if use_umap:
        try:
            import umap  # type: ignore
            reducer = umap.UMAP(n_components=2, metric="cosine", n_neighbors=25,
                                min_dist=0.08, random_state=42)
            xy = reducer.fit_transform(all_emb)
            return xy[: len(lab_raw)], xy[len(lab_raw):], "UMAP"
        except ImportError:
            print("ℹ️  umap-learn not installed → falling back to PCA. "
                  "Install with: pip install umap-learn")
    from sklearn.decomposition import PCA
    xy = PCA(n_components=2, random_state=42).fit_transform(all_emb)
    return xy[: len(lab_raw)], xy[len(lab_raw):], "PCA"


def _scatter_panel(ax, lab_xy, lab_lab, unl_xy, attributions, title, xlabel, ylabel):
    unattr = np.array([a is None for a in attributions])
    if unattr.any():
        ax.scatter(unl_xy[unattr, 0], unl_xy[unattr, 1],
                   s=3, c=CLASS_COLORS["none"], alpha=0.20,
                   label=f"unattributed ({int(unattr.sum())})")
    for c in FP_CLASSES:
        mask = np.array([a == c for a in attributions])
        if mask.any():
            ax.scatter(unl_xy[mask, 0], unl_xy[mask, 1],
                       s=10, c=CLASS_COLORS[c], alpha=0.5, marker="x",
                       label=f"→ {c} ({int(mask.sum())})")
    for c in FP_CLASSES:
        mask = lab_lab == c
        if mask.any():
            ax.scatter(lab_xy[mask, 0], lab_xy[mask, 1],
                       s=24, c=CLASS_COLORS[c], edgecolors="k", linewidths=0.3,
                       label=f"labeled {c} ({int(mask.sum())})")
    ax.set_title(title, fontsize=11)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend(markerscale=1.4, fontsize=7, loc="best")


def save_plot(lab_raw: np.ndarray, lab_lab: np.ndarray,
              unl_raw: np.ndarray, attributions: list[str | None],
              lda_lab_2d: np.ndarray | None, lda_unl_2d: np.ndarray | None,
              out_path: Path, model_tag: str, active_name: str,
              use_umap: bool) -> None:
    """Dual-panel: unsupervised (UMAP|PCA) on the left, LDA-2 on the right.
    LDA panel is skipped if lda_lab_2d is None (e.g. not enough classes)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lab_xy_un, unl_xy_un, un_name = unsupervised_2d(lab_raw, unl_raw, use_umap)

    if lda_lab_2d is None:
        fig, ax = plt.subplots(figsize=(10, 8), dpi=120)
        _scatter_panel(ax, lab_xy_un, lab_lab, unl_xy_un, attributions,
                       title=f"{un_name} on raw embeddings",
                       xlabel=f"{un_name} 1", ylabel=f"{un_name} 2")
    else:
        fig, axes = plt.subplots(1, 2, figsize=(16, 7), dpi=120)
        _scatter_panel(axes[0], lab_xy_un, lab_lab, unl_xy_un, attributions,
                       title=f"{un_name} on raw embeddings (unsupervised)",
                       xlabel=f"{un_name} 1", ylabel=f"{un_name} 2")
        _scatter_panel(axes[1], lda_lab_2d, lab_lab, lda_unl_2d, attributions,
                       title="LDA-2 (supervised, shrinkage=auto)",
                       xlabel="LDA 1", ylabel="LDA 2")

    fig.suptitle(f"ParlaSpeech (PS) FP embeddings — {model_tag}  "
                 f"| attribution space: {active_name}", fontsize=12)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"🖼  wrote {to_project_relative(out_path)}  "
          f"(unsupervised={un_name}, LDA panel={'yes' if lda_lab_2d is not None else 'no'})")


# ---------------------------------------------------------------------------
# Listening-test concat WAVs
# ---------------------------------------------------------------------------

def write_concat_wavs(unlabeled_rows: list[dict], attributions: list[str | None],
                      out_dir: Path, max_per_class: int, spacer_s: float) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    buckets: dict[str, list[dict]] = defaultdict(list)
    for r, a in zip(unlabeled_rows, attributions):
        if a is None:
            continue
        if len(buckets[a]) < max_per_class:
            buckets[a].append(r)

    spacer = np.zeros(int(spacer_s * SR_TARGET), dtype=np.float32)
    for cls, rows in buckets.items():
        clips: list[np.ndarray] = []
        kept = 0
        for r in rows:
            p = from_project_relative(r["utterance_audio_path"])
            try:
                data, sr = sf.read(str(p), dtype="float32", always_2d=False)
            except Exception:
                continue
            if data.ndim > 1:
                data = data.mean(axis=1)
            if sr != SR_TARGET:
                import librosa
                data = librosa.resample(data, orig_sr=sr, target_sr=SR_TARGET)
            i0 = max(0, int(round(r["event_start_in_utt_s"] * SR_TARGET)))
            i1 = min(len(data), int(round(r["event_end_in_utt_s"] * SR_TARGET)))
            clip = data[i0:i1]
            if len(clip) < int(0.04 * SR_TARGET):
                continue
            clips.append(clip.astype(np.float32, copy=False))
            if kept > 0:
                clips.insert(-1, spacer)
            kept += 1
        if not clips:
            continue
        concat = np.concatenate(clips, axis=0)
        out = out_dir / f"{cls}__N{len(rows)}.wav"
        sf.write(str(out), concat, SR_TARGET)
        print(f"🔊 wrote {to_project_relative(out)}  ({len(rows)} snippets)")


# ---------------------------------------------------------------------------
# Bootstrap jsonl (train-set expansion)
# ---------------------------------------------------------------------------

def frame_label_array(utt_dur_s: float, hz: int, events: list[dict]) -> list[str]:
    n = int(round(utt_dur_s * hz))
    out = ["none"] * n
    for ev in events:
        s = max(0, int(round(ev["event_start_in_utt_s"] * hz)))
        e = min(n, int(round(ev["event_end_in_utt_s"] * hz)))
        for i in range(s, e):
            out[i] = ev["pseudo_label"]
    return out


def write_bootstrap_jsonl(unlabeled_rows: list[dict], attributions: list[str | None],
                          out_path: Path, model_tag: str, k: int, min_agree: int) -> int:
    by_utt: dict[str, list[dict]] = defaultdict(list)
    for r, a in zip(unlabeled_rows, attributions):
        if a is None:
            continue
        r_copy = dict(r)
        r_copy["pseudo_label"] = a
        by_utt[r["source_utterance_id"]].append(r_copy)

    out_rows: list[dict] = []
    frame_rate_hz = 50
    for utt_id, evs in by_utt.items():
        first = evs[0]
        utt_dur = float(first.get("utterance_audio_length") or 0.0)
        if utt_dur <= 0:
            try:
                data, sr = sf.read(str(from_project_relative(first["utterance_audio_path"])),
                                   dtype="float32", always_2d=False)
                if data.ndim > 1:
                    data = data.mean(axis=1)
                utt_dur = len(data) / float(sr)
            except Exception:
                continue
        n_frames = int(round(utt_dur * frame_rate_hz))
        if n_frames <= 0:
            continue
        fp_type_arr = frame_label_array(utt_dur, frame_rate_hz, evs)
        fp_phone_arr = ["none"] * n_frames   # phones unknown — see docstring caveat
        event_spans = [{
            "start_t": ev["event_start_in_utt_s"],
            "end_t":   ev["event_end_in_utt_s"],
            "fp_type": ev["pseudo_label"],
            "is_pseudo": True,
        } for ev in evs]

        out_rows.append({
            "instance_id": f"{utt_id}__bootstrap_{model_tag}",
            "dataset": "ParlaSpeech-HR-FP-bootstrap",
            "file_id": first["file_id"],
            "audio_path": first["utterance_audio_path"],
            "speaker":  first.get("speaker") or "unknown",
            "split":    "train",
            "start_t":  0.0,
            "end_t":    utt_dur,
            "frame_rate_hz": frame_rate_hz,
            "labels": {
                "fp_type":  fp_type_arr,
                "fp_phone": fp_phone_arr,
            },
            "metadata": {
                "audio_length": utt_dur,
                "lang": first.get("lang"),
                "source_utterance_id": utt_id,
                "n_events": len(evs),
                "n_null_events": 0,
                "event_spans": event_spans,
                "pseudo_label": True,
                "bootstrap_tag": model_tag,
                "bootstrap_knn_k": k,
                "bootstrap_knn_min_agree": min_agree,
            },
        })

    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_rows, out_path)
    return len(out_rows)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _parse_shrinkage(s: str):
    if s == "auto" or s == "none":
        return None if s == "none" else "auto"
    try:
        return float(s)
    except ValueError:
        raise SystemExit(f"--lda_shrinkage must be 'auto', 'none', or a float: got {s!r}")


def _suffix_path(path: Path, suffix: str) -> Path:
    if not suffix:
        return path
    return path.with_name(f"{path.stem}_{suffix}{path.suffix}")


def main() -> None:
    args = parse_args()
    cache_dir = from_project_relative(args.cache_dir) / args.model_tag
    print(f"📦 loading embedding cache from {to_project_relative(cache_dir)} …")
    labeled, unlabeled = load_cache(cache_dir)

    raw_lab = labeled["emb"].astype(np.float32)
    raw_unl = unlabeled["emb"].astype(np.float32)
    lab_lab_all = labeled["label"].astype(str)
    lab_spk_all = labeled["speaker"].astype(str)
    unl_spk     = unlabeled["speaker"].astype(str)
    unl_ids     = unlabeled["fp_id"].astype(str)
    print(f"   labeled   : {raw_lab.shape[0]} × {raw_lab.shape[1]} "
          f"({Counter(lab_lab_all.tolist()).most_common()})")
    print(f"   unlabeled : {raw_unl.shape[0]} × {raw_unl.shape[1]}")

    # Restrict labeled to the 5 FP classes we actually attribute to; non-FP_CLASSES
    # (NV / VNV / UNK / NVN) are too rare to help AND poison LDA's covariance.
    keep = np.isin(lab_lab_all, FP_CLASSES)
    n_drop = int((~keep).sum())
    if n_drop:
        print(f"   ↳ dropping {n_drop} labeled rows outside FP_CLASSES "
              f"{sorted(set(lab_lab_all[~keep]))}")
    raw_lab_fp = raw_lab[keep]
    lab_lab    = lab_lab_all[keep]
    lab_spk    = lab_spk_all[keep]

    # Always fit LDA — we need it for the plot regardless of attribution space.
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    shrink = _parse_shrinkage(args.lda_shrinkage)
    try:
        lda = LinearDiscriminantAnalysis(solver="eigen", shrinkage=shrink)
        lda.fit(raw_lab_fp, lab_lab)
        lda_lab = lda.transform(raw_lab_fp).astype(np.float32)   # (n, C-1)
        lda_unl = lda.transform(raw_unl).astype(np.float32)
        lda_ok = True
        print(f"   ↳ LDA fit: {raw_lab_fp.shape[1]}-D → {lda_lab.shape[1]}-D "
              f"(shrinkage={args.lda_shrinkage})")
    except Exception as e:
        print(f"   ⚠️  LDA fit failed: {e}  (viz LDA panel + --lda unavailable)")
        lda_lab = lda_unl = None
        lda_ok = False
        if args.lda:
            raise SystemExit("--lda requested but LDA fit failed; aborting")

    # Pick the attribution space.
    if args.lda:
        if not lda_ok:
            raise SystemExit("--lda requested but LDA fit failed; see error above")
        lab_emb = lda_lab
        unl_emb = lda_unl
        metric  = "euclidean"
        active_name = f"LDA-{lda_lab.shape[1]}D (Euclidean)"
    else:
        lab_emb = l2_normalise(raw_lab_fp)
        unl_emb = l2_normalise(raw_unl)
        metric  = "cosine"
        active_name = "raw (cosine)"

    print(f"\n📏 computing per-class median {metric} distance (attribution threshold) …")
    class_med = class_median_distance(lab_emb, lab_lab, metric)
    for c in FP_CLASSES:
        v = class_med.get(c)
        if v is None or v == float("inf"):
            print(f"   {c:<3} : n/a (<2 labeled samples)")
        else:
            print(f"   {c:<3} : {v:.4f}")

    print(f"\n🎯 running k-NN  (k={args.k}, min_agree={args.min_agree}, "
          f"per_speaker={args.per_speaker}, metric={metric}, space={active_name})")
    t0 = time.time()
    attributions, nn_dists = attribute(
        lab_emb, lab_lab, lab_spk, unl_emb, unl_spk,
        k=args.k, min_agree=args.min_agree, per_speaker=args.per_speaker,
        class_med=class_med, metric=metric)
    print(f"   done in {time.time()-t0:.1f}s")

    attr_counter = Counter([a for a in attributions if a is not None])
    unattr = sum(1 for a in attributions if a is None)
    print("\n📊 attribution counts (unlabeled → class):")
    for c in FP_CLASSES:
        print(f"   {c:<3} : {attr_counter.get(c, 0)}")
    print(f"   -   : {unattr}  (left unlabeled)")

    print(f"\n📥 re-reading {to_project_relative(args.unlabeled_jsonl)} for utterance paths …")
    unlabeled_rows = list(iter_jsonl(from_project_relative(args.unlabeled_jsonl)))
    id_to_row = {r["fp_id"]: r for r in unlabeled_rows}
    aligned_rows = [id_to_row.get(str(fid)) for fid in unl_ids]
    missing = sum(1 for r in aligned_rows if r is None)
    if missing:
        print(f"   ⚠️  {missing} embedding fp_ids missing from unlabeled jsonl — "
              f"those attributions will be dropped")

    if not args.no_plot:
        plot_name = "umap.png" if not args.out_suffix else f"umap_{args.out_suffix}.png"
        plot_path = cache_dir / plot_name
        try:
            save_plot(raw_lab_fp, lab_lab, raw_unl, attributions,
                      lda_lab[:, :2] if lda_ok else None,
                      lda_unl[:, :2] if lda_ok else None,
                      plot_path, args.model_tag, active_name,
                      use_umap=(not args.no_umap))
        except Exception as e:
            print(f"⚠️  plot failed: {e}  (continuing)")

    if not args.no_wavs:
        wav_tag = args.model_tag if not args.out_suffix else f"{args.model_tag}_{args.out_suffix}"
        wav_out = from_project_relative(args.wav_out_dir) / wav_tag
        valid = [(r, a) for r, a in zip(aligned_rows, attributions) if r is not None]
        write_concat_wavs([v[0] for v in valid], [v[1] for v in valid],
                          wav_out, args.max_concat_per_class, args.concat_spacer_s)

    out_bootstrap = _suffix_path(from_project_relative(args.out_bootstrap), args.out_suffix)
    valid_rows = [r for r in aligned_rows if r is not None]
    valid_attr = [a for r, a in zip(aligned_rows, attributions) if r is not None]
    bootstrap_tag_full = args.model_tag + (f"_{args.out_suffix}" if args.out_suffix else "")
    n_written = write_bootstrap_jsonl(valid_rows, valid_attr, out_bootstrap,
                                      bootstrap_tag_full, args.k, args.min_agree)
    print(f"\n💾 wrote {n_written} bootstrap train-utterances → "
          f"{to_project_relative(out_bootstrap)}")

    print("\n" + "=" * 70)
    print("ParlaSpeech (PS) FP bootstrap summary")
    print("=" * 70)
    print(f"  embedding model_tag        : {args.model_tag}")
    print(f"  attribution space          : {active_name}")
    print(f"  unlabeled FPs processed    : {len(attributions)}")
    print(f"  attributed (confident)     : {sum(1 for a in attributions if a is not None)}")
    print(f"  attribution thresholds ({metric} dist, per class):")
    for c in FP_CLASSES:
        print(f"    {c:<3} : {class_med.get(c, float('inf')):.4f}  "
              f"→ {attr_counter.get(c, 0)} attributions")
    print(f"  bootstrap train utterances : {n_written}")
    if not args.no_wavs:
        print(f"  cluster WAVs               : "
              f"{to_project_relative(from_project_relative(args.wav_out_dir) / (args.model_tag + (f'_{args.out_suffix}' if args.out_suffix else '')))}")
    if not args.no_plot:
        print(f"  dual-panel plot            : "
              f"{to_project_relative(cache_dir / ('umap.png' if not args.out_suffix else f'umap_{args.out_suffix}.png'))}")
    print(f"  bootstrap jsonl            : {to_project_relative(out_bootstrap)}")
    print("=" * 70)
    print("\nNext: listen to the cluster WAVs and check the dual-panel plot.")
    print("If the LDA panel shows distinct class regions (V tight, N/VN distinct,")
    print("F/O diffuse), add a task_list entry pointing at both:")
    print(f"  parlaspeech_hr_fp_frames.jsonl  +  {to_project_relative(out_bootstrap)}")


if __name__ == "__main__":
    main()
