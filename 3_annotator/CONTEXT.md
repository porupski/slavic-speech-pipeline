# 3_annotator — Praat TextGrid round-trip

One job: mint Praat TextGrids for a canonical JSONL, let a human annotate, then read the TextGrids back into a canonical JSONL (instance-level or 50 Hz frame-level).

## Inputs

- **Working (this run):** `../data/processed_jsonl/<corpus>.jsonl`.
- **Working (this run, after human loop):** `../data/annot_staging/<corpus>/*.TextGrid`.
- **Reference (every run):** `./3_README.md`.
- **Reference (every run):** `../BLUEPRINT.md` (Schema section).

Do NOT load: unrelated corpora. `./__pycache__/`.

## Process

1. Mint TextGrids:
   - `31_tg_minter.py` mints one TextGrid per audio file for general annotation.
   - `31b_mint_fp_annotation_set.py` mints a focused filled-pause set.
2. Hand the staging folder to the annotator. Wait.
3. Import the annotated TextGrids back:
   - `33_tg_to_jsonl.py` for instance-level labels.
   - `34_stress_tg_to_jsonl.py` for Slovenian primary-stress TGs.
   - `35_fp_events_to_frames.py` converts filled-pause events to 50 Hz frame labels.
4. Run `32_annotation_stats.py` to report coverage and inter-annotator stats.

Edit `.py` only. Run `jupytext --sync` after any `.py` edit.

## Outputs

- `../data/annot_staging/<corpus>/*.TextGrid` (minted and later annotated).
- `../data/processed_jsonl/<corpus>_annotated.jsonl` (instance-level).
- `../data/processed_jsonl/<corpus>_frames.jsonl` (50 Hz frame-level).
- `../data/reports/<corpus>/annotation_stats_<YYYY-MM-DD>.json`.

## Check

- **Who or what checks:** script.
- **Pass criterion:** `32_annotation_stats.py` reports zero missing TextGrids and zero rows with empty label fields in the new JSONL. `utils_dataprep.validate_jsonl` reports zero schema errors.
- **On fail:** stop here. Do not pass the JSONL to `4_instance_models` or `5_frame_models`.

## Delegation prompt

Run the TextGrid round-trip for one corpus in `3_annotator/` for slavic-speech-pipeline. Read `3_annotator/3_README.md`. Mint with `31_tg_minter.py` or `31b_mint_fp_annotation_set.py`. After human annotation, import with `33_tg_to_jsonl.py` or `34_stress_tg_to_jsonl.py` or `35_fp_events_to_frames.py`. Verify with `32_annotation_stats.py`. Do not edit the `.ipynb` directly.
