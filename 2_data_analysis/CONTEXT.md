# 2_data_analysis — describe the canonical JSONL

One job: read a canonical JSONL produced by `1_data_prep` and write a report that names split counts, label histograms, audio duration stats, and coverage gaps.

## Inputs

- **Working (this run):** `../data/processed_jsonl/<corpus>.jsonl`.
- **Reference (every run):** `./2_README.md`, `./20_explore_dataset.py`.
- **Reference (every run):** `../BLUEPRINT.md` (Schema section).
- **Reference (every run):** `../_shared/colors.md` (plot palette).

Do NOT load: `../data/processed_audio/` (the report reads metadata, not waveforms). `./__pycache__/`.

## Process

1. Pick the target corpus JSONL.
2. Open `20_explore_dataset.ipynb` (paired with `20_explore_dataset.py`), or run the `.py` as a script. Edit `.py` only. Run `jupytext --sync` after edits.
3. Point the notebook at the target JSONL and run the cells in order.
4. Save the report figures and the tables under the output path below.

## Outputs

- `../data/reports/<corpus>/<YYYY-MM-DD>_<stem>/` (one folder per report run, timestamp-sortable).
- `../data/reports/<corpus>/<YYYY-MM-DD>_<stem>/splits.csv`.
- `../data/reports/<corpus>/<YYYY-MM-DD>_<stem>/label_hist.png`.
- `../data/reports/<corpus>/<YYYY-MM-DD>_<stem>/duration_stats.json`.

## Check

- **Who or what checks:** person (eyeball) plus script.
- **Pass criterion:** the report folder exists and holds all three artifacts above. The label histogram matches expected class order. No split is empty.
- **On fail:** stop here. Fix the prep stage, not the report.

## Delegation prompt

Describe one canonical JSONL in `2_data_analysis/` for slavic-speech-pipeline. Read `2_data_analysis/20_explore_dataset.py`. Run the `.py` paired with the `.ipynb` on the target corpus. Use the color palette in `../_shared/colors.md`. Write the output under `../data/reports/<corpus>/<YYYY-MM-DD>_<stem>/`. Do not commit anything under `../data/`.
