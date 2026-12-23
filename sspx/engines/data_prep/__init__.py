"""sspx.engines.data_prep — download and dataset-prep engine.

version:  2026-12-23 18:00
author:   Ivan Porupski
changed:  Chunk 14.2 — landed utils_download.py, utils_dataprep.py and
          dataset_registry.json (renamed from 10a_dataset_registry.json;
          moved from 1_data_prep/). utils_audio_splitter.py defers to 14.4
          because nothing in the 14.2 move set imports it — only the 11b/11c
          jupytext prep engines consume it.
          Lands in 14.4: download_clarin.py, prep_*.py extracts.
"""
