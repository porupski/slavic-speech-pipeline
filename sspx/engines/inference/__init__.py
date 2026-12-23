"""sspx.engines.inference — inference engines for instance and frame models.

version:  2026-12-23 18:00
author:   Ivan Porupski
changed:  Chunk 14.2 — landed utils_frame_infer.py and utils_instance_infer.py
          (moved from 6_inference/).
          Deferred to 14.3 (moves alongside the entry-points that read them):
          6_config.json, 6_tasks.json, vowels_by_language.json. The
          HERE/"X.json" coupling on run_6?_*.legacy.py + the training notebooks
          forced the join.
          Lands in 14.3: run_frame_classification.py
          (renamed from run_63_frame_classification_inference.legacy.py).
"""
