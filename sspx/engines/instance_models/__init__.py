"""sspx.engines.instance_models — instance-level train and task-list engines.

version:  2026-12-23 18:00
author:   Ivan Porupski
changed:  Chunk 14.2 — landed utils_instance_train.py and supported_models.md
          (moved from 4_instance_models/).
          Deferred to 14.3 (moves alongside the entry-points that read them):
          4_config.json, task_list*.json (8 files). The HERE/"X.json" coupling
          on run_4?_*.legacy.py entry-points forced the join.
          Lands in 14.3: run_classification.py, run_regression.py, run_task_list.py
          (renamed from run_4?_*.legacy.py, 43_run_task_list.legacy.py).
"""
