"""sspx._legacy.instance — sys.path shim to 4_instance_models/utils_instance_train.py (SCAFFOLD).

version:  2026-12-22 13:35
author:   Ivan Porupski
changed:  Chunk 4b — scaffold. Wires in Chunk 8.

Target implementation sketch (from ref_files/2026-12-17_ssp_cli_plan.md Version 1):
    import sys
    from pathlib import Path
    _REPO = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(_REPO / "4_instance_models"))
    import utils_instance_train as _uit
    # re-export load_config, validate_config, resolve_target, TARGETS
    # def run_classification(config_path, mode=None, target=None, use_gpu=False): ...
"""
