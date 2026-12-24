"""sspx._legacy.prep — dispatch to the prep engines under sspx.engines.data_prep.

version:  2026-12-24
author:   Ivan Porupski
changed:  Chunk 14.4 — resolves engine entry-points via importlib.resources,
          so the dispatcher works for both a repo clone and a wheel install.
          Still runs each engine as a subprocess with SSPX_MODE in env.
          No-mode scripts (ps-bench-v1) warn and run full; ps-bench-v3 has a
          stub test_mode.
"""
from __future__ import annotations

import os
import subprocess
import sys
from importlib.resources import files
from pathlib import Path

from sspx._legacy.paths import resolve_repo_root

REPO_ROOT = resolve_repo_root()
ENGINE_PKG = files("sspx.engines.data_prep")

DATASET_SCRIPTS: dict[str, Path] = {
    "rog-art":      Path(str(ENGINE_PKG / "prep_rog_art.py")),
    "rog-dia":      Path(str(ENGINE_PKG / "prep_rog_dia.py")),
    "parlaspeech":  Path(str(ENGINE_PKG / "prep_parlaspeech.py")),
    "ps-bench-v1":  Path(str(ENGINE_PKG / "prep_parlaspeech_benchmark_v1.py")),
    "ps-bench-v3":  Path(str(ENGINE_PKG / "prep_parlaspeech_benchmark_v3.py")),
}


def dataset_keys() -> list[str]:
    return sorted(DATASET_SCRIPTS)


def run_prep(key: str, *, dry_run: bool = False) -> int:
    """Run one prep script as a subprocess. Returns the subprocess exit code."""
    if key not in DATASET_SCRIPTS:
        raise ValueError(f"Unknown dataset key {key!r}. Valid keys: {dataset_keys()}")
    script = DATASET_SCRIPTS[key]
    if not script.is_file():
        raise FileNotFoundError(f"prep script not found: {script}")

    if dry_run:
        print(f"→ Would run: {sys.executable} -u {script}")
        return 0

    env = os.environ.copy()
    env["SSPX_MODE"] = "full"
    env.setdefault("CUDA_VISIBLE_DEVICES", "")

    result = subprocess.run(
        [sys.executable, "-u", str(script)],
        cwd=REPO_ROOT,
        env=env,
    )
    return result.returncode
