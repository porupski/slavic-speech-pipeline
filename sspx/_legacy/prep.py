"""sspx._legacy.prep — dispatch to the chapter-1 prep scripts.

version:  2026-12-22 14:20
author:   Ivan Porupski
changed:  Chunk 7 — wires the shim. Maps dataset keys to script paths,
          runs them via subprocess with SSPX_MODE in the environment.
          No-mode scripts (11d) warn and run full; 11e has a stub test_mode.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
CHAPTER_DIR = REPO_ROOT / "1_data_prep"

DATASET_SCRIPTS: dict[str, Path] = {
    "rog-art":      CHAPTER_DIR / "11a_prep_ROG-art.py",
    "rog-dia":      CHAPTER_DIR / "11b_prep_ROG-dia.py",
    "parlaspeech":  CHAPTER_DIR / "11c_prep_parlaspeech.py",
    "ps-bench-v1":  CHAPTER_DIR / "11d_get_prep_parlaspeech_benchmark_v1.py",
    "ps-bench-v3":  CHAPTER_DIR / "11e_get_prep_parlaspeech_benchmark_v3.py",
}

# Scripts that honor SSPX_MODE=test. The others get a warning and run full.
# 11d (ps-bench-v1) is superseded; no test mode planned.
# 11e (ps-bench-v3) has a stub test_mode field but no wiring yet.
MODE_AWARE: set[str] = {"rog-art", "rog-dia", "parlaspeech"}


def dataset_keys() -> list[str]:
    return sorted(DATASET_SCRIPTS)


def run_prep(key: str, *, mode: str = "full") -> int:
    """Run one prep script as a subprocess. Returns the subprocess exit code."""
    if key not in DATASET_SCRIPTS:
        raise ValueError(f"Unknown dataset key {key!r}. Valid keys: {dataset_keys()}")
    script = DATASET_SCRIPTS[key]
    if not script.exists():
        raise FileNotFoundError(f"prep script not found: {script}")

    if mode == "test" and key not in MODE_AWARE:
        print(f"sspx prep: {key} has no wired test mode — running full "
              f"(stub test_mode field exists in 11e; 11d is superseded).",
              file=sys.stderr)

    env = os.environ.copy()
    env["SSPX_MODE"] = mode
    env.setdefault("CUDA_VISIBLE_DEVICES", "")

    result = subprocess.run(
        [sys.executable, "-u", str(script)],
        cwd=REPO_ROOT,
        env=env,
    )
    return result.returncode
