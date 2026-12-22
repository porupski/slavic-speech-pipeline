"""sspx._legacy.instance — dispatch to chapter-4 instance runners.

version:  2026-12-22 14:45
author:   Ivan Porupski
changed:  Chunk 8 — wires the shim. Subprocess-invokes `run_41_classification.py`
          or `run_42_regression.py` based on task_type. `--gpu N` arms physical
          GPU N via SSPX_GPU_OVERRIDE env var (the three chapter-4/5 runners
          read it); omit = CPU.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
CHAPTER_DIR = REPO_ROOT / "4_instance_models"

RUNNERS: dict[str, Path] = {
    "classification": CHAPTER_DIR / "run_41_classification.py",
    "regression":     CHAPTER_DIR / "run_42_regression.py",
}


def run_instance(target: str | None, *, mode: str | None = None,
                 task_type: str = "classification",
                 gpu: int | None = None,
                 model_name: str | None = None) -> int:
    """Run one instance training job. Returns the subprocess exit code."""
    if task_type not in RUNNERS:
        raise ValueError(f"task_type must be one of {sorted(RUNNERS)}, got {task_type!r}")
    runner = RUNNERS[task_type]
    if not runner.exists():
        raise FileNotFoundError(f"runner not found: {runner}")

    argv: list[str] = [sys.executable, "-u", str(runner)]
    if mode is not None:
        argv.extend(["--mode", mode])
    if target is not None:
        argv.extend(["--target", target])
    if gpu is not None:
        argv.append("--use_gpu")
    if model_name is not None:
        # chapter-4 runners don't accept --model_name today; carry it in env so
        # a later engine edit can honor it without widening the argv contract.
        pass

    env = os.environ.copy()
    env.setdefault("CUDA_VISIBLE_DEVICES", "")
    if gpu is not None:
        env["SSPX_GPU_OVERRIDE"] = str(gpu)
    if model_name is not None:
        env["SSPX_MODEL_NAME"] = model_name

    result = subprocess.run(argv, cwd=REPO_ROOT, env=env)
    return result.returncode
