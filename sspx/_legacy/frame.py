"""sspx._legacy.frame — dispatch to chapter-5 frame runners.

version:  2026-12-22 14:45
author:   Ivan Porupski
changed:  Chunk 8 — wires the shim. Subprocess-invokes `run_51_classification.py`.
          Frame regression (52_train_frame_regression-WIP.py) hard-errors
          until that notebook gets a runner twin.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
CHAPTER_DIR = REPO_ROOT / "5_frame_models"

RUNNERS: dict[str, Path] = {
    "classification": CHAPTER_DIR / "run_51_classification.py",
}


def run_frame(target: str | None, *, mode: str | None = None,
              task_type: str = "classification",
              gpu: int | None = None,
              model_name: str | None = None) -> int:
    """Run one frame training job. Returns the subprocess exit code."""
    if task_type == "regression":
        raise NotImplementedError(
            "frame regression not wired yet — see 5_frame_models/52_train_frame_regression-WIP.py "
            "and the project_fp_regression_head memory."
        )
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
        argv.extend(["--model_name", model_name])  # run_51 accepts --model_name

    env = os.environ.copy()
    env.setdefault("CUDA_VISIBLE_DEVICES", "")
    if gpu is not None:
        env["SSPX_GPU_OVERRIDE"] = str(gpu)

    result = subprocess.run(argv, cwd=REPO_ROOT, env=env)
    return result.returncode
