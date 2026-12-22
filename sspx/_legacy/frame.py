"""sspx._legacy.frame — dispatch to chapter-5 frame runners.

version:  2026-12-22 18:30
author:   Ivan Porupski
changed:  Chunk 9 — add `overrides` and `run_dir_override` params (same
          contract as the chapter-4 twin). SSPX_TASK_JSON carries per-row
          Config overrides; SSPX_RUN_DIR_OVERRIDE pins the run folder when a
          tasklist sweep is driving.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
CHAPTER_DIR = REPO_ROOT / "5_frame_models"

RUNNERS: dict[str, Path] = {
    # Chunk 11.1 (2026-12-23): point at .legacy.py — see sspx/_legacy/instance.py for rationale.
    "classification": CHAPTER_DIR / "run_51_classification.legacy.py",
}


def run_frame(target: str | None, *, mode: str | None = None,
              task_type: str = "classification",
              gpu: int | None = None,
              model_name: str | None = None,
              session: str | None = None,
              overrides: dict | None = None,
              run_dir_override: Path | None = None) -> int:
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
    if session is not None:
        argv.extend(["--session", session])

    env = os.environ.copy()
    env.setdefault("CUDA_VISIBLE_DEVICES", "")
    if gpu is not None:
        env["SSPX_GPU_OVERRIDE"] = str(gpu)
    if overrides is not None:
        env["SSPX_TASK_JSON"] = json.dumps(overrides)
    if run_dir_override is not None:
        env["SSPX_RUN_DIR_OVERRIDE"] = str(run_dir_override)

    result = subprocess.run(argv, cwd=REPO_ROOT, env=env)
    return result.returncode
