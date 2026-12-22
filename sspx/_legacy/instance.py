"""sspx._legacy.instance — dispatch to chapter-4 instance runners.

version:  2026-12-22 18:30
author:   Ivan Porupski
changed:  Chunk 9 — add `overrides` and `run_dir_override` params. Overrides
          serialize to SSPX_TASK_JSON (per-row Config field overrides, same
          typo-guard contract as 43_run_task_list.py). run_dir_override
          serializes to SSPX_RUN_DIR_OVERRIDE so a tasklist sweep can pin
          every row's output under one list_root.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
CHAPTER_DIR = REPO_ROOT / "4_instance_models"

RUNNERS: dict[str, Path] = {
    # Chunk 11.1 (2026-12-23): point at .legacy.py because run_41/42_*.py are now deprecation
    # shims that forward BACK to sspx (= infinite loop). The .legacy.py siblings are the
    # authoritative engines. The V2 spec's "untouched reference" framing of .legacy.py was
    # architecturally incomplete — sspx itself must dispatch into a real engine, and after
    # chunk 11 the engines only exist here.
    "classification": CHAPTER_DIR / "run_41_classification.legacy.py",
    "regression":     CHAPTER_DIR / "run_42_regression.legacy.py",
}


def run_instance(target: str | None, *, mode: str | None = None,
                 task_type: str = "classification",
                 gpu: int | None = None,
                 model_name: str | None = None,
                 session: str | None = None,
                 overrides: dict | None = None,
                 run_dir_override: Path | None = None) -> int:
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
    if session is not None:
        argv.extend(["--session", session])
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
    if overrides is not None:
        env["SSPX_TASK_JSON"] = json.dumps(overrides)
    if run_dir_override is not None:
        env["SSPX_RUN_DIR_OVERRIDE"] = str(run_dir_override)

    result = subprocess.run(argv, cwd=REPO_ROOT, env=env)
    return result.returncode
