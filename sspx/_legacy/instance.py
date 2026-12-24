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
from importlib.resources import files
from pathlib import Path

from sspx._legacy.paths import resolve_repo_root

REPO_ROOT = resolve_repo_root()
ENGINE_PKG = files("sspx.engines.instance_models")

RUNNERS: dict[str, Path] = {
    "classification": Path(str(ENGINE_PKG / "run_classification.py")),
    "regression":     Path(str(ENGINE_PKG / "run_regression.py")),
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
