"""sspx._legacy.infer — dispatch to chapter-6 inference runners.

version:  2026-12-22 19:05
author:   Ivan Porupski
changed:  Chunk 10 — wire the engine. Single flat verb that reads
          6_tasks.json, locates the task's quadrant, and dispatches to
          the matching runner. Only frame_classification is live;
          every other quadrant hard-errors with a port-plan pointer.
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
ENGINE_PKG = files("sspx.engines.inference")
TASKS_JSON = ENGINE_PKG / "tasks.json"
CONFIG_JSON = ENGINE_PKG / "config.json"

RUNNERS: dict[str, Path] = {
    "frame_classification": Path(str(ENGINE_PKG / "run_frame_classification.py")),
}

_WIP_POINTER = {
    "frame_regression": (
        "frame regression inference not wired yet — see "
        "6_inference/64_frame_regression_inference-WIP.py and "
        "utils_frame_infer.py's QUADRANT guard for the port plan."
    ),
    "instance_classification": (
        "instance classification inference not wired yet — see "
        "6_inference/61_instance_classification_inference-WIP.py and "
        "utils_instance_infer.py's docstring for the port plan."
    ),
    "instance_regression": (
        "instance regression inference not wired yet — see "
        "6_inference/62_instance_regression_inference-WIP.py and "
        "utils_instance_infer.py's docstring for the port plan."
    ),
}


def _load_tasks() -> dict:
    # TASKS_JSON is importlib.resources Traversable, not pathlib.Path — use is_file().
    if not TASKS_JSON.is_file():
        raise FileNotFoundError(f"tasks file not found: {TASKS_JSON}")
    return json.loads(TASKS_JSON.read_text())


def _find_quadrant(task: str, tasks: dict) -> str:
    """Scan the four quadrants for a matching task key. Keys starting with
    '_' are documentation and are skipped."""
    matches: list[str] = []
    for quadrant, entries in tasks.items():
        if quadrant.startswith("_") or not isinstance(entries, dict):
            continue
        if task in entries and not task.startswith("_"):
            matches.append(quadrant)
    if not matches:
        known = sorted(
            k
            for q, v in tasks.items()
            if not q.startswith("_") and isinstance(v, dict)
            for k in v
            if not k.startswith("_")
        )
        raise ValueError(
            f"task {task!r} not found in {TASKS_JSON.name}. "
            f"Known tasks: {known}"
        )
    if len(matches) > 1:
        raise ValueError(
            f"task {task!r} is ambiguous — appears in quadrants {matches}. "
            "Rename one of the entries in 6_tasks.json."
        )
    return matches[0]


def list_tasks() -> dict[str, list[str]]:
    """Return a {quadrant: [task, ...]} map, skipping '_'-prefixed keys.
    Used by `sspx list targets` extensions and by the --help text."""
    tasks = _load_tasks()
    out: dict[str, list[str]] = {}
    for quadrant, entries in tasks.items():
        if quadrant.startswith("_") or not isinstance(entries, dict):
            continue
        out[quadrant] = sorted(k for k in entries if not k.startswith("_"))
    return out


def run_infer(
    task: str,
    *,
    mode: str | None = None,
    gpu: int | None = None,
    audio: str | None = None,
    model_name: str | None = None,
    run_name: str | None = None,
    session: str | None = None,
) -> int:
    """Dispatch one inference job. Returns the subprocess exit code."""
    tasks = _load_tasks()
    quadrant = _find_quadrant(task, tasks)

    if quadrant in _WIP_POINTER:
        raise NotImplementedError(_WIP_POINTER[quadrant])
    if quadrant not in RUNNERS:
        raise ValueError(
            f"quadrant {quadrant!r} has no dispatcher. "
            f"Known live quadrants: {sorted(RUNNERS)}"
        )

    runner = RUNNERS[quadrant]
    if not runner.exists():
        raise FileNotFoundError(f"runner not found: {runner}")

    argv: list[str] = [sys.executable, "-u", str(runner), "--task", task]
    if mode is not None:
        argv.extend(["--mode", mode])
    if audio is not None:
        argv.extend(["--audio_dir", audio])
    if model_name is not None:
        argv.extend(["--model_name", model_name])
    if run_name is not None:
        argv.extend(["--run_name", run_name])
    if session is not None:
        argv.extend(["--session", session])
    if gpu is not None:
        argv.append("--use_gpu")

    env = os.environ.copy()
    env.setdefault("CUDA_VISIBLE_DEVICES", "")
    if gpu is not None:
        env["SSPX_GPU_OVERRIDE"] = str(gpu)

    result = subprocess.run(argv, cwd=REPO_ROOT, env=env)
    return result.returncode
