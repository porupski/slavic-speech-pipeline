"""sspx._legacy.snapshots — per-run reproducibility snapshots + phase sentinels.

version:  2026-12-23
author:   Ivan Porupski
changed:  Chunk 12 — fingerprint every run folder (config_snapshot.json,
          env_snapshot.txt, sspx_version.txt) and mark phase completion with
          a .done_<phase> sentinel. sspx._legacy.tasklist uses the sentinel
          for sweep-resume skip semantics.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from dataclasses import asdict, is_dataclass
from datetime import datetime
from pathlib import Path

import sspx

# Cache pip freeze for the lifetime of the process — a tasklist sweep's rows
# all see the same env, so re-running pip freeze per row wastes ~1 s each.
_PIP_FREEZE_CACHE: str | None = None

# Root of the git repo — snapshots.py lives at <repo>/sspx/_legacy/snapshots.py.
_REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def _pip_freeze() -> str:
    global _PIP_FREEZE_CACHE
    if _PIP_FREEZE_CACHE is None:
        try:
            out = subprocess.run(
                [sys.executable, "-m", "pip", "freeze"],
                capture_output=True, text=True, check=False, timeout=30,
            )
            _PIP_FREEZE_CACHE = out.stdout or ""
        except Exception as exc:
            _PIP_FREEZE_CACHE = f"# pip freeze failed: {type(exc).__name__}: {exc}\n"
    return _PIP_FREEZE_CACHE


def _sspx_version_lines() -> list[str]:
    lines = [f"sspx {getattr(sspx, '__version__', 'unknown')}"]
    try:
        sha = subprocess.run(
            ["git", "-C", str(_REPO_ROOT), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True, timeout=5,
        ).stdout.strip()
        lines.append(f"git {sha}")
        unstaged = subprocess.run(
            ["git", "-C", str(_REPO_ROOT), "diff", "--quiet"],
            capture_output=True, timeout=5,
        ).returncode != 0
        staged = subprocess.run(
            ["git", "-C", str(_REPO_ROOT), "diff", "--cached", "--quiet"],
            capture_output=True, timeout=5,
        ).returncode != 0
        lines.append("dirty" if (unstaged or staged) else "")
    except Exception:
        lines.append("git unavailable")
        lines.append("")
    return lines


def write_env_snapshot(run_dir: Path) -> None:
    (Path(run_dir) / "env_snapshot.txt").write_text(_pip_freeze())


def write_sspx_version(run_dir: Path) -> None:
    (Path(run_dir) / "sspx_version.txt").write_text(
        "\n".join(_sspx_version_lines()) + "\n")


def write_config_snapshot(run_dir: Path, cfg,
                          *, raw_config: dict | None = None,
                          config_path: str | Path | None = None) -> None:
    """resolved cfg + raw file + task row + env vars + run_mode.

    Enough to replay the config layering by hand. For per-field provenance
    you would need to instrument apply_mode across all three chapters — a
    future chunk if the MVP proves too thin.
    """
    if raw_config is None and config_path is not None:
        try:
            raw_config = json.loads(Path(config_path).read_text())
        except Exception as exc:
            raw_config = {"_error": f"{type(exc).__name__}: {exc}"}

    task_row: dict | None = None
    _task = os.environ.get("SSPX_TASK_JSON")
    if _task:
        try:
            task_row = json.loads(_task)
        except Exception:
            task_row = {"_raw": _task}

    env_vars = {k: v for k, v in os.environ.items()
                if k.startswith("SSPX_") or k == "CUDA_VISIBLE_DEVICES"}

    resolved = asdict(cfg) if is_dataclass(cfg) else dict(cfg)
    snapshot = {
        "resolved": resolved,
        "raw_file": raw_config,
        "task_row": task_row,
        "env":      env_vars,
        "run_mode": getattr(cfg, "run_mode", None),
    }
    (Path(run_dir) / "config_snapshot.json").write_text(
        json.dumps(snapshot, indent=2, default=str))


def write_run_snapshots(run_dir: Path, cfg,
                        *, raw_config: dict | None = None,
                        config_path: str | Path | None = None) -> None:
    """Write all three per-run fingerprint files. Call once per run_dir, right
    after the directory exists. Safe to call again — it overwrites."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    write_config_snapshot(run_dir, cfg, raw_config=raw_config, config_path=config_path)
    write_env_snapshot(run_dir)
    write_sspx_version(run_dir)


def write_done_sentinel(run_dir: Path, phase: str,
                        *, exit_code: int = 0,
                        started_at: float | None = None) -> None:
    """Write run_dir/.done_<phase> with a one-line JSON payload.

    Call only on successful completion — a missing sentinel is the "re-run
    me" signal used by sspx._legacy.tasklist skip semantics.
    """
    payload: dict = {
        "finished":  datetime.now().isoformat(timespec="seconds"),
        "exit_code": exit_code,
    }
    if started_at is not None:
        payload["elapsed_s"] = round(time.time() - started_at, 1)
    (Path(run_dir) / f".done_{phase}").write_text(
        json.dumps(payload) + "\n")


def done_sentinel_exists(run_dir: Path, phase: str) -> bool:
    return (Path(run_dir) / f".done_{phase}").exists()
