"""sspx env — print resolved paths and env state.

version:  2026-12-24
author:   Ivan Porupski
changed:  Chunk 14.5 — swap REPO_ROOT to resolve_repo_root() (wheel install
          works); print the resolved run root and its source so a user sees
          whether SSPX_RUN_ROOT is active.
          Chunk 5b — add env command. Full config.py-driven printout defers to Chunk 8.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import typer

from sspx._legacy.paths import resolve_repo_root, resolve_run_root, run_root_source

REPO_ROOT = resolve_repo_root()
PATHS_FILE = REPO_ROOT / ".local" / "paths.md"
REPO_DIRS = ("data", "runs", "models", "stock_models")


def _read_paths_md() -> dict[str, str]:
    if not PATHS_FILE.exists():
        return {}
    out: dict[str, str] = {}
    for raw in PATHS_FILE.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        out[key.strip()] = value.strip()
    return out


def env() -> None:
    """Print resolved paths and env state. Full config dump lands in Chunk 8."""
    pointers = _read_paths_md()
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    typer.echo(f"python         {sys.executable}")
    typer.echo(f"REPO_ROOT      {REPO_ROOT}")
    typer.echo(f"PACK_PATH      {pointers.get('PACK_PATH', '(not set)')}")
    typer.echo(f"ICM_REF        {pointers.get('ICM_REF', '(not set)')}")
    for name in REPO_DIRS:
        path = REPO_ROOT / name
        mark = "exists" if path.is_dir() else "MISSING"
        typer.echo(f"{name:<15}{path}  [{mark}]")
    run_root = resolve_run_root()
    typer.echo(f"run_root       {run_root}  (source: {run_root_source()})")
    typer.echo(f"CUDA_VISIBLE_DEVICES  {'(unset)' if cvd is None else repr(cvd)}")
