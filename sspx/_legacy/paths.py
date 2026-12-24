"""sspx._legacy.paths — resolve repo root and run root for both repo clones
and wheel installs.

version:  2026-12-24
author:   Ivan Porupski
changed:  Chunk 14.5 — new file. Centralises the "find the repo root" walk
          used by every dispatcher + doctor, and adds SSPX_RUN_ROOT override
          for the runs/ tree. Under a wheel install, `__file__` sits inside
          site-packages/, so the old `parent.parent.parent` constant would
          point at site-packages/ — broken. The resolver walks up for repo
          markers; if none are found, it falls back to the user's CWD.
"""
from __future__ import annotations

import os
from pathlib import Path


def resolve_repo_root(start: Path | None = None) -> Path:
    """Walk up from `start` (default: this file) looking for repo markers.

    Markers, in order:
      1. A `0_env_setup/` directory (present on the legacy chapter tree).
      2. A `README.md` next to a `data/` directory (sspx-era layout).

    Falls back to `Path.cwd()` when no marker is found — the expected case
    under a wheel install where the user runs `sspx` from an arbitrary
    working directory.
    """
    here = (start or Path(__file__).resolve()).resolve()
    for p in [here] + list(here.parents):
        if (p / "0_env_setup").is_dir():
            return p
        if (p / "README.md").is_file() and (p / "data").is_dir():
            return p
    return Path.cwd().resolve()


def resolve_run_root() -> Path:
    """Where sspx writes `runs/`. Honored by every dispatcher + engine.

    - `SSPX_RUN_ROOT` env var takes precedence when set and non-empty.
      `~` and relative paths are expanded.
    - Otherwise, `resolve_repo_root() / "runs"`.

    Returns an absolute Path. The directory is NOT created here.
    """
    override = os.environ.get("SSPX_RUN_ROOT")
    if override:
        return Path(override).expanduser().resolve()
    return (resolve_repo_root() / "runs").resolve()


def run_root_source() -> str:
    """Return 'SSPX_RUN_ROOT' when the env var is set, else 'repo-root' or
    'CWD' depending on how resolve_repo_root() landed. For sspx doctor."""
    if os.environ.get("SSPX_RUN_ROOT"):
        return "SSPX_RUN_ROOT"
    repo = resolve_repo_root()
    return "repo-root" if (repo / "data").is_dir() or (repo / "0_env_setup").is_dir() else "CWD"
