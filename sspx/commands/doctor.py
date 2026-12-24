"""sspx doctor — health check the environment.

version:  2026-12-24
author:   Ivan Porupski
changed:  Chunk 14.5 — swap the `parent.parent.parent` REPO_ROOT constant for
          `resolve_repo_root()` so doctor works under a wheel install too.
          Add `_check_run_root` so a user can see where runs/ will land (and
          whether SSPX_RUN_ROOT is the source).
          Chunk 14.1 polish — add TOOL_TIMEOUT_S (120 s) to _run_tool so
          _check_links and _check_symlinks cannot hang indefinitely on a
          large data/ tree. Previous build hung after the links check on
          gpu2 and never ran _check_engines_tree.

Runs eleven checks and prints one line per check. Exits 0 if all pass, 1 if
any fail. The pointer convention for ${PACK_PATH} / ${ICM_REF} lives in
.local/paths.md (gitignored); see .local/paths.md.example for the format.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import typer

from sspx._legacy.paths import resolve_repo_root, resolve_run_root, run_root_source

REPO_ROOT = resolve_repo_root()
SSP_ENVS = ("ssp", "ssp-cuda")
PATHS_FILE = REPO_ROOT / ".local" / "paths.md"
WRITABLE_DIRS = ("data", "runs", "models", "stock_models")
DISK_MIN_GB = 20
ENGINE_SUBPKGS = (
    "env_setup", "data_prep", "instance_models", "frame_models", "inference",
)
TOOL_TIMEOUT_S = 120


def _emit(ok: bool, msg: str, fix: str | None = None) -> bool:
    tag = "PASS" if ok else "FAIL"
    typer.echo(f"{tag} {msg}")
    if not ok and fix:
        typer.echo(f"     fix: {fix}")
    return ok


def _check_ssp_env() -> bool:
    exe = sys.executable
    for env_name in SSP_ENVS:
        if f"/envs/{env_name}/" in exe:
            return _emit(True, f"{env_name} env active ({exe})")
    return _emit(
        False,
        f"ssp env not active (python is {exe})",
        f"mamba activate ssp  # or ssp-cuda",
    )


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


def _check_pointers() -> bool:
    if not PATHS_FILE.exists():
        return _emit(
            False,
            ".local/paths.md missing",
            "cp .local/paths.md.example .local/paths.md && edit it",
        )
    pointers = _read_paths_md()
    ok = True
    for key in ("PACK_PATH", "ICM_REF"):
        value = pointers.get(key)
        if not value:
            ok = _emit(
                False,
                f"{key} not set in .local/paths.md",
                f"add `{key}=/abs/path/...` to .local/paths.md",
            ) and ok
            continue
        path = Path(value)
        if not path.is_dir():
            ok = _emit(
                False,
                f"{key}={value} is not a directory",
                f"point {key} at an existing directory",
            ) and ok
            continue
        _emit(True, f"{key} resolves ({path})")
    return ok


def _check_cuda_env() -> bool:
    raw = os.environ.get("CUDA_VISIBLE_DEVICES")
    if raw is None:
        return _emit(True, "CUDA_VISIBLE_DEVICES unset")
    if raw == "":
        return _emit(True, 'CUDA_VISIBLE_DEVICES=""')
    return _emit(
        False,
        f"CUDA_VISIBLE_DEVICES={raw!r} (must be empty or unset at process start)",
        "unset CUDA_VISIBLE_DEVICES  # GPU opts in through --gpu N",
    )


def _check_dirs() -> bool:
    ok = True
    for name in WRITABLE_DIRS:
        path = REPO_ROOT / name
        if not path.is_dir():
            ok = _emit(
                False,
                f"{name}/ missing",
                f"mkdir -p {path}",
            ) and ok
            continue
        if not os.access(path, os.W_OK):
            ok = _emit(
                False,
                f"{name}/ not writable",
                f"chmod u+w {path}",
            ) and ok
            continue
        _emit(True, f"{name}/ exists and writable")
    return ok


def _check_torch() -> bool:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    try:
        import torch
    except ImportError as exc:
        return _emit(
            False,
            f"torch not importable ({exc.__class__.__name__})",
            "pip install torch  # match the ssp env pin",
        )
    return _emit(True, f"torch {torch.__version__} importable")


def _check_gpu_count() -> bool:
    try:
        result = subprocess.run(
            ["nvidia-smi", "-L"],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return _emit(True, "nvidia-smi not on PATH (CPU-only box)")
    if result.returncode != 0:
        return _emit(
            False,
            f"nvidia-smi failed (rc={result.returncode})",
            "check NVIDIA driver install",
        )
    lines = [line for line in result.stdout.splitlines() if line.strip().startswith("GPU ")]
    return _emit(True, f"{len(lines)} GPU(s) visible to nvidia-smi")


def _check_disk() -> bool:
    ok = True
    for name in WRITABLE_DIRS:
        path = REPO_ROOT / name
        if not path.is_dir():
            continue
        free_gb = shutil.disk_usage(path).free / (1024 ** 3)
        if free_gb < DISK_MIN_GB:
            ok = _emit(
                False,
                f"{name}/ has {free_gb:.1f} GB free (< {DISK_MIN_GB} GB)",
                f"free disk on the filesystem holding {path}",
            ) and ok
        else:
            _emit(True, f"{name}/ has {free_gb:.1f} GB free")
    return ok


def _run_tool(script: str) -> tuple[bool, str]:
    path = REPO_ROOT / "_tools" / script
    if not path.exists():
        return False, f"_tools/{script} not found"
    try:
        result = subprocess.run(
            [sys.executable, str(path)],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=TOOL_TIMEOUT_S,
        )
    except subprocess.TimeoutExpired:
        return False, f"timed out after {TOOL_TIMEOUT_S}s"
    stdout = (result.stdout or "").strip().splitlines()
    tail = stdout[-1] if stdout else ((result.stderr or "").strip().splitlines()[-1:] or [""])[0]
    tail_line = tail if isinstance(tail, str) else ""
    return result.returncode == 0, tail_line


def _check_links() -> bool:
    ok, tail = _run_tool("links.py")
    if ok:
        return _emit(True, f"_tools/links.py OK — {tail}")
    return _emit(
        False,
        f"_tools/links.py failed — {tail}",
        "python _tools/links.py  # see the full failure list",
    )


def _check_symlinks() -> bool:
    ok, tail = _run_tool("symlinks.py")
    if ok:
        return _emit(True, f"_tools/symlinks.py OK — {tail}")
    return _emit(
        False,
        f"_tools/symlinks.py reported broken links — {tail}",
        "python _tools/symlinks.py  # see which symlinks are broken",
    )


def _check_run_root() -> bool:
    """Print the resolved run root and whether SSPX_RUN_ROOT drives it.

    Chunk 14.5. The run root is `SSPX_RUN_ROOT` when set, else `<repo>/runs`,
    else `<cwd>/runs` under a wheel install. The check PASSes when the parent
    of the resolved root exists and is writable — the run root itself is
    created lazily by the first `sspx train` / `sspx run tasklist`.
    """
    run_root = resolve_run_root()
    source = run_root_source()
    parent = run_root.parent
    if not parent.is_dir():
        return _emit(
            False,
            f"run root parent missing: {parent} (SSPX_RUN_ROOT={source})",
            f"mkdir -p {parent}  # or unset SSPX_RUN_ROOT",
        )
    if not os.access(parent, os.W_OK):
        return _emit(
            False,
            f"run root parent not writable: {parent}",
            f"chmod u+w {parent}",
        )
    return _emit(True, f"run root → {run_root}  (source: {source})")


def _check_engines_tree() -> bool:
    import importlib
    missing: list[str] = []
    for sub in ENGINE_SUBPKGS:
        try:
            importlib.import_module(f"sspx.engines.{sub}")
        except ImportError:
            missing.append(sub)
    if not missing:
        return _emit(True, f"sspx.engines tree importable ({', '.join(ENGINE_SUBPKGS)})")
    return _emit(
        False,
        f"sspx.engines sub-packages missing: {', '.join(missing)}",
        "reinstall sspx (pip install -e .)  # engines scaffold landed in Chunk 14.1",
    )


def doctor() -> None:
    """Health check the slavic-speech-pipeline environment."""
    checks = (
        _check_ssp_env,
        _check_pointers,
        _check_cuda_env,
        _check_dirs,
        _check_torch,
        _check_gpu_count,
        _check_disk,
        _check_links,
        _check_symlinks,
        _check_run_root,
        _check_engines_tree,
    )
    results = [check() for check in checks]
    passed = sum(1 for r in results if r)
    total = len(results)
    typer.echo(f"doctor: {passed}/{total} checks passed")
    raise typer.Exit(code=0 if passed == total else 1)
