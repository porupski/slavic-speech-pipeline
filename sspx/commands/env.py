"""sspx env — print resolved paths and env state, and create the conda env.

version:  2026-12-24
author:   Ivan Porupski
changed:  Chunk 15.2 — env becomes a Typer sub-app. The no-subcommand path
          keeps the existing `sspx env` behavior (print paths); the new
          `sspx env new <cpu|cuda>` verb creates the ssp conda env from
          the bundled yaml via mamba / micromamba.
          Chunk 14.5 — swap REPO_ROOT to resolve_repo_root() (wheel install
          works); print the resolved run root and its source so a user sees
          whether SSPX_RUN_ROOT is active.
          Chunk 5b — add env command. Full config.py-driven printout defers to Chunk 8.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from importlib.resources import as_file, files
from pathlib import Path

import typer

from sspx._legacy.paths import resolve_repo_root, resolve_run_root, run_root_source

REPO_ROOT = resolve_repo_root()
PATHS_FILE = REPO_ROOT / ".local" / "paths.md"
REPO_DIRS = ("data", "runs", "models", "stock_models")

_FLAVOR_DEFAULT_NAME = {"cpu": "ssp", "cuda": "ssp-cuda"}


env_app = typer.Typer(
    no_args_is_help=False,
    help="Print resolved paths and env state; create the ssp conda env.",
)


# --------------------------------------------------------------------------- #
# sspx env  (no subcommand)
# --------------------------------------------------------------------------- #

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


def _print_env_state() -> None:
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


# Legacy alias — older cli.py registered `env` as a bare command. Keep so
# `from sspx.commands.env import env` still works for any external caller.
def env() -> None:
    """Print resolved paths and env state. Full config dump lands in Chunk 8."""
    _print_env_state()


@env_app.callback(invoke_without_command=True)
def _env_root(ctx: typer.Context) -> None:
    """Default verb — print resolved paths and env state."""
    if ctx.invoked_subcommand is None:
        _print_env_state()


# --------------------------------------------------------------------------- #
# sspx env new <flavor>
# --------------------------------------------------------------------------- #

def _resolve_env_manager() -> str | None:
    """Return the first env-manager command found, or None.

    Order mirrors `0_env_setup/setup_env_cpu.sh`: mamba, then micromamba,
    then `$MAMBA_EXE`.
    """
    for candidate in ("mamba", "micromamba"):
        if shutil.which(candidate):
            return candidate
    mamba_exe = os.environ.get("MAMBA_EXE")
    if mamba_exe and Path(mamba_exe).is_file() and os.access(mamba_exe, os.X_OK):
        return mamba_exe
    return None


def _print_miniforge_hint() -> None:
    typer.echo("Neither mamba nor micromamba found on PATH.", err=True)
    typer.echo("", err=True)
    typer.echo("Install Miniforge (bundles mamba):", err=True)
    typer.echo("  curl -L https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh -o miniforge.sh", err=True)
    typer.echo('  bash miniforge.sh -b -p "${HOME}/miniforge3"', err=True)
    typer.echo('  source "${HOME}/miniforge3/etc/profile.d/conda.sh"', err=True)
    typer.echo('  source "${HOME}/miniforge3/etc/profile.d/mamba.sh"', err=True)
    typer.echo("  (Add the two source lines to ~/.bashrc for persistence.)", err=True)
    typer.echo("", err=True)
    typer.echo("Or expose an existing micromamba via PATH or MAMBA_EXE.", err=True)


def _env_exists(manager: str, name: str) -> bool:
    try:
        result = subprocess.run(
            [manager, "env", "list"],
            capture_output=True, text=True, timeout=30,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False
    if result.returncode != 0:
        return False
    for line in result.stdout.splitlines():
        parts = line.split()
        if parts and parts[0] == name:
            return True
    return False


@env_app.command("new")
def new(
    flavor: str = typer.Argument(..., help="Env flavor: cpu or cuda."),
    name: str = typer.Option(
        "", "--name",
        help="Env name. Defaults: ssp (cpu), ssp-cuda (cuda).",
    ),
    force: bool = typer.Option(
        False, "--force",
        help="Remove the env first if it already exists.",
    ),
    dry_run: bool = typer.Option(
        False, "--dry-run",
        help="Print the resolved manager + yaml + command without running it.",
    ),
) -> None:
    """Create the ssp conda env from the bundled yaml.

    Shells out to the first available env manager (mamba > micromamba >
    $MAMBA_EXE). The yaml is bundled with the sspx wheel, so this works
    from a bare `pip install sspx`.
    """
    if flavor not in _FLAVOR_DEFAULT_NAME:
        typer.echo(
            f"sspx env new: flavor must be 'cpu' or 'cuda', got {flavor!r}",
            err=True,
        )
        raise typer.Exit(code=2)

    env_name = name or _FLAVOR_DEFAULT_NAME[flavor]
    manager = _resolve_env_manager()
    if manager is None:
        _print_miniforge_hint()
        raise typer.Exit(code=1)

    yaml_resource = files("sspx.engines.env_setup") / f"ssp_{flavor}.yaml"
    with as_file(yaml_resource) as yaml_path:
        typer.echo(f"→ Using: {manager}")
        typer.echo(f"→ Yaml:  {yaml_path}")

        if dry_run:
            cmd = [manager, "env", "create", "-y", "-n", env_name, "-f", str(yaml_path)]
            typer.echo(f"→ Would run: {' '.join(cmd)}")
            return

        if _env_exists(manager, env_name):
            if not force:
                typer.echo(
                    f"Env {env_name!r} already exists. Use --force to recreate.",
                    err=True,
                )
                raise typer.Exit(code=1)
            typer.echo(f"→ Removing existing {env_name!r} env (--force) …")
            rc = subprocess.run(
                [manager, "env", "remove", "-n", env_name, "-y"]
            ).returncode
            if rc != 0:
                typer.echo(f"env remove failed (exit {rc}).", err=True)
                raise typer.Exit(code=rc)

        typer.echo(f"→ Creating {env_name!r} from {yaml_path.name} …")
        typer.echo("   Environment creates can take 3 to 10 minutes.")
        rc = subprocess.run(
            [manager, "env", "create", "-y", "-n", env_name, "-f", str(yaml_path)]
        ).returncode
        if rc != 0:
            typer.echo(f"env create failed (exit {rc}).", err=True)
            raise typer.Exit(code=rc)

    typer.echo("")
    typer.echo("Done. To activate and install sspx into the env:")
    typer.echo(f"   {manager} activate {env_name}")
    typer.echo("   pip install sspx")
