"""sspx list — discovery: targets, tasklists, runs.

version:  2026-12-22 13:35
author:   Ivan Porupski
changed:  Chunk 5b — add list engine (targets via ast walk, tasklists by glob, runs by mtime).
"""
from __future__ import annotations

import ast
import json
from pathlib import Path

import typer

REPO_ROOT = Path(__file__).resolve().parent.parent.parent

LEGACY_ENGINES = {
    "instance": REPO_ROOT / "4_instance_models" / "utils_instance_train.py",
    "frame": REPO_ROOT / "5_frame_models" / "utils_frame_train.py",
}

TASKLIST_GLOBS = (
    "task_list*.json",
    "4_instance_models/task_list*.json",
    "5_frame_models/task_list*.json",
)

RUNS_DIR = REPO_ROOT / "runs"

list_cmd = typer.Typer(no_args_is_help=True, help="List targets, tasklists, or recent runs.")


def _targets_from_file(path: Path) -> list[str]:
    """Walk the AST and collect every string key assigned to TARGETS[...] or in a top-level TARGETS = {...} literal."""
    if not path.exists():
        return []
    tree = ast.parse(path.read_text(encoding="utf-8"))
    keys: set[str] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Subscript)
            and isinstance(node.targets[0].value, ast.Name)
            and node.targets[0].value.id in ("TARGETS", "targets")
            and isinstance(node.targets[0].slice, ast.Constant)
            and isinstance(node.targets[0].slice.value, str)
        ):
            keys.add(node.targets[0].slice.value)
        if (
            isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "TARGETS" for t in node.targets)
            and isinstance(node.value, ast.Dict)
        ):
            for k in node.value.keys:
                if isinstance(k, ast.Constant) and isinstance(k.value, str):
                    keys.add(k.value)
    return sorted(keys)


@list_cmd.command("targets")
def targets() -> None:
    """Print every known training target, grouped by instance vs frame."""
    empty = True
    for family, path in LEGACY_ENGINES.items():
        names = _targets_from_file(path)
        typer.echo(f"{family} ({len(names)} targets, from {path.relative_to(REPO_ROOT)}):")
        for name in names:
            typer.echo(f"  {name}")
            empty = False
        if not names:
            typer.echo("  (none found — ast walk returned zero keys)")
    if empty:
        raise typer.Exit(code=1)


@list_cmd.command("tasklists")
def tasklists() -> None:
    """Print every task_list*.json found in the standard locations."""
    found: list[Path] = []
    for pattern in TASKLIST_GLOBS:
        found.extend(sorted(REPO_ROOT.glob(pattern)))
    if not found:
        typer.echo("(no tasklists found)")
        raise typer.Exit(code=1)
    for path in found:
        try:
            rows = json.loads(path.read_text(encoding="utf-8"))
            n = len(rows) if isinstance(rows, list) else "?"
        except Exception as exc:
            n = f"unreadable: {exc.__class__.__name__}"
        typer.echo(f"  {path.relative_to(REPO_ROOT)}  rows={n}")


@list_cmd.command("runs")
def runs(n: int = typer.Option(5, "--n", help="How many most-recent runs to list.")) -> None:
    """Print the N most recent run folders under runs/."""
    if not RUNS_DIR.exists():
        typer.echo("runs/ does not exist")
        raise typer.Exit(code=1)
    children = [p for p in RUNS_DIR.iterdir() if p.is_dir()]
    if not children:
        typer.echo("runs/ is empty")
        return
    children.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    for path in children[:n]:
        typer.echo(f"  {path.relative_to(REPO_ROOT)}")
