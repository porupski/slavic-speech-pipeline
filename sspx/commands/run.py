"""sspx run — sweep a tasklist by dispatching rows through the Chunk-8 shims.

version:  2026-12-25
author:   Ivan Porupski
changed:  Chunk 16 — `--list-dir` replaced by `--session` / `-s`. Full mode
          now requires an existing session (create with `sspx session new`).
          Test/demo modes stay flat under runs/{mode}/.
          Chunk 9 — initial wiring with --dry-run / --limit / --gpu / --mode
          / --engine / --list-dir.
"""
from __future__ import annotations

from pathlib import Path

import typer

from sspx._legacy import tasklist as _tasklist

run_app = typer.Typer(
    no_args_is_help=True,
    help="Sweep a tasklist through the training runners.",
)


def _check_mode(mode: str | None) -> None:
    if mode is not None and mode not in ("test", "demo", "full"):
        typer.echo(f"sspx run: --mode must be test|demo|full, got {mode!r}", err=True)
        raise typer.Exit(code=2)


def _check_engine(engine: str | None) -> None:
    if engine is not None and engine not in ("instance", "frame"):
        typer.echo(f"sspx run: --engine must be instance|frame, got {engine!r}", err=True)
        raise typer.Exit(code=2)


@run_app.command("tasklist")
def tasklist(
    path: Path = typer.Argument(None, help="Path to tasklist JSON. Default: ./task_list.json in the current folder."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Print the planned tasks + exit."),
    limit: int = typer.Option(None, "--limit", help="Run only the first N tasks (smoke test)."),
    gpu: int = typer.Option(None, "--gpu", help="Arm physical GPU N. Omit = CPU."),
    mode: str = typer.Option(None, "--mode", "-m", help="test | demo | full. Overrides each row's run_mode."),
    engine: str = typer.Option(None, "--engine", help="instance | frame. Default: auto-detect from cwd (4_instance_models/ or 5_frame_models/)."),
    session: str = typer.Option(None, "--session", "-s", help="Session idx or name. Required in full mode. Create with `sspx session new`."),
    redo: list[str] = typer.Option(
        None, "--redo",
        help="Force-rerun one or more task labels. Repeat the flag or comma-separate. "
             "Wipes the row's folder + sentinel + CSV entry; the row then runs fresh. "
             "Unlisted rows still SKIP on their sentinel.",
    ),
    redo_all: bool = typer.Option(
        False, "--redo-all",
        help="Force-rerun every task in the list. Wipes every row folder + sentinel. "
             "Mutually exclusive with --redo.",
    ),
) -> None:
    """Run a tasklist end to end. Writes task_list_summary.csv after every row."""
    _check_mode(mode)
    _check_engine(engine)
    if redo and redo_all:
        typer.echo("sspx run tasklist: --redo and --redo-all are mutually exclusive.", err=True)
        raise typer.Exit(code=2)

    try:
        resolved_engine = _tasklist._detect_engine(engine, Path.cwd())
    except ValueError as exc:
        typer.echo(f"sspx run tasklist: {exc}", err=True)
        raise typer.Exit(code=2)

    tasks_path = path if path is not None else Path("task_list.json")
    if not tasks_path.is_absolute():
        tasks_path = (Path.cwd() / tasks_path).resolve()

    redo_labels: set[str] = set()
    if redo:
        for token in redo:
            for part in token.split(","):
                part = part.strip()
                if part:
                    redo_labels.add(part)

    try:
        rc = _tasklist.run_tasklist(
            tasks_path,
            engine=resolved_engine,
            mode=mode,
            gpu=gpu,
            dry_run=dry_run,
            limit=limit,
            session=session,
            redo_labels=redo_labels or None,
            redo_all=redo_all,
        )
    except (FileNotFoundError, ValueError) as exc:
        typer.echo(f"sspx run tasklist: {exc}", err=True)
        raise typer.Exit(code=1)
    raise typer.Exit(code=rc)
