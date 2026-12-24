"""sspx prep — wrap chapter-1 prep notebooks under one verb.

version:  2026-12-24
author:   Ivan Porupski
changed:  Chunk 15.2.6 — replace --mode with --dry-run; embed key list in
          group-level help so `sspx prep --help` shows available datasets.
          Chunk 7 — wire the engine. `dataset <key>` dispatches to
          sspx._legacy.prep.
"""
from __future__ import annotations

import typer

from sspx._legacy import prep as _prep

_KEYS = ", ".join(_prep.dataset_keys())

prep_app = typer.Typer(
    no_args_is_help=True,
    help=(
        "Prep a corpus to canonical JSONL + 16 kHz WAV.\n\n"
        f"Available keys: {_KEYS}"
    ),
)


@prep_app.command("dataset")
def dataset(
    key: str = typer.Argument(..., help=f"Dataset key. One of: {_KEYS}."),
    dry_run: bool = typer.Option(
        False, "--dry-run",
        help="Print the script that would run without executing it.",
    ),
) -> None:
    """Prep one dataset by key."""
    try:
        rc = _prep.run_prep(key, dry_run=dry_run)
    except (ValueError, FileNotFoundError) as exc:
        typer.echo(f"sspx prep dataset: {exc}", err=True)
        raise typer.Exit(code=1)
    raise typer.Exit(code=rc)
