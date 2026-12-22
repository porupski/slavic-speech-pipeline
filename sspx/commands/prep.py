"""sspx prep — wrap chapter-1 prep notebooks under one verb.

version:  2026-12-22 14:20
author:   Ivan Porupski
changed:  Chunk 7 — wire the engine. `dataset <key> [--mode test|demo|full]`
          dispatches to sspx._legacy.prep. TODO: expose per-dataset knobs
          (lang, version, num_workers, ...) if a tuning use case arises.
"""
from __future__ import annotations

import typer

from sspx._legacy import prep as _prep

prep_app = typer.Typer(
    no_args_is_help=True,
    help="Prep a corpus to canonical JSONL + 16 kHz WAV.",
)


@prep_app.command("dataset")
def dataset(
    key: str = typer.Argument(..., help=f"Dataset key. One of: {', '.join(_prep.dataset_keys())}."),
    mode: str = typer.Option("full", "--mode", help="test | demo | full. Honored by rog-art, rog-dia, parlaspeech."),
) -> None:
    """Prep one dataset by key."""
    if mode not in ("test", "demo", "full"):
        typer.echo(f"sspx prep dataset: --mode must be test|demo|full, got {mode!r}", err=True)
        raise typer.Exit(code=2)
    try:
        rc = _prep.run_prep(key, mode=mode)
    except (ValueError, FileNotFoundError) as exc:
        typer.echo(f"sspx prep dataset: {exc}", err=True)
        raise typer.Exit(code=1)
    raise typer.Exit(code=rc)
