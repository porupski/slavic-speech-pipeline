"""sspx new — stub (deferred).

version:  2026-12-22 13:35
author:   Ivan Porupski
changed:  Chunk 4b — scaffold. Intent: scaffold a new tasklist / config / dataset.
          Scope not yet pinned; wires in a later chunk.
"""
import typer


def new(what: str) -> None:
    """Scaffold a new something (likely tasklist / config / dataset)."""
    typer.echo("sspx new: stub. Scope deferred.", err=True)
    raise typer.Exit(code=2)
