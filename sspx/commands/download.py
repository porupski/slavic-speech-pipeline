"""sspx download — stub.

version:  2026-12-22 13:35
author:   Ivan Porupski
changed:  Chunk 4b — scaffold. Wires in Chunk 6 (wrap chapter-1 download utilities).
"""
import typer


def hf(repo: str) -> None:
    """Fetch a Hugging Face artifact. (Chunk 6)"""
    typer.echo("sspx download hf: stub. Lands in Chunk 6.", err=True)
    raise typer.Exit(code=2)


def clarin(key: str) -> None:
    """Fetch a CLARIN corpus. (Chunk 6)"""
    typer.echo("sspx download clarin: stub. Lands in Chunk 6.", err=True)
    raise typer.Exit(code=2)
