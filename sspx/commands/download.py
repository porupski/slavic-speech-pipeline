"""sspx download — wrap chapter-1 download utilities.

version:  2026-12-22 14:05
author:   Ivan Porupski
changed:  Chunk 6 — wire the engine. Two sub-verbs (`clarin <key>`, `hf <repo>`),
          each with `--dry-run` and `--force`. Dispatches through
          sspx._legacy.download; writes a JSONL log next to the artifact.
"""
from __future__ import annotations

import typer

from sspx._legacy import download as _dl

download_app = typer.Typer(
    no_args_is_help=True,
    help="Download a corpus (CLARIN) or a model/dataset (HF).",
)


@download_app.command("clarin")
def clarin(
    key: str = typer.Argument(..., help="Registry key or shorthand (e.g. ParlaSpeech-HR-v4, ROG-Dialog-v2, ParlaSpeech-v4)."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Print the plan without touching disk."),
    force: bool = typer.Option(False, "--force", help="Re-download everything, even if on disk."),
) -> None:
    """Fetch a CLARIN corpus into data/raw/<key>/."""
    try:
        paths = _dl.download_clarin_dataset(key, dry_run=dry_run, force=force)
    except ValueError as exc:
        typer.echo(f"sspx download clarin: {exc}", err=True)
        raise typer.Exit(code=1)
    verb = "would write" if dry_run else "wrote"
    for p in paths:
        typer.echo(f"  {verb} {p.relative_to(_dl.REPO_ROOT)}")
    typer.echo(f"sspx download clarin: {len(paths)} file(s) {'planned' if dry_run else 'processed'} for {key}")


@download_app.command("hf")
def hf(
    repo: str = typer.Argument(..., help="HF repo id (e.g. facebook/wav2vec2-base, hf-internal-testing/tiny-random-wav2vec2)."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Print the plan without touching disk."),
    force: bool = typer.Option(False, "--force", help="Force re-download of every file in the snapshot."),
    repo_type: str = typer.Option("model", "--repo-type", help="model (default), dataset, or space."),
) -> None:
    """Fetch a HF snapshot into the project's shared HF cache (stock_models/hub)."""
    try:
        path = _dl.download_hf_repo(repo, dry_run=dry_run, force=force, repo_type=repo_type)
    except Exception as exc:
        typer.echo(f"sspx download hf: {exc.__class__.__name__}: {exc}", err=True)
        raise typer.Exit(code=1)
    verb = "would download" if dry_run else "snapshot at"
    rel = path.relative_to(_dl.REPO_ROOT) if path.is_absolute() and _dl.REPO_ROOT in path.parents else path
    typer.echo(f"sspx download hf: {verb} {rel}")
