"""sspx session — manage persistent, indexed training sessions.

version:  2026-12-25
author:   Ivan Porupski
changed:  Chunk 16 — new verb group. Five sub-verbs: new / list / show / rm /
          nuke. Replaces the old "timestamped tasklist root" + "auto dataset
          name session" pair with one indexed object tracked in
          runs/_sessions.json.

Usage:
  sspx session new NAME --engine {frame,instance}
  sspx session list
  sspx session show IDX|NAME
  sspx session rm   IDX|NAME         # soft; idx stays taken, row stays visible
  sspx session nuke IDX|NAME [--yes] # hard; row removed, idx reusable, no history

Design notes:
  - rm keeps history. nuke is when you don't want history — the row is gone, the
    idx is free to reuse, no strikethrough trail. Say so in the nuke prompt.
  - One engine per session, locked at new.
  - Soft-deleted sessions render struck-through in `list`; their idx never comes
    back. Nuked sessions never appear in `list`.
"""
from __future__ import annotations

import typer

from sspx.sessions import (
    Registry,
    RegistryError,
    dir_size_bytes,
    human_bytes,
    session_dir,
)


session_app = typer.Typer(
    no_args_is_help=True,
    help="Manage persistent, indexed training sessions.",
)


def _registry() -> Registry:
    try:
        return Registry().load()
    except RegistryError as exc:
        typer.echo(f"sspx session: {exc}", err=True)
        raise typer.Exit(code=1)


@session_app.command("new")
def new(
    name: str = typer.Argument(..., help="Session name (letters, digits, _ or -; not purely numeric)."),
    engine: str = typer.Option(..., "--engine", "-e", help="instance | frame. Locked at creation."),
) -> None:
    """Allocate the next free index and create a new open session."""
    reg = _registry()
    try:
        sess = reg.new(name, engine)
    except RegistryError as exc:
        typer.echo(f"sspx session new: {exc}", err=True)
        raise typer.Exit(code=1)
    typer.echo(f"→ Session #{sess.idx} ({sess.name}) — engine={sess.engine}")
    typer.echo(f"   folder: {session_dir(sess)}")


@session_app.command("list")
def list_cmd() -> None:
    """Show every session in the registry. Deleted rows render struck-through."""
    reg = _registry()
    sessions = reg.list_all()
    if not sessions:
        typer.echo("(no sessions — `sspx session new NAME --engine ...` to create one)")
        return

    typer.echo(f"{'idx':>4}  {'engine':<9}  {'status':<8}  {'created':<19}  name")
    typer.echo("─" * 70)
    for s in sessions:
        name = s.name
        if s.status == "deleted":
            name = _strikethrough(name)
        elif s.status == "done":
            name = typer.style(name, fg="green", bold=True)
        typer.echo(f"{s.idx:>4}  {s.engine:<9}  {s.status:<8}  {s.created:<19}  {name}")


@session_app.command("show")
def show(
    key: str = typer.Argument(..., help="Session idx or name."),
) -> None:
    """Print one session's row + its folder size on disk."""
    reg = _registry()
    try:
        sess = reg.resolve(key)
    except RegistryError as exc:
        typer.echo(f"sspx session show: {exc}", err=True)
        raise typer.Exit(code=1)
    d = session_dir(sess)
    size = dir_size_bytes(d)
    typer.echo(f"→ Session #{sess.idx} ({sess.name})")
    typer.echo(f"   engine:  {sess.engine}")
    typer.echo(f"   status:  {sess.status}")
    typer.echo(f"   created: {sess.created}")
    typer.echo(f"   folder:  {d}")
    typer.echo(f"   size:    {human_bytes(size)}")
    if sess.status == "done":
        typer.echo(f"   winner:  {sess.winner_path or '(path not recorded)'}")
        if sess.winner_metric:
            score_str = (
                f"{sess.winner_score:.6f}" if sess.winner_score is not None else "(no score)"
            )
            typer.echo(f"   metric:  {sess.winner_metric}  →  {score_str}")
        # HF README hook (deferred until sspx push verb exists)
        typer.echo("   HF card: (model not yet pushed — sspx push coming in a future chunk)")


@session_app.command("rm")
def rm(
    key: str = typer.Argument(..., help="Session idx or name."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip the confirmation prompt."),
) -> None:
    """Soft delete: wipe the folder, keep the row (struck-through in list).

    The idx stays taken — use this when you want progress history preserved.
    For a clean slate with no trace, use `sspx session nuke` instead.
    """
    reg = _registry()
    try:
        sess = reg.resolve(key)
    except RegistryError as exc:
        typer.echo(f"sspx session rm: {exc}", err=True)
        raise typer.Exit(code=1)
    if sess.status == "deleted":
        typer.echo(f"session #{sess.idx} ({sess.name}) is already deleted.")
        return

    d = session_dir(sess)
    size = dir_size_bytes(d)
    typer.echo(f"→ About to soft-rm session #{sess.idx} ({sess.name})")
    typer.echo(f"   folder:  {d}")
    typer.echo(f"   size:    {human_bytes(size)}")
    typer.echo(f"   row stays in registry (idx #{sess.idx} stays taken, shown as deleted).")

    if not yes:
        confirmed = typer.confirm("Proceed?", default=False)
        if not confirmed:
            typer.echo("aborted.")
            raise typer.Exit(code=1)

    try:
        reg.soft_rm(key)
    except RegistryError as exc:
        typer.echo(f"sspx session rm: {exc}", err=True)
        raise typer.Exit(code=1)
    typer.echo(f"→ Soft-removed. Use `sspx session list` to see the struck-through row.")


@session_app.command("nuke")
def nuke(
    key: str = typer.Argument(..., help="Session idx or name."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip the confirmation prompt."),
) -> None:
    """Hard delete: wipe the folder AND the registry row. idx is reusable.

    Nuke is when you don't want history — the row is gone, no strikethrough,
    the idx goes back into the pool. Use this for throwaway test sessions.
    Use `sspx session rm` instead when you want the deletion recorded.
    """
    reg = _registry()
    try:
        sess = reg.resolve(key)
    except RegistryError as exc:
        typer.echo(f"sspx session nuke: {exc}", err=True)
        raise typer.Exit(code=1)

    d = session_dir(sess)
    size = dir_size_bytes(d)
    typer.echo(f"→ About to nuke session #{sess.idx} ({sess.name})")
    typer.echo(f"   folder:  {d}")
    typer.echo(f"   size:    {human_bytes(size)}")
    typer.echo(f"   registry row will be removed — no history. idx #{sess.idx} becomes reusable.")

    if not yes:
        confirmed = typer.confirm("Proceed?", default=False)
        if not confirmed:
            typer.echo("aborted.")
            raise typer.Exit(code=1)

    try:
        reg.nuke(key)
    except RegistryError as exc:
        typer.echo(f"sspx session nuke: {exc}", err=True)
        raise typer.Exit(code=1)
    typer.echo(f"→ Nuked. idx #{sess.idx} is now free for reuse.")


# ---------------------------------------------------------------------------- #
# helpers
# ---------------------------------------------------------------------------- #

def _strikethrough(s: str) -> str:
    """Combining-character strikethrough. Terminal-safe and copy-paste-safe."""
    return "".join(ch + "̶" for ch in s)
