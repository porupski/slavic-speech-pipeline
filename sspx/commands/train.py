"""sspx train — wrap chapter-4 and chapter-5 training runners.

version:  2026-12-22 14:45
author:   Ivan Porupski
changed:  Chunk 8 — wire the engine. Two sub-verbs (`instance`, `frame`), each
          with --target, --mode, --task-type (instance), --gpu, --model-name.
          Snapshot files (config_snapshot.json, env_snapshot.txt, sspx_version.txt)
          land in Chunk 12.
"""
from __future__ import annotations

import typer

from sspx._legacy import frame as _frame
from sspx._legacy import instance as _instance

train_app = typer.Typer(
    no_args_is_help=True,
    help="Train an instance-level or frame-level model.",
)


def _check_mode(mode: str | None) -> None:
    if mode is not None and mode not in ("test", "demo", "full"):
        typer.echo(f"sspx train: --mode must be test|demo|full, got {mode!r}", err=True)
        raise typer.Exit(code=2)


def _resolve_session(session: str | None, *, engine: str, mode: str | None) -> str | None:
    """Translate --session IDX|NAME into the session's on-disk dir_name.

    Full mode requires an explicit session. Test/demo modes ignore it
    (throwaway folders live under runs/{mode}/ with no session layer).
    """
    is_throwaway = mode in ("test", "demo")
    if is_throwaway:
        return None
    if not session:
        typer.echo(
            f"sspx train {engine}: --session IDX|NAME is required in full mode. "
            f"Create one with `sspx session new NAME --engine {engine}`.",
            err=True,
        )
        raise typer.Exit(code=2)
    from sspx.sessions import Registry, RegistryError
    try:
        sess = Registry().load().resolve(session)
    except RegistryError as exc:
        typer.echo(f"sspx train {engine}: {exc}", err=True)
        raise typer.Exit(code=1)
    if sess.engine != engine:
        typer.echo(
            f"sspx train {engine}: session #{sess.idx} ({sess.name}) is "
            f"engine={sess.engine}, not {engine}. Sessions are locked to one engine.",
            err=True,
        )
        raise typer.Exit(code=1)
    if sess.status != "open":
        typer.echo(
            f"sspx train {engine}: session #{sess.idx} ({sess.name}) is "
            f"status={sess.status!r}. Only open sessions accept new runs.",
            err=True,
        )
        raise typer.Exit(code=1)
    return sess.dir_name


@train_app.command("instance")
def instance(
    target: str = typer.Option(None, "--target", "-t", help="Target preset. Use `sspx list targets` to see the full list."),
    mode: str = typer.Option(None, "--mode", "-m", help="test | demo | full. Overrides run_mode in 4_config.json."),
    task_type: str = typer.Option("classification", "--task-type", help="classification | regression. Picks run_41 vs run_42."),
    gpu: int = typer.Option(None, "--gpu", help="Arm physical GPU N (e.g. --gpu 1). Omit = CPU. See `sspx env`."),
    model_name: str = typer.Option(None, "--model-name", help="Override shared.model_name in 4_config.json (carried via SSPX_MODEL_NAME env)."),
    session: str = typer.Option(None, "--session", "-s", help="Session idx or name. Required in full mode. Create with `sspx session new`."),
) -> None:
    """Train one instance-level model (classification or regression)."""
    _check_mode(mode)
    session_dir_name = _resolve_session(session, engine="instance", mode=mode)
    try:
        rc = _instance.run_instance(target, mode=mode, task_type=task_type, gpu=gpu, model_name=model_name, session=session_dir_name)
    except (ValueError, FileNotFoundError, NotImplementedError) as exc:
        typer.echo(f"sspx train instance: {exc}", err=True)
        raise typer.Exit(code=1)
    raise typer.Exit(code=rc)


@train_app.command("frame")
def frame(
    target: str = typer.Option(None, "--target", "-t", help="Target preset. Use `sspx list targets` to see the full list."),
    mode: str = typer.Option(None, "--mode", "-m", help="test | demo | full. Overrides run_mode in 5_config.json."),
    task_type: str = typer.Option("classification", "--task-type", help="classification (regression not wired yet — see 52_WIP)."),
    gpu: int = typer.Option(None, "--gpu", help="Arm physical GPU N (e.g. --gpu 1). Omit = CPU."),
    model_name: str = typer.Option(None, "--model-name", help="Override shared.model_name in 5_config.json."),
    session: str = typer.Option(None, "--session", "-s", help="Session idx or name. Required in full mode. Create with `sspx session new`."),
) -> None:
    """Train one frame-level model (classification only in Chunk 8)."""
    _check_mode(mode)
    session_dir_name = _resolve_session(session, engine="frame", mode=mode)
    try:
        rc = _frame.run_frame(target, mode=mode, task_type=task_type, gpu=gpu, model_name=model_name, session=session_dir_name)
    except (ValueError, FileNotFoundError, NotImplementedError) as exc:
        typer.echo(f"sspx train frame: {exc}", err=True)
        raise typer.Exit(code=1)
    raise typer.Exit(code=rc)
