"""sspx infer — wrap chapter-6 inference runners.

version:  2026-12-22 19:05
author:   Ivan Porupski
changed:  Chunk 10 — wire the engine. Flat single-command verb; task's
          quadrant is auto-detected from 6_tasks.json. Only
          frame_classification is live; the other three quadrants hard-error
          with a port-plan pointer. Snapshot files (config_snapshot.json,
          env_snapshot.txt, sspx_version.txt) land in Chunk 12.
"""
from __future__ import annotations

import typer

from sspx._legacy import infer as _infer

infer_app = typer.Typer(
    no_args_is_help=True,
    help="Run a trained model on new audio.",
    invoke_without_command=True,
)


def _check_mode(mode: str | None) -> None:
    if mode is not None and mode not in ("test", "demo", "full"):
        typer.echo(f"sspx infer: --mode must be test|demo|full, got {mode!r}", err=True)
        raise typer.Exit(code=2)


def infer(
    task: str = typer.Option(None, "--task", "-t", help="Task preset in 6_tasks.json (e.g. fp, primary_stress). Required."),
    mode: str = typer.Option(None, "--mode", "-m", help="test | demo | full. Overrides run_mode in 6_config.json."),
    gpu: int = typer.Option(None, "--gpu", help="Arm physical GPU N (e.g. --gpu 1). Omit = CPU. See `sspx env`."),
    audio: str = typer.Option(None, "--audio", "-a", help="Override 6_config.json audio_dir. Points at a FOLDER (engine walks it)."),
    model_name: str = typer.Option(None, "--model-name", help="Override the task's model_name (HF repo id, local checkpoint dir, or 'auto')."),
    run_name: str = typer.Option(None, "--run-name", "-r", help="Pin the run folder name. Omit → auto-generate under the run folder naming contract."),
    session: str = typer.Option(None, "--session", help="Session folder under runs/inference_frame/. None = auto from Path(audio_dir).name. Groups related runs."),
) -> None:
    """Run one inference job on a folder of audio."""
    if task is None:
        typer.echo("sspx infer: --task is required (see `sspx list targets` for options).", err=True)
        raise typer.Exit(code=2)
    _check_mode(mode)
    try:
        rc = _infer.run_infer(
            task,
            mode=mode,
            gpu=gpu,
            audio=audio,
            model_name=model_name,
            run_name=run_name,
            session=session,
        )
    except (ValueError, FileNotFoundError, NotImplementedError) as exc:
        typer.echo(f"sspx infer: {exc}", err=True)
        raise typer.Exit(code=1)
    raise typer.Exit(code=rc)
