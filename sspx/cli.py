"""sspx CLI — top-level dispatch.

version:  2026-12-22 19:40
author:   Ivan Porupski
changed:  Chunk 10 fold-in — force `--help` to pipeline order
          (env, download, prep, train, run, list, infer) with meta verbs
          (new, version, doctor) at the bottom. Typer renders plain
          commands before sub-apps by default; we override the resulting
          Click group's list_commands to pin the order we want.
"""
import typer
from typer.main import get_command

from sspx import __version__
from sspx.commands import best_model as best_model_cmd
from sspx.commands import doctor as doctor_cmd
from sspx.commands import download as download_cmd
from sspx.commands import env as env_cmd
from sspx.commands import infer as infer_cmd
from sspx.commands import list as list_cmd
from sspx.commands import prep as prep_cmd
from sspx.commands import run as run_cmd
from sspx.commands import session as session_cmd
from sspx.commands import train as train_cmd

_typer_app = typer.Typer(
    name="sspx",
    no_args_is_help=True,
    add_completion=False,
    help="slavic-speech-pipeline: train and run Slavic speech models.",
)

# The order `sspx --help` lists verbs in, regardless of registration order
# or Typer's commands-before-subapps default.
_HELP_ORDER = (
    "env", "download", "prep", "session", "train", "run", "best-model", "list", "infer",  # pipeline
    "new", "version", "doctor",                                                             # meta
)


def _not_yet(verb: str, chunk: str) -> None:
    typer.echo(f"sspx {verb}: stub. Lands in Chunk {chunk}.", err=True)
    raise typer.Exit(code=2)


# ── Pipeline verbs (lifecycle order) ──────────────────────────────────────
_typer_app.add_typer(env_cmd.env_app, name="env")
_typer_app.add_typer(download_cmd.download_app, name="download")
_typer_app.add_typer(prep_cmd.prep_app, name="prep")
_typer_app.add_typer(session_cmd.session_app, name="session")
_typer_app.add_typer(train_cmd.train_app, name="train")
_typer_app.add_typer(run_cmd.run_app, name="run")
_typer_app.command(name="best-model")(best_model_cmd.best_model)
_typer_app.add_typer(list_cmd.list_cmd, name="list")
_typer_app.command(name="infer")(infer_cmd.infer)


# ── Meta verbs (end of help) ──────────────────────────────────────────────
@_typer_app.command()
def new(what: str) -> None:
    """Scaffold a new something (likely tasklist / config / dataset). Scope TBD. (deferred)"""
    _not_yet("new", "TBD")


@_typer_app.command()
def version() -> None:
    """Print the installed sspx version (with git SHA suffix from a repo checkout)."""
    import subprocess
    from pathlib import Path
    out = __version__
    repo_root = Path(__file__).resolve().parent.parent
    if (repo_root / ".git").exists():
        try:
            sha = subprocess.run(
                ["git", "-C", str(repo_root), "rev-parse", "--short", "HEAD"],
                capture_output=True, text=True, timeout=2,
            )
            if sha.returncode == 0 and sha.stdout.strip():
                out = f"{out}+{sha.stdout.strip()}"
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass
    typer.echo(out)


_typer_app.command(name="doctor")(doctor_cmd.doctor)


def app() -> None:
    """Entry point registered in pyproject.toml. Builds the Click group,
    pins the --help order, then dispatches."""
    cmd = get_command(_typer_app)
    cmd.list_commands = lambda ctx: list(_HELP_ORDER)
    cmd()


if __name__ == "__main__":
    app()
