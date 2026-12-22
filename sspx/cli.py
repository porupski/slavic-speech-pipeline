"""sspx CLI — top-level dispatch.

version:  2026-12-22 18:30
author:   Ivan Porupski
changed:  Chunk 9 — `run` sub-app now wires through sspx.commands.run (real engine).
"""
import typer

from sspx import __version__
from sspx.commands import doctor as doctor_cmd
from sspx.commands import download as download_cmd
from sspx.commands import env as env_cmd
from sspx.commands import list as list_cmd
from sspx.commands import prep as prep_cmd
from sspx.commands import run as run_cmd
from sspx.commands import train as train_cmd

app = typer.Typer(
    name="sspx",
    no_args_is_help=True,
    add_completion=False,
    help="slavic-speech-pipeline: train and run Slavic speech models.",
)


def _not_yet(verb: str, chunk: str) -> None:
    typer.echo(f"sspx {verb}: stub. Lands in Chunk {chunk}.", err=True)
    raise typer.Exit(code=2)


@app.command()
def version() -> None:
    """Print the installed sspx version."""
    typer.echo(__version__)


app.command(name="doctor")(doctor_cmd.doctor)
app.command(name="env")(env_cmd.env)


app.add_typer(download_cmd.download_app, name="download")


app.add_typer(prep_cmd.prep_app, name="prep")


app.add_typer(train_cmd.train_app, name="train")


app.add_typer(run_cmd.run_app, name="run")


app.add_typer(list_cmd.list_cmd, name="list")


@app.command()
def infer() -> None:
    """Run a trained model on new audio. (Chunk 10)"""
    _not_yet("infer", "10")


@app.command()
def new(what: str) -> None:
    """Scaffold a new something (likely tasklist / config / dataset). Scope TBD. (deferred)"""
    _not_yet("new", "TBD")


if __name__ == "__main__":
    app()
