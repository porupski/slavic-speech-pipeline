"""sspx — slavic-speech-pipeline command-line interface.

Chunk 4 skeleton: top-level dispatch only. Every verb is a stub that exits
with the chunk number where the real engine lands. Help text lists the verbs
so `sspx --help` is already a useful map of the CLI.
"""
import typer

from sspx import __version__
from sspx.commands import doctor as doctor_cmd

app = typer.Typer(
    name="sspx",
    no_args_is_help=True,
    add_completion=False,
    help="slavic-speech-pipeline: train and run Slavic speech models.",
)


def _not_yet(verb: str, chunk: int) -> None:
    typer.echo(f"sspx {verb}: stub. Lands in Chunk {chunk}.", err=True)
    raise typer.Exit(code=2)


@app.command()
def version() -> None:
    """Print the installed sspx version."""
    typer.echo(__version__)


app.command(name="doctor")(doctor_cmd.doctor)


prep_app = typer.Typer(no_args_is_help=True, help="Prep a corpus to canonical JSONL. (Chunk 7)")
app.add_typer(prep_app, name="prep")


@prep_app.command("dataset")
def prep_dataset(key: str) -> None:
    """Prep one dataset by key. (Chunk 7)"""
    _not_yet("prep dataset", 7)


train_app = typer.Typer(no_args_is_help=True, help="Train an instance or frame model. (Chunk 8)")
app.add_typer(train_app, name="train")


@train_app.command("instance")
def train_instance() -> None:
    """Train one instance-level model. (Chunk 8)"""
    _not_yet("train instance", 8)


@train_app.command("frame")
def train_frame() -> None:
    """Train one frame-level model. (Chunk 8)"""
    _not_yet("train frame", 8)


run_app = typer.Typer(no_args_is_help=True, help="Run a tasklist sweep. (Chunk 9)")
app.add_typer(run_app, name="run")


@run_app.command("tasklist")
def run_tasklist() -> None:
    """Run one tasklist sweep. (Chunk 9)"""
    _not_yet("run tasklist", 9)


@app.command()
def infer() -> None:
    """Run a trained model on new audio. (Chunk 10)"""
    _not_yet("infer", 10)


if __name__ == "__main__":
    app()
