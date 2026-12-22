"""sspx CLI — top-level dispatch.

version:  2026-12-22 13:35
author:   Ivan Porupski
changed:  Chunk 4b — add script-header; register `download`, `list`, `new`, `env` stubs; keep `doctor` wired through sspx.commands.doctor.
"""
import typer

from sspx import __version__
from sspx.commands import doctor as doctor_cmd
from sspx.commands import env as env_cmd
from sspx.commands import list as list_cmd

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


download_app = typer.Typer(no_args_is_help=True, help="Download a corpus or a model. (Chunk 6)")
app.add_typer(download_app, name="download")


@download_app.command("hf")
def download_hf(repo: str) -> None:
    """Fetch a Hugging Face model or dataset into the local cache. (Chunk 6)"""
    _not_yet("download hf", "6")


@download_app.command("clarin")
def download_clarin(key: str) -> None:
    """Fetch a CLARIN corpus into data/raw/. (Chunk 6)"""
    _not_yet("download clarin", "6")


prep_app = typer.Typer(no_args_is_help=True, help="Prep a corpus to canonical JSONL. (Chunk 7)")
app.add_typer(prep_app, name="prep")


@prep_app.command("dataset")
def prep_dataset(key: str) -> None:
    """Prep one dataset by key. (Chunk 7)"""
    _not_yet("prep dataset", "7")


train_app = typer.Typer(no_args_is_help=True, help="Train an instance or frame model. (Chunk 8)")
app.add_typer(train_app, name="train")


@train_app.command("instance")
def train_instance() -> None:
    """Train one instance-level model. (Chunk 8)"""
    _not_yet("train instance", "8")


@train_app.command("frame")
def train_frame() -> None:
    """Train one frame-level model. (Chunk 8)"""
    _not_yet("train frame", "8")


run_app = typer.Typer(no_args_is_help=True, help="Run a tasklist sweep. (Chunk 9)")
app.add_typer(run_app, name="run")


@run_app.command("tasklist")
def run_tasklist() -> None:
    """Run one tasklist sweep. (Chunk 9)"""
    _not_yet("run tasklist", "9")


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
