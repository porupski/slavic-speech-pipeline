"""sspx best_model — pick the champion of a tasklist session and wrap it up.

version:  2026-12-24
author:   Ivan Porupski
changed:  Chunk 15.2.5 — new verb. Walks a tasklist session's
          task_list_summary.csv, ranks the per-task rows by a metric
          (engine-aware default, or --metric <col>), resolves the winner's
          best_model/ dir, writes <session>/_best.json with provenance.

Design:
  sspx run tasklist X --gpu 1 && sspx best_model && sspx run tasklist Y …

  Without a positional arg, picks the most-recently-modified session under
  runs/train_instance/ or runs/train_frame/, so a `tasklist && best_model`
  chain always targets the session that just finished.

Metric default:
  instance classification → phase2_macro_f1
  instance regression     → phase2_spearman
  frame classification    → phase2_f1_nobkg   (per memory feedback_fp_model_ranking:
                                               rank by f1_nobkg × f1_pos × acc_pos;
                                               single-column proxy is f1_nobkg)

  Override with --metric <col-name>. Short aliases accepted: f1 / macro_f1 /
  f1_nobkg / f1_pos / acc / acc_pos / spearman / rho — all map to the
  corresponding phase2_<col> name. Pass phase1_<col> to rank on DEV.
"""
from __future__ import annotations

import csv
import json
import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import typer

from sspx._legacy.paths import resolve_repo_root, resolve_run_root

SESSION_ROOT_SUBDIRS = ("train_instance", "train_frame")
SUMMARY_CSV_NAME = "task_list_summary.csv"
PROVENANCE_NAME = "_best.json"

# Alias → canonical CSV column suffix (phase2 by default). If the alias
# already starts with phase1_ or phase2_, it is returned verbatim.
_METRIC_ALIASES = {
    "f1":             "macro_f1",
    "macro_f1":       "macro_f1",
    "f1_macro":       "macro_f1",
    "f1_nobkg":       "f1_nobkg",
    "f1_macro_nobkg": "f1_nobkg",
    "f1_pos":         "f1_pos",
    "acc":            "acc",
    "accuracy":       "acc",
    "acc_pos":        "acc_pos",
    "spearman":       "spearman",
    "rho":            "spearman",
    "loss":           "loss",
}


# --------------------------------------------------------------------------- #
# Session discovery
# --------------------------------------------------------------------------- #

def _runs_root() -> Path:
    try:
        return resolve_run_root()
    except Exception:
        return resolve_repo_root() / "runs"


def _find_newest_session() -> Path | None:
    """Return the newest tasklist session dir under runs/train_{instance,frame}/.

    "Tasklist session" = any dir that contains ``task_list_summary.csv``.
    Ordered by the CSV's own mtime (strictly monotonic within a run — the
    session's dir mtime can be touched by later unrelated writes).
    """
    root = _runs_root()
    candidates: list[tuple[float, Path]] = []
    for sub in SESSION_ROOT_SUBDIRS:
        base = root / sub
        if not base.is_dir():
            continue
        for session in base.iterdir():
            csv_path = session / SUMMARY_CSV_NAME
            if csv_path.is_file():
                candidates.append((csv_path.stat().st_mtime, session))
    if not candidates:
        return None
    candidates.sort(key=lambda t: t[0], reverse=True)
    return candidates[0][1]


# --------------------------------------------------------------------------- #
# Metric resolution
# --------------------------------------------------------------------------- #

def _detect_engine(fieldnames: list[str]) -> str:
    """Return "frame" if the CSV carries frame-only columns, else "instance"."""
    if "phase2_f1_nobkg" in fieldnames or "phase2_f1_pos" in fieldnames:
        return "frame"
    return "instance"


def _default_metric(engine: str, rows: list[dict]) -> str:
    """Pick the engine-appropriate default metric.

    For instance: regression → phase2_spearman if every row is regression,
    else phase2_macro_f1. For frame: phase2_f1_nobkg.
    """
    if engine == "frame":
        return "phase2_f1_nobkg"
    task_types = {(r.get("task_type") or "").strip() for r in rows if r.get("task_type")}
    if task_types and task_types.issubset({"regression"}):
        return "phase2_spearman"
    return "phase2_macro_f1"


def _resolve_metric(arg: str | None, engine: str, rows: list[dict]) -> str:
    if arg is None or arg == "":
        return _default_metric(engine, rows)
    if arg.startswith("phase1_") or arg.startswith("phase2_"):
        return arg
    alias = _METRIC_ALIASES.get(arg.lower())
    if alias is None:
        raise typer.BadParameter(
            f"unknown metric {arg!r}. Known aliases: {sorted(_METRIC_ALIASES)} "
            f"(or pass a CSV column name directly, e.g. phase1_macro_f1)."
        )
    return f"phase2_{alias}"


# --------------------------------------------------------------------------- #
# CSV walk
# --------------------------------------------------------------------------- #

@dataclass
class Winner:
    row: dict
    metric: str
    score: float
    best_model_dir: Path | None


def _best_model_dir_for(row: dict) -> Path | None:
    """Resolve <per-task run_dir>/_model/best_model/ for one CSV row."""
    run_dir = (row.get("run_dir") or "").strip()
    if not run_dir:
        return None
    candidate = Path(run_dir) / "_model" / "best_model"
    return candidate if candidate.is_dir() else None


def _rank(rows: list[dict], metric: str) -> Winner | None:
    scored: list[tuple[float, dict]] = []
    for r in rows:
        if r.get("error"):
            continue
        raw = r.get(metric)
        if raw is None or raw == "":
            continue
        try:
            scored.append((float(raw), r))
        except ValueError:
            continue
    if not scored:
        return None
    # Higher-is-better for every metric we rank on except loss.
    reverse = not metric.endswith("_loss")
    scored.sort(key=lambda t: t[0], reverse=reverse)
    winner_row = scored[0][1]
    return Winner(
        row=winner_row,
        metric=metric,
        score=scored[0][0],
        best_model_dir=_best_model_dir_for(winner_row),
    )


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #

def best_model(
    session_dir: Path = typer.Argument(
        None,
        exists=False,
        file_okay=False,
        help="Tasklist session dir. Default: newest under runs/train_{instance,frame}/.",
    ),
    metric: str = typer.Option(
        "", "--metric",
        help="CSV column to rank on (e.g. phase2_macro_f1). Aliases: f1 / f1_nobkg / "
             "f1_pos / acc / acc_pos / rho / spearman / loss. Prefix with phase1_ to "
             "rank on DEV instead of TEST.",
    ),
    copy_to: Path = typer.Option(
        None, "--copy-to",
        exists=False, file_okay=False,
        help="Copy the winner's best_model/ tree into this dir. Written atomically.",
    ),
    dry_run: bool = typer.Option(
        False, "--dry-run",
        help="Print the winner + would-be _best.json without writing anything.",
    ),
) -> None:
    """Pick the champion of a tasklist session and wrap it up.

    Reads task_list_summary.csv, ranks by the metric, prints the winner's
    row + best_model/ path, and writes <session>/_best.json with provenance.
    """
    if session_dir is None:
        resolved = _find_newest_session()
        if resolved is None:
            typer.echo(
                "sspx best_model: no tasklist session found under "
                "runs/train_instance/ or runs/train_frame/.",
                err=True,
            )
            raise typer.Exit(code=1)
        session_dir = resolved
        typer.echo(f"→ Session (newest): {session_dir}")
    else:
        if not session_dir.is_dir():
            typer.echo(f"sspx best_model: {session_dir} is not a directory.", err=True)
            raise typer.Exit(code=1)
        typer.echo(f"→ Session: {session_dir}")

    csv_path = session_dir / SUMMARY_CSV_NAME
    if not csv_path.is_file():
        typer.echo(
            f"sspx best_model: no {SUMMARY_CSV_NAME} under {session_dir}. "
            "Is this a tasklist session?",
            err=True,
        )
        raise typer.Exit(code=1)

    with csv_path.open() as fh:
        reader = csv.DictReader(fh)
        fieldnames = reader.fieldnames or []
        rows = list(reader)

    if not rows:
        typer.echo("sspx best_model: task_list_summary.csv is empty.", err=True)
        raise typer.Exit(code=1)

    engine = _detect_engine(fieldnames)
    metric_resolved = _resolve_metric(metric, engine, rows)
    if metric_resolved not in fieldnames:
        typer.echo(
            f"sspx best_model: metric {metric_resolved!r} not in CSV columns "
            f"({fieldnames}).",
            err=True,
        )
        raise typer.Exit(code=1)

    winner = _rank(rows, metric_resolved)
    if winner is None:
        typer.echo(
            f"sspx best_model: no finished task has a {metric_resolved!r} value. "
            "Every row is error'd or missing the column.",
            err=True,
        )
        raise typer.Exit(code=1)

    typer.echo(f"→ Engine:  {engine}")
    typer.echo(f"→ Metric:  {metric_resolved}")
    typer.echo(f"→ Winner:  {winner.row.get('label', '(no label)')}")
    typer.echo(f"   model:  {winner.row.get('model_name', '(no model_name)')}")
    typer.echo(f"   score:  {winner.score:.6f}")
    if winner.best_model_dir is not None:
        typer.echo(f"   path:   {winner.best_model_dir}")
    else:
        typer.echo("   path:   (no best_model/ under the winner's run_dir)")

    provenance = {
        "written_at":     datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
        "session_dir":    str(session_dir),
        "engine":         engine,
        "metric":         metric_resolved,
        "winner_label":   winner.row.get("label", ""),
        "winner_target":  winner.row.get("target", "") or winner.row.get("label_key", ""),
        "winner_model":   winner.row.get("model_name", ""),
        "winner_score":   winner.score,
        "winner_run_dir": winner.row.get("run_dir", ""),
        "best_model_dir": str(winner.best_model_dir) if winner.best_model_dir else "",
        "n_tasks_total":  len(rows),
        "n_tasks_errored": sum(1 for r in rows if r.get("error")),
    }

    provenance_path = session_dir / PROVENANCE_NAME

    if dry_run:
        typer.echo(f"→ Would write: {provenance_path}")
        if copy_to is not None:
            typer.echo(f"→ Would copy:  {winner.best_model_dir} → {copy_to}")
        return

    provenance_path.write_text(json.dumps(provenance, indent=2) + "\n")
    typer.echo(f"→ Wrote:   {provenance_path}")

    if copy_to is not None:
        if winner.best_model_dir is None:
            typer.echo(
                "sspx best_model: cannot --copy-to without a resolved best_model/ dir.",
                err=True,
            )
            raise typer.Exit(code=1)
        copy_to.parent.mkdir(parents=True, exist_ok=True)
        if copy_to.exists():
            typer.echo(
                f"sspx best_model: {copy_to} already exists. Remove it first.",
                err=True,
            )
            raise typer.Exit(code=1)
        staging = copy_to.with_name(copy_to.name + ".tmp")
        if staging.exists():
            shutil.rmtree(staging)
        shutil.copytree(winner.best_model_dir, staging)
        staging.rename(copy_to)
        typer.echo(f"→ Copied:  {winner.best_model_dir} → {copy_to}")
