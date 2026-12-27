"""sspx best_model — pick the champion of a tasklist session and wrap it up.

version:  2026-12-27
author:   Ivan Porupski
changed:  Chunk 17 — --finalize ceremony:
          1. Write sessions/{N}_{NAME}/results.jsonl (one row per task × epoch).
          2. Prompt to wipe run folders, keeping winner's _model/best_model/.
          3. Flip registry: status=done, winner_path, winner_metric, winner_score.
          Chunk 15.2.5 — new verb. Walks a tasklist session's
          task_list_summary.csv, ranks the per-task rows by a metric
          (engine-aware default, or --metric <col>), resolves the winner's
          best_model/ dir, writes <session>/_best.json with provenance.

Design:
  sspx run tasklist X --gpu 1 && sspx best_model && sspx run tasklist Y …

  Without a positional arg, picks the most-recently-modified session under
  runs/train_instance/ or runs/train_frame/, so a `tasklist && best_model`
  chain always targets the session that just finished.

Metric default:
  classification (any engine) → phase2_macro_f1
  regression                  → phase2_spearman
  FP frame sweeps             → pass --metric f1_nobkg explicitly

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
from sspx.sessions import Registry, RegistryError, Session, dir_size_bytes, human_bytes
from sspx.sessions import session_dir as _session_dir_fn

SESSION_ROOT_SUBDIRS = ("train_instance", "train_frame")
SUMMARY_CSV_NAME = "task_list_summary.csv"
PROVENANCE_NAME = "_best.json"
RESULTS_JSONL_NAME = "results.jsonl"

# Phase dirs written by both engines, in order.
_PHASE_DIRS = ("phase1_dev", "phase2_test")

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


def _find_registry_session(sdir: Path) -> Session | None:
    """Try to match a session dir path to a registry entry."""
    try:
        reg = Registry().load()
        for sess in reg.list_all():
            if _session_dir_fn(sess).resolve() == sdir.resolve():
                return sess
    except Exception:
        pass
    return None


# --------------------------------------------------------------------------- #
# Metric resolution
# --------------------------------------------------------------------------- #

def _detect_engine(fieldnames: list[str]) -> str:
    """Return "frame" if the CSV carries frame-only columns, else "instance"."""
    if "phase2_f1_nobkg" in fieldnames or "phase2_f1_pos" in fieldnames:
        return "frame"
    return "instance"


def _default_metric(engine: str, rows: list[dict]) -> str:
    """Pick the default ranking metric.

    Regression sessions → phase2_spearman. Everything else → phase2_macro_f1.
    Use --metric f1_nobkg explicitly for FP frame sweeps.
    """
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
    candidate = _abs_run_dir(run_dir) / "_model" / "best_model"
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
# Finalization helpers
# --------------------------------------------------------------------------- #

def _abs_run_dir(run_dir_str: str) -> Path:
    """Convert a run_dir string (repo-relative or absolute) to an absolute Path."""
    p = Path(run_dir_str)
    if p.is_absolute():
        return p
    return resolve_repo_root() / p


def _build_results_jsonl(session_dir: Path, csv_rows: list[dict]) -> list[dict]:
    """One JSONL row per task × epoch from epoch_summary.json files.

    Falls back to one summary row per task (from the CSV) when no epoch dirs
    exist on disk — handles the case where the runner left no epoch artifacts.
    """
    result_rows: list[dict] = []
    for task_row in csv_rows:
        if task_row.get("error"):
            continue
        run_dir_str = (task_row.get("run_dir") or "").strip()
        if not run_dir_str:
            continue
        run_dir = _abs_run_dir(run_dir_str)
        base = {
            "session_dir": str(session_dir),
            "task_label":  task_row.get("label", ""),
            "run_dir":     run_dir_str,
            "task_type":   task_row.get("task_type", ""),
            "model_name":  task_row.get("model_name", ""),
            "target":      task_row.get("target", "") or task_row.get("label_key", ""),
        }
        found_any = False
        for phase_name in _PHASE_DIRS:
            epoch_logs = run_dir / phase_name / "epoch_logs"
            if not epoch_logs.is_dir():
                continue
            for ep_dir in sorted(epoch_logs.glob("epoch_*")):
                summary_path = ep_dir / "epoch_summary.json"
                if not summary_path.is_file():
                    continue
                try:
                    summary = json.loads(summary_path.read_text())
                except Exception:
                    continue
                result_rows.append({**base, "phase": phase_name, **summary})
                found_any = True
        if not found_any:
            # Fallback: one row from the CSV summary metrics
            result_rows.append({
                **base,
                "phase": "summary",
                **{k: v for k, v in task_row.items() if k.startswith("phase")},
            })
    return result_rows


def _session_task_dirs(session_dir: Path) -> list[Path]:
    """All immediate subdirectories of session_dir (task run folders)."""
    return [c for c in sorted(session_dir.iterdir()) if c.is_dir()]


def _wipe_session_runs(session_dir: Path, winner_run_dir_str: str) -> int:
    """Delete all task run dirs, keeping winner's _model/best_model/.

    For the winner folder: copies best_model/ to a staging path, removes the
    folder, then restores it as {winner_dir}/_model/best_model/. For all other
    task dirs: shutil.rmtree. Returns count of top-level dirs processed.
    """
    winner_abs = (
        _abs_run_dir(winner_run_dir_str).resolve()
        if winner_run_dir_str else None
    )
    count = 0
    for child in _session_task_dirs(session_dir):
        if winner_abs and child.resolve() == winner_abs:
            best_model = child / "_model" / "best_model"
            if best_model.is_dir():
                staging = session_dir / ".best_model_stage"
                if staging.exists():
                    shutil.rmtree(staging)
                shutil.copytree(best_model, staging)
                shutil.rmtree(child)
                (child / "_model").mkdir(parents=True)
                staging.rename(child / "_model" / "best_model")
            else:
                shutil.rmtree(child)
        else:
            shutil.rmtree(child)
        count += 1
    return count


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
    session: str = typer.Option(
        None, "--session", "-s",
        help="Session idx or name (looked up in runs/_sessions.json). "
             "Alternative to the positional path.",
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
    finalize: bool = typer.Option(
        False, "--finalize",
        help="Run the finalization ceremony: write results.jsonl, prompt to wipe "
             "run folders (keeping winner's best_model/), flip session status to done.",
    ),
    dry_run: bool = typer.Option(
        False, "--dry-run",
        help="Print the winner + would-be _best.json without writing anything.",
    ),
) -> None:
    """Pick the champion of a tasklist session and wrap it up.

    Reads task_list_summary.csv, ranks by the metric, prints the winner's
    row + best_model/ path, and writes <session>/_best.json with provenance.

    Use --finalize to aggregate results, optionally wipe losers, and mark
    the session as done in the registry.
    """
    if session and session_dir is not None:
        typer.echo(
            "sspx best-model: pass either --session IDX|NAME or a positional path, "
            "not both.",
            err=True,
        )
        raise typer.Exit(code=2)

    _registry_sess: Session | None = None

    if session:
        try:
            _registry_sess = Registry().load().resolve(session)
        except RegistryError as exc:
            typer.echo(f"sspx best-model: {exc}", err=True)
            raise typer.Exit(code=1)
        session_dir = _session_dir_fn(_registry_sess)
        if not session_dir.is_dir():
            typer.echo(
                f"sspx best-model: session #{_registry_sess.idx} ({_registry_sess.name}) "
                f"resolves to {session_dir}, which is not on disk.",
                err=True,
            )
            raise typer.Exit(code=1)
        typer.echo(f"→ Session: #{_registry_sess.idx} ({_registry_sess.name}) — {session_dir}")
    elif session_dir is None:
        resolved = _find_newest_session()
        if resolved is None:
            typer.echo(
                "sspx best_model: no tasklist session found under "
                "runs/train_instance/ or runs/train_frame/.",
                err=True,
            )
            raise typer.Exit(code=1)
        session_dir = resolved
        _registry_sess = _find_registry_session(session_dir)
        typer.echo(f"→ Session (newest): {session_dir}")
    else:
        if not session_dir.is_dir():
            typer.echo(f"sspx best_model: {session_dir} is not a directory.", err=True)
            raise typer.Exit(code=1)
        _registry_sess = _find_registry_session(session_dir)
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
        if finalize:
            _run_finalize_dry(session_dir, rows, winner, metric_resolved, _registry_sess)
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

    if finalize:
        _run_finalize(session_dir, rows, winner, metric_resolved, _registry_sess)


# --------------------------------------------------------------------------- #
# Finalization ceremony (called only when --finalize is set)
# --------------------------------------------------------------------------- #

def _run_finalize_dry(
    session_dir: Path,
    rows: list[dict],
    winner: Winner,
    metric_resolved: str,
    registry_sess: Session | None,
) -> None:
    """Print what --finalize would do, without touching anything."""
    result_rows = _build_results_jsonl(session_dir, rows)
    results_path = session_dir / RESULTS_JSONL_NAME
    typer.echo(f"\n── Finalize (dry-run) ──────────────────────────────")
    typer.echo(f"→ Would write: {results_path}  ({len(result_rows)} rows)")

    task_dirs = _session_task_dirs(session_dir)
    total = sum(dir_size_bytes(c) for c in task_dirs)
    disk = shutil.disk_usage(session_dir)
    typer.echo(
        f"→ Would prompt: wipe {len(task_dirs)} run folder(s) "
        f"({human_bytes(total)}) from this session?  "
        f"{human_bytes(disk.free)} / {human_bytes(disk.total)} free."
    )
    if winner.row.get("run_dir"):
        typer.echo(f"   Winner's best_model/ would be preserved.")

    if registry_sess is not None:
        typer.echo(
            f"→ Would flip: session #{registry_sess.idx} ({registry_sess.name}) "
            f"status → done."
        )
    else:
        typer.echo("→ No registry entry found — status flip would be skipped.")


def _run_finalize(
    session_dir: Path,
    rows: list[dict],
    winner: Winner,
    metric_resolved: str,
    registry_sess: Session | None,
) -> None:
    """Run the finalization ceremony."""
    typer.echo(f"\n── Finalize ────────────────────────────────────────")

    # 1. Build and write results.jsonl
    result_rows = _build_results_jsonl(session_dir, rows)
    results_path = session_dir / RESULTS_JSONL_NAME
    results_path.write_text(
        "\n".join(json.dumps(r) for r in result_rows) + "\n"
    )
    typer.echo(f"→ Wrote:   {results_path}  ({len(result_rows)} rows)")

    # 2. Wipe prompt
    task_dirs = _session_task_dirs(session_dir)
    total = sum(dir_size_bytes(c) for c in task_dirs)
    disk = shutil.disk_usage(session_dir)
    typer.echo(
        f"\n→ Wipe {len(task_dirs)} run folder(s) ({human_bytes(total)}) "
        f"from this session?  "
        f"{human_bytes(disk.free)} / {human_bytes(disk.total)} free."
    )
    winner_run_dir = (winner.row.get("run_dir") or "").strip()
    if winner_run_dir:
        typer.echo(f"   Winner's _model/best_model/ will be preserved.")

    do_wipe = typer.confirm("Wipe?", default=False)
    if do_wipe:
        n_wiped = _wipe_session_runs(session_dir, winner_run_dir)
        typer.echo(f"→ Wiped {n_wiped} run folder(s).")
    else:
        typer.echo("→ Run folders kept.")

    # 3. Registry flip
    winner_path = str(winner.best_model_dir) if winner.best_model_dir else ""
    if registry_sess is not None:
        try:
            reg = Registry().load()
            reg.finalize(
                str(registry_sess.idx),
                winner_path=winner_path,
                winner_metric=metric_resolved,
                winner_score=winner.score,
            )
            typer.echo(
                f"→ Session #{registry_sess.idx} ({registry_sess.name}) "
                f"marked as done."
            )
        except RegistryError as exc:
            typer.echo(f"sspx best-model: registry update failed: {exc}", err=True)
    else:
        typer.echo(
            "→ No registry entry matched this session dir — "
            "status flip skipped. Use `sspx session new` for future sessions."
        )
