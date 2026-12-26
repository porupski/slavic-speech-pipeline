"""sspx._legacy.tasklist — walk a task_list.json and dispatch each row.

version:  2026-12-23
author:   Ivan Porupski
changed:  Chunk 12 — switch SKIPPED gate from "folder exists non-empty" to
          ".done_row_<label> sentinel exists" and write that sentinel at the
          end of each successful row. Also drop list_root-level env_snapshot
          and sspx_version so the sweep itself is fingerprinted.
          Chunk 9 — orchestrator for `sspx run tasklist`. Detects engine from
          cwd (4_instance_models/ -> instance, 5_frame_models/ -> frame),
          subprocess-dispatches each row through the Chunk-8 shims with
          SSPX_TASK_JSON + SSPX_RUN_DIR_OVERRIDE, reads back the runner's
          _sspx_task_result.json, writes a per-engine summary CSV and PNG.
          Byte-identical CSV schema to 43_run_task_list.py and
          53_run_task_list.py so Chunk 11 forwarders drop in without surprise.
"""
from __future__ import annotations

import csv
import json
import os
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

from sspx._legacy import frame as _frame
from sspx._legacy import instance as _instance
from sspx._legacy.paths import resolve_repo_root, resolve_run_root
from sspx._legacy.snapshots import (
    done_sentinel_exists,
    write_done_sentinel,
    write_env_snapshot,
    write_sspx_version,
)
from sspx.sessions import Registry, RegistryError, session_dir

REPO_ROOT = resolve_repo_root()


def _rel(path: Path) -> str:
    """Repo-relative path if `path` lives under REPO_ROOT, else absolute.
    Keeps console output and CSV entries tidy while handling a run root
    (SSPX_RUN_ROOT) that may sit outside the repo."""
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def _filter_prior_csv(csv_path: Path, *, drop_labels: set[str]) -> list[dict]:
    """Return rows from an existing summary CSV, minus:
     - rows whose label is in `drop_labels` (the redo targets), and
     - rows whose `error` is "SKIPPED" (stale resume markers that should not
       accumulate across reruns).

    Rows whose error is empty OR is a real failure are kept verbatim. The
    caller rewrites the CSV with these rows + the sweep's fresh header.
    """
    kept: list[dict] = []
    with open(csv_path, newline="") as f:
        for r in csv.DictReader(f):
            label = (r.get("label") or "").strip()
            if label in drop_labels:
                continue
            if (r.get("error") or "").strip() == "SKIPPED":
                continue
            kept.append(r)
    return kept

INSTANCE_CSV_FIELDS = [
    "task_idx", "label", "task_type", "model_name", "label_key",
    "learning_rate", "num_epochs", "batch_size", "wall_time_s",
    "phase1_best_epoch", "phase1_macro_f1", "phase1_acc", "phase1_spearman", "phase1_loss",
    "phase2_best_epoch", "phase2_macro_f1", "phase2_acc", "phase2_spearman", "phase2_loss",
    "run_dir", "error",
]

FRAME_CSV_FIELDS = [
    "task_idx", "label", "target", "langs", "model_name",
    "learning_rate", "num_epochs", "batch_size", "wall_time_s",
    "phase1_best_epoch", "phase1_macro_f1", "phase1_f1_pos",
        "phase1_f1_nobkg", "phase1_acc_pos", "phase1_acc", "phase1_loss",
    "phase2_best_epoch", "phase2_macro_f1", "phase2_f1_pos",
        "phase2_f1_nobkg", "phase2_acc_pos", "phase2_acc", "phase2_loss",
    "run_dir", "error",
]


def _detect_engine(explicit: str | None, cwd: Path) -> str:
    if explicit:
        if explicit not in ("instance", "frame"):
            raise ValueError(f"--engine must be instance|frame, got {explicit!r}")
        return explicit
    name = cwd.name
    if name == "4_instance_models":
        return "instance"
    if name == "5_frame_models":
        return "frame"
    raise ValueError(
        f"cannot auto-detect engine from cwd ({name!r}). "
        f"Pass --engine instance|frame, or cd into 4_instance_models/ or 5_frame_models/."
    )


def _load_tasks(tasks_path: Path) -> list[dict]:
    if not tasks_path.exists():
        raise FileNotFoundError(
            f"tasklist not found: {tasks_path} "
            f"(point `sspx run tasklist <path>` at a task_list*.json, or cd into "
            f"4_instance_models/ or 5_frame_models/ for zero-arg dispatch)"
        )
    raw = json.loads(tasks_path.read_text())
    if not isinstance(raw, list):
        raise ValueError(
            f"{tasks_path.name}: expected a JSON array of task dicts, got "
            f"{type(raw).__name__}"
        )
    for i, t in enumerate(raw):
        if not isinstance(t, dict) or "label" not in t:
            raise ValueError(
                f"{tasks_path.name}[{i}]: each task must be an object with a 'label' key"
            )
    return raw


def _print_task_plan(tasks: list[dict], engine: str) -> None:
    w = max(len(t["label"]) for t in tasks) if tasks else 5
    print(f"engine={engine}  planned {len(tasks)} tasks:")
    for i, t in enumerate(tasks, 1):
        extras = " ".join(f"{k}={v}" for k, v in t.items()
                          if k not in {"label", "model_name", "target"})
        print(f"  {i:>2}. {t['label']:<{w}}  target={t.get('target', '-')}  "
              f"model={t.get('model_name', '-')}  {extras}")


def _instance_row(task_idx: int, task: dict, wall_time_s: float,
                  result: dict | None, error: str, run_dir_rel: str) -> dict:
    row = {k: "" for k in INSTANCE_CSV_FIELDS}
    row.update({
        "task_idx":      task_idx,
        "label":         task["label"],
        "task_type":     task.get("task_type", "classification"),
        "model_name":    task.get("model_name", ""),
        "label_key":     task.get("label_key", ""),
        "learning_rate": task.get("learning_rate", ""),
        "num_epochs":    task.get("num_epochs", ""),
        "batch_size":    task.get("batch_size", ""),
        "wall_time_s":   wall_time_s,
        "run_dir":       run_dir_rel,
        "error":         error,
    })
    if result:
        cfg = result.get("cfg", {}) or {}
        p1  = result.get("phase1_best", {}) or {}
        p2  = result.get("phase2_best", {}) or {}
        # Post-override effective values from the runner win over the row's declared ones.
        row["label_key"]  = cfg.get("label_key",  row["label_key"])
        row["model_name"] = cfg.get("model_name", row["model_name"])
        row["num_epochs"] = cfg.get("num_epochs", row["num_epochs"])
        row["batch_size"] = cfg.get("batch_size", row["batch_size"])
        row["phase1_best_epoch"] = p1.get("epoch", "")
        row["phase1_macro_f1"]   = p1.get("eval_macro_f1", "")
        row["phase1_acc"]        = p1.get("eval_accuracy", "")
        row["phase1_spearman"]   = p1.get("eval_spearman", "")
        row["phase1_loss"]       = p1.get("eval_loss", "")
        row["phase2_best_epoch"] = p2.get("epoch", "")
        row["phase2_macro_f1"]   = p2.get("eval_macro_f1", "")
        row["phase2_acc"]        = p2.get("eval_accuracy", "")
        row["phase2_spearman"]   = p2.get("eval_spearman", "")
        row["phase2_loss"]       = p2.get("eval_loss", "")
    return row


def _frame_row(task_idx: int, task: dict, wall_time_s: float,
               result: dict | None, error: str, run_dir_rel: str) -> dict:
    row = {k: "" for k in FRAME_CSV_FIELDS}
    row.update({
        "task_idx":      task_idx,
        "label":         task["label"],
        "target":        task.get("target", ""),
        "langs":         str(task.get("langs", [])),
        "model_name":    task.get("model_name", ""),
        "learning_rate": task.get("learning_rate", ""),
        "num_epochs":    task.get("num_epochs", ""),
        "batch_size":    task.get("batch_size", ""),
        "wall_time_s":   wall_time_s,
        "run_dir":       run_dir_rel,
        "error":         error,
    })
    if result:
        cfg = result.get("cfg", {}) or {}
        p1  = result.get("phase1_best", {}) or {}
        p2  = result.get("phase2_best", {}) or {}
        row["model_name"] = cfg.get("model_name", row["model_name"])
        row["num_epochs"] = cfg.get("num_epochs", row["num_epochs"])
        row["batch_size"] = cfg.get("batch_size", row["batch_size"])
        row["target"]     = cfg.get("target",     row["target"])
        row["phase1_best_epoch"] = p1.get("epoch", "")
        row["phase1_macro_f1"]   = p1.get("eval_frame_macro_f1", "")
        row["phase1_f1_pos"]     = p1.get("eval_frame_f1_positive", "")
        row["phase1_f1_nobkg"]   = p1.get("eval_frame_macro_f1_nobkg", "")
        row["phase1_acc_pos"]    = p1.get("eval_frame_acc_pos", "")
        row["phase1_acc"]        = p1.get("eval_frame_accuracy", "")
        row["phase1_loss"]       = p1.get("eval_loss", "")
        row["phase2_best_epoch"] = p2.get("epoch", "")
        row["phase2_macro_f1"]   = p2.get("eval_frame_macro_f1", "")
        row["phase2_f1_pos"]     = p2.get("eval_frame_f1_positive", "")
        row["phase2_f1_nobkg"]   = p2.get("eval_frame_macro_f1_nobkg", "")
        row["phase2_acc_pos"]    = p2.get("eval_frame_acc_pos", "")
        row["phase2_acc"]        = p2.get("eval_frame_accuracy", "")
        row["phase2_loss"]       = p2.get("eval_loss", "")
    return row


def run_tasklist(
    tasks_path: Path,
    *,
    engine: str,
    mode: str | None,
    gpu: int | None,
    dry_run: bool,
    limit: int | None,
    session: str | None,
    redo_labels: set[str] | None = None,
    redo_all: bool = False,
) -> int:
    all_tasks = _load_tasks(tasks_path)
    tasks = all_tasks[:limit] if limit else all_tasks
    print(f"task-list file : {tasks_path.name}")
    _print_task_plan(tasks, engine)
    if dry_run:
        print(f"\n(dry-run; no tasks executed)")
        return 0

    # Chunk 16.1: validate redo labels against the tasklist before anything
    # touches the disk. A typo in --redo should error early, not silently
    # no-op into a SKIP sweep.
    task_labels = {t["label"] for t in tasks}
    if redo_all:
        effective_redo = set(task_labels)
    elif redo_labels:
        unknown = redo_labels - task_labels
        if unknown:
            raise ValueError(
                f"--redo label(s) not in tasklist: {sorted(unknown)}. "
                f"Known labels: {sorted(task_labels)}"
            )
        effective_redo = redo_labels
    else:
        effective_redo = set()

    is_throwaway = mode in ("test", "demo")
    if is_throwaway:
        # Throwaway modes stay flat under runs/{mode}/ — no session plumbing.
        os.environ.setdefault("MPLBACKEND", "Agg")
        ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
        list_root = resolve_run_root() / mode / f"{ts}_task_list"
    else:
        if not session:
            raise ValueError(
                "full-mode `sspx run tasklist` requires --session IDX|NAME. "
                "Create one with `sspx session new NAME --engine "
                f"{engine}`, then re-run with --session that_name."
            )
        sess = Registry().load().resolve(session)
        if sess.engine != engine:
            raise ValueError(
                f"session #{sess.idx} ({sess.name}) is engine={sess.engine}, "
                f"but --engine={engine}. Sessions are locked to one engine."
            )
        if sess.status != "open":
            raise ValueError(
                f"session #{sess.idx} ({sess.name}) is status={sess.status!r}. "
                f"Only open sessions accept new runs."
            )
        os.environ.setdefault("MPLBACKEND", "Agg")
        list_root = session_dir(sess)
    list_root.mkdir(parents=True, exist_ok=True)
    print(f"task-list root : {list_root}")

    (list_root / "tasks.json").write_text(json.dumps(tasks, indent=2))
    (list_root / "args.json").write_text(json.dumps({
        "engine": engine, "mode": mode, "gpu": gpu, "limit": limit,
        "session": session, "tasks_path": str(tasks_path),
    }, indent=2))

    # Chunk 12: list_root fingerprint — env + sspx version for the sweep as a
    # whole. Per-row config_snapshot.json lands inside each row folder when the
    # child runner calls write_run_snapshots.
    write_env_snapshot(list_root)
    write_sspx_version(list_root)

    csv_fields = INSTANCE_CSV_FIELDS if engine == "instance" else FRAME_CSV_FIELDS
    csv_path = list_root / "task_list_summary.csv"

    # Chunk 16.1: on a resume, wipe row folders + sentinels for labels the user
    # asked to redo, and rewrite the CSV so it reflects only "finished-well"
    # rows. Also drops any stale SKIPPED rows that a prior resume appended.
    if effective_redo:
        import shutil
        for lab in sorted(effective_redo):
            row_dir = list_root / lab
            if row_dir.exists():
                shutil.rmtree(row_dir)
                print(f"↻ redo {lab}: wiped {_rel(row_dir)}")
            else:
                print(f"↻ redo {lab}: no prior folder to wipe")
    if csv_path.exists():
        kept = _filter_prior_csv(csv_path, drop_labels=effective_redo)
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=csv_fields)
            w.writeheader()
            for r in kept:
                w.writerow({k: r.get(k, "") for k in csv_fields})
    else:
        with open(csv_path, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=csv_fields).writeheader()

    list_t0 = time.time()
    for task_idx, task in enumerate(tasks, 1):
        header = f" TASK {task_idx}/{len(tasks)}: {task['label']} "
        print(f"\n{'='*70}\n{header:=^70}\n{'='*70}")

        run_dir = list_root / task["label"]
        run_dir_rel = _rel(run_dir)
        row_sentinel = f"row_{task['label']}"
        result: dict | None = None
        error = ""
        t0 = time.time()

        # Chunk 12: SKIPPED semantics use the row sentinel, not folder existence.
        # A half-finished row has a run_dir but no .done_row_<label>, so a
        # re-run with --list-dir will re-run it. Fresh list_root -> no collision.
        if done_sentinel_exists(run_dir, row_sentinel):
            print(f"⏭️  SKIPPED (.done_{row_sentinel} present): {run_dir_rel}")
            error = "SKIPPED"
        else:
            try:
                task_type = task.get("task_type", "classification")
                if engine == "instance":
                    rc = _instance.run_instance(
                        target=task.get("target"),
                        mode=mode,
                        task_type=task_type,
                        gpu=gpu,
                        overrides=task,
                        run_dir_override=run_dir,
                    )
                else:
                    rc = _frame.run_frame(
                        target=task.get("target"),
                        mode=mode,
                        task_type=task_type,
                        gpu=gpu,
                        overrides=task,
                        run_dir_override=run_dir,
                    )
                if rc != 0:
                    error = f"runner exited with code {rc}"
                else:
                    result_path = run_dir / "_sspx_task_result.json"
                    if result_path.exists():
                        result = json.loads(result_path.read_text())
                    else:
                        error = "runner finished without writing _sspx_task_result.json"
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                print(f"\n💥 TASK {task['label']} FAILED:\n{traceback.format_exc()}",
                      file=sys.stderr)

        wall = round(time.time() - t0, 1)
        # Chunk 16.1: SKIPPED rows no longer append to the CSV. The surviving
        # row from the prior sweep is already preserved by the resume filter,
        # so re-appending would just create duplicates.
        if error != "SKIPPED":
            row_fn = _instance_row if engine == "instance" else _frame_row
            row = row_fn(task_idx, task, wall, result, error, run_dir_rel)
            with open(csv_path, "a", newline="") as f:
                csv.DictWriter(f, fieldnames=csv_fields).writerow(row)
        sys.stdout.flush(); sys.stderr.flush()

        # Chunk 12: row sentinel marks "this row completed cleanly" — the skip
        # gate on a --list-dir re-run. Only on empty error; SKIPPED rows already
        # had the sentinel so they stay; failed rows land no sentinel so they
        # re-run next time.
        if not error:
            write_done_sentinel(run_dir, row_sentinel, started_at=t0)

        elapsed = time.time() - list_t0
        remaining = len(tasks) - task_idx
        eta = elapsed / task_idx * remaining if task_idx else 0.0
        print(f"\n📊 task done in {wall}s  |  elapsed {int(elapsed//60)}m  |  "
              f"eta {int(eta//60)}m for {remaining} left")

    plot_path = list_root / "task_list_summary.png"
    try:
        _make_comparison_plot(csv_path, plot_path, engine)
    except Exception as exc:
        print(f"warning: plot failed ({type(exc).__name__}: {exc})", file=sys.stderr)

    total = int(time.time() - list_t0)
    print(f"\n{'='*70}")
    print(f"TASK LIST DONE in {total//60}m {total%60}s  ({len(tasks)} tasks)")
    print(f"summary CSV : {_rel(csv_path)}")
    print(f"summary PNG : {_rel(plot_path)}")
    print(f"per-task    : {_rel(list_root)}/<task_label>/")
    return 0


def _make_comparison_plot(csv_path: Path, out_path: Path, engine: str) -> None:
    """Horizontal bar chart of phase-2 metrics per task. Skips failed rows.
    Instance: macro F1 + accuracy. Frame: F1 positive + F1 macro-no-bkg + F1 macro."""
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = []
    with open(csv_path) as f:
        for r in csv.DictReader(f):
            if r.get("error"):
                continue
            try:
                if engine == "instance":
                    r["_macro"] = float(r["phase2_macro_f1"])
                    r["_acc"]   = float(r["phase2_acc"])
                else:
                    r["_fpos"]  = float(r["phase2_f1_pos"])
                    r["_nobkg"] = float(r["phase2_f1_nobkg"])
                    r["_macro"] = float(r["phase2_macro_f1"])
            except (TypeError, ValueError):
                continue
            rows.append(r)
    if not rows:
        print("no successful tasks to plot"); return

    if engine == "instance":
        rows.sort(key=lambda r: r["_macro"])
        labels = [r["label"] for r in rows]
        macro  = [r["_macro"] for r in rows]
        acc    = [r["_acc"]   for r in rows]
        y = np.arange(len(rows)); h = 0.4
        fig, ax = plt.subplots(figsize=(10, max(4, 0.55 * len(rows))))
        ax.barh(y - h/2, macro, height=h, label="macro F1", color="#4c78a8")
        ax.barh(y + h/2, acc,   height=h, label="accuracy", color="#f58518")
        for i, (m, a) in enumerate(zip(macro, acc)):
            ax.text(m + 0.005, i - h/2, f"{m:.3f}", va="center", fontsize=8)
            ax.text(a + 0.005, i + h/2, f"{a:.3f}", va="center", fontsize=8)
        ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=9)
        ax.set_xlabel("score (best TEST epoch)"); ax.set_xlim(0, 1.05)
        ax.set_title("Task list — instance classification")
        ax.legend(loc="lower right")
    else:
        rows.sort(key=lambda r: r["_fpos"])
        labels = [r["label"] for r in rows]
        fpos   = [r["_fpos"]  for r in rows]
        nobkg  = [r["_nobkg"] for r in rows]
        macro  = [r["_macro"] for r in rows]
        y = np.arange(len(rows)); h = 0.27
        fig, ax = plt.subplots(figsize=(10, max(4, 0.7 * len(rows))))
        ax.barh(y + h,   fpos,  height=h, label="F1 positive (binary)", color="#f58518")
        ax.barh(y,       nobkg, height=h, label="F1 macro no-bkg",      color="#54a24b")
        ax.barh(y - h,   macro, height=h, label="F1 macro (ref)",       color="#4c78a8")
        for i, (p, nb, m) in enumerate(zip(fpos, nobkg, macro)):
            ax.text(p  + 0.005, i + h, f"{p:.3f}",  va="center", fontsize=8)
            ax.text(nb + 0.005, i,     f"{nb:.3f}", va="center", fontsize=8)
            ax.text(m  + 0.005, i - h, f"{m:.3f}",  va="center", fontsize=8)
        ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=9)
        ax.set_xlabel("score (best TEST epoch)"); ax.set_xlim(0, 1.05)
        ax.set_title("Task list — frame classification")
        ax.legend(loc="lower right")

    plt.tight_layout()
    fig.savefig(out_path, dpi=120, bbox_inches="tight"); plt.close(fig)
    print(f"saved {out_path}")
