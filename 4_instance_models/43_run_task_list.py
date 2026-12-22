#!/usr/bin/env python3
"""43_run_task_list — deprecation shim. Forwards to `sspx run tasklist` (instance engine).

Removed on 2027-03-01. Original runner preserved at 43_run_task_list.legacy.py
as a read-only reference. See LOG.md Chunk 11 for context.

Usage (unchanged from the original):
  python 43_run_task_list.py                              # task_list.json in cwd, demo mode, CPU
  python 43_run_task_list.py --mode test --use_gpu --limit 2
  python 43_run_task_list.py --tasks task_list_SMOKE.json --use_gpu

What this shim does:
  1. Parses the legacy argparse surface 1:1.
  2. `os.chdir(HERE)` so `sspx run tasklist` auto-detects engine=instance from cwd.
  3. Prints `"DEPRECATED. Use sspx ..."` to stderr.
  4. Dispatches in-process via `from sspx.cli import app`.

`--config PATH` other than the default is rejected (sspx verbs do not expose
a `--config` override yet). Invoke `43_run_task_list.legacy.py` directly
if you need custom-config semantics.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
_DEFAULT_CONFIG = HERE / "4_config.json"
_DEFAULT_TASKS = HERE / "task_list.json"


def _reserved_gpu() -> str:
    return str(json.loads(_DEFAULT_CONFIG.read_text())["shared"].get("reserved_gpu", "2"))


def _reject_custom_config(config_path: str) -> None:
    if Path(config_path).resolve() != _DEFAULT_CONFIG.resolve():
        print(
            f"DEPRECATED. --config override ({config_path!r}) is not supported by the sspx shim. "
            f"Use `cd {HERE.name} && sspx run tasklist ...` with the default 4_config.json in cwd, "
            f"or invoke 43_run_task_list.legacy.py directly for the legacy flag surface.",
            file=sys.stderr,
        )
        raise SystemExit(2)


def _dispatch_sspx(sspx_argv: list[str]) -> None:
    pretty = " ".join(sspx_argv)
    print(f"DEPRECATED. Use sspx {pretty}. This shim will be removed on 2027-03-01.", file=sys.stderr)
    saved_argv = sys.argv
    saved_cwd = os.getcwd()
    sys.argv = ["sspx"] + sspx_argv
    os.chdir(HERE)   # sspx run tasklist auto-detects engine from cwd basename
    try:
        from sspx.cli import app as _sspx_app
        _sspx_app()
    finally:
        sys.argv = saved_argv
        os.chdir(saved_cwd)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--config", "-c", default=str(_DEFAULT_CONFIG),
                   help="path to 4_config.json")
    p.add_argument("--mode", "-m", choices=["test", "demo", "full"], default="demo",
                   help="override run_mode from 4_config.json")
    p.add_argument("--use_gpu", action="store_true",
                   help="arm the reserved GPU (no prompt); default is CPU")
    p.add_argument("--dry_run", action="store_true",
                   help="list the tasks the sweep would run, then exit")
    p.add_argument("--limit", type=int, default=None,
                   help="run only the first N tasks (smoke test)")
    p.add_argument("--list_dir", default=None,
                   help="reuse a prior list-root name (default: timestamped). Rows whose output folder already exists are SKIPPED.")
    p.add_argument("--tasks", default=str(_DEFAULT_TASKS),
                   help="path to task_list.json")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    _reject_custom_config(args.config)

    sspx_argv = ["run", "tasklist", args.tasks, "-m", args.mode]
    if args.use_gpu:
        sspx_argv += ["--gpu", _reserved_gpu()]
    if args.dry_run:
        sspx_argv += ["--dry-run"]
    if args.limit is not None:
        sspx_argv += ["--limit", str(args.limit)]
    if args.list_dir is not None:
        sspx_argv += ["--list-dir", args.list_dir]

    _dispatch_sspx(sspx_argv)


if __name__ == "__main__":
    main()
