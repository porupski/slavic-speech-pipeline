#!/usr/bin/env python3
"""run_63_frame_classification_inference — deprecation shim. Forwards to `sspx infer`.

Removed on 2027-03-01. Original runner preserved at
run_63_frame_classification_inference.legacy.py as a read-only reference.
See LOG.md Chunk 11 for context.

Usage (unchanged from the original):
  python run_63_frame_classification_inference.py --task fp
  python run_63_frame_classification_inference.py --task fp --mode demo --use_gpu
  python run_63_frame_classification_inference.py -t primary_stress -m full --use_gpu --audio_dir /path/to/wavs

What this shim does:
  1. Parses the legacy argparse surface 1:1.
  2. Prints `"DEPRECATED. Use sspx ..."` to stderr.
  3. Dispatches in-process via `from sspx.cli import app`.

`--config PATH` other than the default is rejected (sspx verbs do not expose
a `--config` override yet). Invoke
`run_63_frame_classification_inference.legacy.py` directly if you need
custom-config semantics.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
_DEFAULT_CONFIG = HERE / "6_config.json"


def _reserved_gpu() -> str:
    return str(json.loads(_DEFAULT_CONFIG.read_text())["shared"].get("reserved_gpu", "2"))


def _reject_custom_config(config_path: str) -> None:
    if Path(config_path).resolve() != _DEFAULT_CONFIG.resolve():
        print(
            f"DEPRECATED. --config override ({config_path!r}) is not supported by the sspx shim. "
            f"Use `cd {HERE.name} && sspx infer ...` with the default 6_config.json in cwd, "
            f"or invoke run_63_frame_classification_inference.legacy.py directly for the legacy flag surface.",
            file=sys.stderr,
        )
        raise SystemExit(2)


def _dispatch_sspx(sspx_argv: list[str]) -> None:
    pretty = " ".join(sspx_argv)
    print(f"DEPRECATED. Use sspx {pretty}. This shim will be removed on 2027-03-01.", file=sys.stderr)
    saved = sys.argv
    sys.argv = ["sspx"] + sspx_argv
    try:
        from sspx.cli import app as _sspx_app
        _sspx_app()
    finally:
        sys.argv = saved


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--config", "-c", default=str(_DEFAULT_CONFIG),
                   help="path to 6_config.json")
    p.add_argument("--task", "-t", required=True,
                   help="task key under 6_tasks.json/frame_classification")
    p.add_argument("--mode", "-m", choices=["test", "demo", "full"], default="full",
                   help="override run_mode from 6_config.json")
    p.add_argument("--run_name", "-r", default=None,
                   help="pin the run folder name (default: auto)")
    p.add_argument("--audio_dir", default=None,
                   help="override 6_config.json audio_dir; points at a FOLDER")
    p.add_argument("--model_name", default=None,
                   help="override the task's model_name (HF repo id, local checkpoint dir, or 'auto')")
    p.add_argument("--use_gpu", action="store_true",
                   help="arm the reserved GPU (no prompt); default is CPU")
    p.add_argument("--session", default=None,
                   help="Chunk 10.5: session folder under runs/inference_frame/. "
                        "None → auto from Path(audio_dir).name. Groups related runs.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    _reject_custom_config(args.config)

    sspx_argv = ["infer", "-t", args.task, "-m", args.mode]
    if args.audio_dir is not None:
        sspx_argv += ["--audio", args.audio_dir]
    if args.model_name is not None:
        sspx_argv += ["--model-name", args.model_name]
    if args.run_name is not None:
        sspx_argv += ["--run-name", args.run_name]
    if args.use_gpu:
        sspx_argv += ["--gpu", _reserved_gpu()]
    if args.session is not None:
        sspx_argv += ["--session", args.session]

    _dispatch_sspx(sspx_argv)


if __name__ == "__main__":
    main()
