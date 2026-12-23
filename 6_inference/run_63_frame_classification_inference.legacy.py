#!/usr/bin/env python3
"""run_63_frame_classification_inference — frame-classification inference runner (chapter 6).

The command-line twin of 63_frame_classification_inference.ipynb — same engine
(utils_frame_infer.py), same 6_config.json, no interactive prompts. This is the
tool for FULL inference runs: launch it in tmux and walk away.

Usage:
  python run_63_frame_classification_inference.py --task fp -m demo -r fp_demo --use_gpu
  python run_63_frame_classification_inference.py --task primary_stress -m demo -r ps_demo --use_gpu
  python run_63_frame_classification_inference.py --task fp -m full -r fp_full --use_gpu --audio_dir data/inference_input/parliamentary

Device policy: CPU by default (safe, prompt-free). --use_gpu arms the reserved
GPU from 6_config.json (shared.reserved_gpu) — the explicit, non-interactive
replacement for the notebook's input-gated GPU guard. We NEVER touch another GPU.
"""

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
# Chunk 14.2: utils_frame_infer.py moved to sspx/engines/inference/;
# this .legacy runner stays in the chapter dir until the 14.6 git rm.
sys.path.insert(0, str(HERE.parent / "sspx" / "engines" / "inference"))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--config", "-c", default=str(HERE / "6_config.json"),
                   help="path to 6_config.json")
    p.add_argument("--task", "-t", required=True,
                   help="task key under 6_tasks.json/frame_classification "
                        "(e.g. 'fp', 'primary_stress')")
    p.add_argument("--mode", "-m", choices=["test", "demo", "full"], default="full",
                   help="run_mode; caps cap_files")
    p.add_argument("--run_name", "-r", default=None,
                   help="name of the output run folder under runs/. "
                        "Omit → auto-generate from cfg (Ch3-style).")
    p.add_argument("--audio_dir", default=None,
                   help="override cfg.audio_dir (relative to project root or absolute)")
    p.add_argument("--model_name", default=None,
                   help="override cfg.model_name (HF repo id or local checkpoint dir)")
    p.add_argument("--use_gpu", action="store_true",
                   help="arm the reserved GPU (no prompt); default is CPU")
    p.add_argument("--session", default=None,
                   help="Chunk 10.5: session folder under runs/inference_frame/. "
                        "None → auto from Path(audio_dir).name. Groups related runs.")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    # ── Environment — MUST precede the utils import (which imports torch) ────
    # CUDA_VISIBLE_DEVICES only takes effect if set before torch's first CUDA
    # call; MPLBACKEND=Agg keeps matplotlib headless for tmux/ssh runs.
    os.environ.setdefault("MPLBACKEND", "Agg")
    # Chunk 10: SSPX_GPU_OVERRIDE (set by `sspx infer ... --gpu N`) wins over 6_config.json.
    reserved_gpu = os.environ.get("SSPX_GPU_OVERRIDE") or json.loads(Path(args.config).read_text())["shared"].get("reserved_gpu", "2")
    if args.use_gpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = reserved_gpu
        print(f"🚀 GPU mode — CUDA_VISIBLE_DEVICES={reserved_gpu}  "
              f"(physical GPU {reserved_gpu} → cuda:0 in-process)")
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        print(f"🖥️  CPU mode (pass `sspx infer ... --gpu {reserved_gpu}` or the legacy `--use_gpu` flag to arm physical GPU {reserved_gpu})")

    import utils_frame_infer as ufi
    from utils_frame_infer import (
        load_config, print_config_summary, resolve_device,
        run_inference, sample_plot_examples, N_PLOT_EXAMPLES,
        print_project_info,
    )
    print_project_info()

    # ── Config ────────────────────────────────────────────────────────────────
    cfg = load_config(args.config, run_mode=args.mode, task=args.task)
    cfg.use_cuda = args.use_gpu
    if args.audio_dir is not None:
        cfg.audio_dir = args.audio_dir
    if args.model_name is not None:
        cfg.model_name = args.model_name
    if args.session is not None:
        cfg.session = args.session   # Chunk 10.5: CLI --session wins over auto-from-audio_dir

    device = resolve_device(cfg)
    if cfg.run_mode == "full" and device == "cpu":
        print("⚠️  full inference run on CPU — this will be slow. "
              "Did you forget --use_gpu?")
    print_config_summary(cfg, device)

    # ── Run ───────────────────────────────────────────────────────────────────
    result = run_inference(cfg, run_name=args.run_name)

    # ── Sample plots ──────────────────────────────────────────────────────────
    sample_plot_examples(result["out_jsonl"], result["run_dir"],
                         n=N_PLOT_EXAMPLES, show=False)


if __name__ == "__main__":
    main()
