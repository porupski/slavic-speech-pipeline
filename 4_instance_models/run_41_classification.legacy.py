#!/usr/bin/env python3
"""run_41_classification — instance classification runner (chapter 4).

The command-line twin of 41_train_instance_classification.ipynb — same engine
(utils_instance_train.py), same 4_config.json, no interactive prompts. This is
the tool for FULL runs: launch it in tmux and walk away.

Usage:
  python run_41_classification.py                       # run_mode from 4_config.json, CPU
  python run_41_classification.py --mode demo --use_gpu # demo run on the reserved GPU
  python run_41_classification.py -m full --use_gpu -t parlaspeech_rs_fp_present

Device policy: CPU by default (safe, prompt-free). --use_gpu arms the reserved
GPU from 4_config.json (shared.reserved_gpu) — the explicit, non-interactive
replacement for the notebook's input-gated GPU guard. We NEVER touch another GPU.
"""

import argparse
import json
import os
import sys
from pathlib import Path

TASK_TYPE = "classification"
HERE = Path(__file__).resolve().parent
# Chunk 14.2: utils_instance_train.py moved to sspx/engines/instance_models/;
# this .legacy runner stays in the chapter dir until the 14.6 git rm.
sys.path.insert(0, str(HERE.parent / "sspx" / "engines" / "instance_models"))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--config", "-c", default=str(HERE / "4_config.json"),
                   help="path to 4_config.json")
    p.add_argument("--mode", "-m", choices=["test", "demo", "full"], default=None,
                   help="override run_mode from 4_config.json")
    p.add_argument("--target", "-t", default=None,
                   help="override the classification target preset from 4_config.json")
    p.add_argument("--use_gpu", action="store_true",
                   help="arm the reserved GPU (no prompt); default is CPU")
    p.add_argument("--session", default=None,
                   help="Chunk 10.5: session folder under runs/train_instance/. "
                        "None → auto from dataset name. Groups related runs.")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    # ── Environment — MUST precede the utils import (which imports torch) ────
    # CUDA_VISIBLE_DEVICES only takes effect if set before torch's first CUDA
    # call; MPLBACKEND=Agg keeps matplotlib headless for tmux/ssh runs.
    os.environ.setdefault("MPLBACKEND", "Agg")
    # Chunk 8: SSPX_GPU_OVERRIDE (set by `sspx train ... --gpu N`) wins over 4_config.json.
    reserved_gpu = os.environ.get("SSPX_GPU_OVERRIDE") or json.loads(Path(args.config).read_text())["shared"].get("reserved_gpu", "2")
    if args.use_gpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = reserved_gpu
        print(f"🚀 GPU mode — CUDA_VISIBLE_DEVICES={reserved_gpu}  "
              f"(physical GPU {reserved_gpu} → cuda:0 in-process)")
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        print(f"🖥️  CPU mode (pass --use_gpu to arm physical GPU {reserved_gpu})")

    import utils_instance_train as uit
    from utils_instance_train import (
        load_config, validate_config, resolve_device, print_config_summary,
        resolve_target, load_and_cap_splits, print_rough_eta,
        build_label_maps,
        make_run_dirs, load_feature_extractor, run_phase,
        print_recalibrated_eta, print_run_summary, plot_test_confusion, spot_check,
        mark, print_stage_breakdown, print_project_info,
    )
    mark("literal start")
    print_project_info()

    # ── Config ────────────────────────────────────────────────────────────────
    cfg, raw_config = load_config(args.config, task_type=TASK_TYPE, run_mode=args.mode)
    if args.target is not None:
        cfg.target = args.target
        resolve_target(cfg)
        if cfg.task_type != TASK_TYPE:
            raise SystemExit(f"--target {args.target!r} is a {cfg.task_type} preset; "
                             f"this runner is {TASK_TYPE}-only.")
    # Chunk 9: SSPX_TASK_JSON (set by `sspx run tasklist`) carries per-row Config overrides.
    _sspx_task_json = os.environ.get("SSPX_TASK_JSON")
    if _sspx_task_json:
        from dataclasses import fields as _dc_fields
        _overrides = {k: v for k, v in json.loads(_sspx_task_json).items()
                      if k not in {"label", "task_type"}}
        _valid = {f.name for f in _dc_fields(cfg)}
        _unknown = set(_overrides) - _valid
        if _unknown:
            raise SystemExit(f"SSPX_TASK_JSON: unknown Config fields {sorted(_unknown)}")
        for _k, _v in _overrides.items():
            setattr(cfg, _k, _v)
        if "target" in _overrides:
            resolve_target(cfg)
            if cfg.task_type != TASK_TYPE:
                raise SystemExit(f"SSPX_TASK_JSON target {cfg.target!r} is a {cfg.task_type} preset; "
                                 f"this runner is {TASK_TYPE}-only.")
    if args.session is not None:
        cfg.session = args.session   # Chunk 10.5: CLI --session wins over config/auto
    validate_config(cfg)
    device = resolve_device(cfg, use_cuda=args.use_gpu)
    if cfg.run_mode == "full" and device == "cpu":
        print("⚠️  full run on CPU — this will take a very long time. "
              "Did you forget --use_gpu?")
    print("✅ config valid\n")
    print_config_summary(cfg, device)

    # ── Data ──────────────────────────────────────────────────────────────────
    mark("data prep")
    train_records, dev_records, test_records = load_and_cap_splits(cfg)
    print_rough_eta(len(train_records), len(dev_records), cfg)

    # ── Labels & mappings ─────────────────────────────────────────────────────
    label2id, id2label, num_labels = build_label_maps(cfg, train_records, dev_records, test_records)
    normalizer = None   # regression-only; defined for twin-identical engine calls

    # ── Run ───────────────────────────────────────────────────────────────────
    # Chunk 9: SSPX_RUN_DIR_OVERRIDE (set by `sspx run tasklist`) pins the run folder
    # to `<list_root>/<row.label>/` so all rows in a sweep share one list_root.
    _sspx_run_override = os.environ.get("SSPX_RUN_DIR_OVERRIDE")
    if _sspx_run_override:
        run_dir = Path(_sspx_run_override)
        model_dir = run_dir / "_model"
        run_dir.mkdir(parents=True, exist_ok=True)
        model_dir.mkdir(parents=True, exist_ok=True)
        run_name = run_dir.name
    else:
        run_dir, model_dir, run_name = make_run_dirs(cfg, train_records, normalizer=normalizer)

    # Chunk 12: per-run reproducibility snapshots. Called once per run_dir,
    # regardless of how it was created (tasklist override OR make_run_dirs).
    from sspx._legacy.snapshots import write_run_snapshots
    write_run_snapshots(run_dir, cfg, raw_config=raw_config)

    feature_extractor = load_feature_extractor(cfg)

    mark("model prep")
    phase1_results, phase1_best = run_phase(
        phase_name="phase1_dev",
        train_records=train_records, eval_records=dev_records,
        eval_split_name="DEV", save_best_model=False,
        cfg=cfg, run_dir=run_dir, model_dir=model_dir,
        feature_extractor=feature_extractor,
        label2id=label2id, id2label=id2label, device=device,
        normalizer=normalizer,
    )
    mark("end phase 1")

    print_recalibrated_eta(len(train_records), len(dev_records), cfg)
    phase2_results, phase2_best = run_phase(
        phase_name="phase2_test",
        train_records=train_records + dev_records, eval_records=test_records,
        eval_split_name="TEST", save_best_model=True,
        cfg=cfg, run_dir=run_dir, model_dir=model_dir,
        feature_extractor=feature_extractor,
        label2id=label2id, id2label=id2label, device=device,
        normalizer=normalizer,
    )
    mark("end phase 2")

    # ── Report ────────────────────────────────────────────────────────────────
    print_run_summary(cfg, run_name, run_dir, model_dir, phase1_best, phase2_best,
                      normalizer=normalizer)
    plot_test_confusion(run_dir, phase2_best, label2id, cfg.label_order, show=False)
    spot_check(run_dir, phase2_best, cfg.task_type)

    # Chunk 9: emit a result file so `sspx run tasklist` can aggregate per-row metrics.
    from dataclasses import asdict as _asdict
    _sspx_result = {"phase1_best": phase1_best, "phase2_best": phase2_best,
                    "cfg": _asdict(cfg)}
    (run_dir / "_sspx_task_result.json").write_text(
        json.dumps(_sspx_result, indent=2, default=str))

    mark("end script")
    print_stage_breakdown()


if __name__ == "__main__":
    main()
