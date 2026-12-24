"""sspx._legacy.download — thin wrapper around sspx.engines.data_prep.utils_download.

version:  2026-12-23 18:00
author:   Ivan Porupski
changed:  Chunk 14.2 — resolve the utils_download module via a proper package
          import and the dataset_registry.json via importlib.resources, after
          the 14.2 move of 1_data_prep/utils_download.py + 10a_dataset_registry.json
          into sspx/engines/data_prep/. The Chunk 6 sys.path shim is gone.
"""
from __future__ import annotations

import json
import os
from datetime import datetime
from importlib.resources import files
from pathlib import Path
from typing import Any

from sspx.engines.data_prep import utils_download as _udl
from sspx._legacy.paths import resolve_repo_root

REPO_ROOT = resolve_repo_root()
HF_CACHE_DIR = REPO_ROOT / "stock_models"
LOG_FILENAME = "sspx_download.log"

ENGINE_DIR = files("sspx.engines.data_prep")

load_registry = _udl.load_registry
resolve_datasets = _udl.resolve_datasets
iter_files = _udl.iter_files
download_clarin_file = _udl.download_clarin_file


def _now_iso() -> str:
    return datetime.now().strftime("%Y-%m-%dT%H:%M:%S")


def _append_log(log_path: Path, record: dict[str, Any]) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def download_clarin_dataset(key: str, *, dry_run: bool = False, force: bool = False) -> list[Path]:
    """Download one CLARIN dataset (or a shorthand that expands to several).

    Returns the list of dest paths that were touched (or would be touched for dry_run).
    Writes one JSONL line per file attempt into `data/raw/<dataset>/sspx_download.log`.
    """
    registry = load_registry(ENGINE_DIR)
    dataset_names = resolve_datasets([key], registry)
    touched: list[Path] = []

    for ds_name in dataset_names:
        spec = registry["datasets"][ds_name]
        if spec["source"] != "clarin":
            raise ValueError(f"{ds_name!r} is a {spec['source']!r} source, not clarin")
        target_dir = REPO_ROOT / spec["target_dir"]
        log_path = target_dir / LOG_FILENAME
        for item in iter_files(spec):
            dest = target_dir / item["name"]
            url = f"{spec['base_url']}/{item['name']}"
            record: dict[str, Any] = {
                "ts": _now_iso(),
                "source": "clarin",
                "dataset": ds_name,
                "file": item["name"],
                "size_mb_declared": item.get("size_mb", 0),
                "url": url,
                "dest": str(dest.relative_to(REPO_ROOT)),
                "force": force,
                "dry_run": dry_run,
            }
            if dry_run:
                record["outcome"] = "dry_run"
            else:
                try:
                    download_clarin_file(url, dest, force=force)
                    record["outcome"] = "ok"
                    record["bytes_on_disk"] = dest.stat().st_size if dest.exists() else 0
                except Exception as exc:
                    record["outcome"] = "error"
                    record["error"] = f"{exc.__class__.__name__}: {exc}"
            _append_log(log_path, record)
            touched.append(dest)
    return touched


def download_hf_repo(repo_id: str, *, dry_run: bool = False, force: bool = False,
                     repo_type: str = "model") -> Path:
    """Download a HF snapshot into the project's shared HF cache (stock_models/hub).

    Sets HF_HOME=<repo>/stock_models before importing huggingface_hub so the
    bytes land under the project's shared cache. Writes a JSONL log next to the
    cache dir for this repo (`stock_models/hub/<type>s--<org>--<name>/sspx_download.log`).
    """
    HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(HF_CACHE_DIR))

    org_name = repo_id.replace("/", "--")
    type_prefix = {"model": "models", "dataset": "datasets", "space": "spaces"}.get(repo_type, "models")
    repo_cache_dir = HF_CACHE_DIR / "hub" / f"{type_prefix}--{org_name}"
    log_path = repo_cache_dir / LOG_FILENAME

    record: dict[str, Any] = {
        "ts": _now_iso(),
        "source": "hf",
        "repo_id": repo_id,
        "repo_type": repo_type,
        "hf_home": os.environ["HF_HOME"],
        "force": force,
        "dry_run": dry_run,
    }

    if dry_run:
        record["outcome"] = "dry_run"
        record["would_write_to"] = str(repo_cache_dir.relative_to(REPO_ROOT))
        _append_log(log_path, record)
        return repo_cache_dir

    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        record["outcome"] = "error"
        record["error"] = f"huggingface_hub not installed: {exc}"
        _append_log(log_path, record)
        raise

    try:
        snapshot_path = Path(snapshot_download(
            repo_id=repo_id,
            repo_type=repo_type,
            force_download=force,
        ))
        record["outcome"] = "ok"
        record["snapshot_path"] = str(snapshot_path)
        _append_log(log_path, record)
        return snapshot_path
    except Exception as exc:
        record["outcome"] = "error"
        record["error"] = f"{exc.__class__.__name__}: {exc}"
        _append_log(log_path, record)
        raise
