"""
Generate `_index.md` for folders that carry a shelf of same-shaped records.

version:  2026-12-22 12:00
author:   Ivan Porupski
changed:  new file (Chunk 1). Stub: scans for shelves and reports no-op until Chunk 3 wires per-stage CONTEXT.md.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

SHELF_CANDIDATES: list[Path] = []


def main() -> int:
    if not SHELF_CANDIDATES:
        print("index.py: no shelves registered. Add a path to SHELF_CANDIDATES when a shelf lands.")
        return 0
    for folder in SHELF_CANDIDATES:
        print(f"index.py: would index {folder.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
