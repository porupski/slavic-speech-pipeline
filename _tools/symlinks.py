"""
Report broken symlinks under `data/` and friends.

version:  2026-12-22 12:00
author:   Ivan Porupski
changed:  new file (Chunk 1). Mirrors the `find -xtype l` preflight the project-code profile requires.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCAN_DIRS = ["data", "models", "runs", "stock_models"]


def iter_broken(root: Path) -> list[Path]:
    broken: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        for name in list(dirnames) + list(filenames):
            full = Path(dirpath) / name
            if full.is_symlink() and not full.exists():
                broken.append(full)
    return broken


def main() -> int:
    total = 0
    for sub in SCAN_DIRS:
        root = REPO_ROOT / sub
        if not root.exists():
            continue
        broken = iter_broken(root)
        total += len(broken)
        print(f"symlinks.py: {sub}: {len(broken)} broken")
        for path in broken:
            print(f"  {path.relative_to(REPO_ROOT)}")
    if total > 0:
        return 1
    print("symlinks.py: 0 broken links across scanned folders")
    return 0


if __name__ == "__main__":
    sys.exit(main())
