"""
Validate every relative markdown link in the ICM shell files.

version:  2026-12-22 12:00
author:   Ivan Porupski
changed:  new file (Chunk 1).
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

ROOTED_MD_GLOBS = [
    "AGENTS.md",
    "CONTEXT.md",
    "BLUEPRINT.md",
    "LOG.md",
    "COMMANDS.md",
    "PACK_CONTRIBUTIONS.md",
    "README.md",
    "_shared/*.md",
    "_meta/*.md",
    "[0-9]_*/CONTEXT.md",
]

LINK_RE = re.compile(r"\[[^\]]*\]\(([^)]+)\)")
BACKTICK_PATH_RE = re.compile(r"`([^`\s]+/[^`\s]*)`")

SKIP_SCHEMES = ("http://", "https://", "mailto:", "ftp://", "#")

OUTPUT_ROOTS = (
    "../runs/",
    "../data/",
    "../models/",
    "../stock_models/",
    "runs/",
    "data/",
    "models/",
    "stock_models/",
)


def iter_md_files() -> list[Path]:
    files: list[Path] = []
    for pattern in ROOTED_MD_GLOBS:
        files.extend(sorted(REPO_ROOT.glob(pattern)))
    return files


def check_target(src: Path, raw: str) -> str | None:
    if raw.startswith(SKIP_SCHEMES):
        return None
    if any(ch in raw for ch in ("{", "}", "<", ">", "*")):
        return None
    if "__pycache__" in raw:
        return None
    if raw.startswith(OUTPUT_ROOTS):
        return None
    target = raw.split("#", 1)[0].strip()
    if not target:
        return None
    if target.startswith("/"):
        candidate = Path(target)
    else:
        candidate = (src.parent / target).resolve()
    if candidate.exists():
        return None
    return f"{src.relative_to(REPO_ROOT)}: missing -> {raw}"


def main() -> int:
    failures: list[str] = []
    checked = 0
    for src in iter_md_files():
        text = src.read_text(encoding="utf-8")
        for match in LINK_RE.finditer(text):
            checked += 1
            err = check_target(src, match.group(1))
            if err:
                failures.append(err)
        for match in BACKTICK_PATH_RE.finditer(text):
            raw = match.group(1)
            if raw.startswith(SKIP_SCHEMES):
                continue
            if not (raw.startswith("/") or raw.startswith("./") or raw.startswith("../")):
                continue
            checked += 1
            err = check_target(src, raw)
            if err:
                failures.append(err)
    if failures:
        print(f"links.py: {len(failures)} broken of {checked} checked")
        for line in failures:
            print(f"  {line}")
        return 1
    print(f"links.py: {checked} links OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
