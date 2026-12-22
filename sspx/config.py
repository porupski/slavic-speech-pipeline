"""sspx.config — layered config resolver (SCAFFOLD).

version:  2026-12-22 13:35
author:   Ivan Porupski
changed:  Chunk 4b — scaffold. Wires in Chunk 8.

Precedence (later wins): dataclass default -> shared -> task_type ->
modes[run_mode] -> tasklist row -> CLI flag. See BLUEPRINT.md -> Hard rules -> 3.
"""
