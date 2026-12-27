"""sspx.sessions — persistent, indexed training sessions.

version:  2026-12-25
author:   Ivan Porupski
changed:  Chunk 16 — new module. Sessions replace the old twin concepts of
          (a) a timestamped tasklist root (`{ts}_task_list/`) and
          (b) the auto-dataset-name `session` field on the train configs.

Shape:
  A session is an indexed, persistent handle for ONE eventual best model.
  Registry file: `runs/_sessions.json`. One row per session. Status is one
  of "open" (default) or "deleted" (soft rm — row stays, idx stays taken).
  Nuke removes the row entirely so its idx is reusable.

  Run folder contract (full mode):
    runs/{train_instance,train_frame}/{idx}_{name}/{YYYY-MM-DD}_{HHMMSS}_{data}_{model}_{target}/

  Throwaway modes (test/demo) stay flat and never touch the registry.

Public API:
  Registry(path).load() / .save()
  Registry.new(name, engine) -> Session
  Registry.resolve(key) -> Session
  Registry.list_all() -> list[Session]
  Registry.soft_rm(key) -> Session
  Registry.nuke(key) -> Session

  session_dir(session) -> Path
  default_registry_path() -> Path
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path

from sspx._legacy.paths import resolve_run_root

SCHEMA_VERSION = 1
REGISTRY_NAME = "_sessions.json"
VALID_ENGINES = ("instance", "frame")
VALID_STATUSES = ("open", "deleted", "done")

_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")


def default_registry_path() -> Path:
    return resolve_run_root() / REGISTRY_NAME


@dataclass
class Session:
    idx: int
    name: str
    engine: str              # "instance" | "frame"
    status: str              # "open" | "deleted" | "done"
    created: str             # ISO-8601 local
    winner_path: str = ""    # set on finalize
    winner_metric: str = ""  # set on finalize
    winner_score: float | None = None  # set on finalize

    @property
    def bucket(self) -> str:
        return f"train_{self.engine}"

    @property
    def dir_name(self) -> str:
        return f"{self.idx}_{self.name}"

    def to_dict(self) -> dict:
        return asdict(self)


def _session_from_dict(d: dict) -> Session:
    """Load a Session from a registry dict, tolerating missing optional fields."""
    return Session(
        idx=d["idx"],
        name=d["name"],
        engine=d["engine"],
        status=d["status"],
        created=d["created"],
        winner_path=d.get("winner_path", ""),
        winner_metric=d.get("winner_metric", ""),
        winner_score=d.get("winner_score"),
    )


def session_dir(session: Session) -> Path:
    """Absolute path to this session's run folder (parent of the per-task dirs)."""
    return resolve_run_root() / session.bucket / session.dir_name


class RegistryError(ValueError):
    """Raised for any registry lookup / validation / schema failure.

    Inherits from ValueError so that call sites that catch (ValueError,
    FileNotFoundError) — common in the CLI dispatchers — handle it uniformly.
    """


class Registry:
    def __init__(self, path: Path | None = None):
        self.path = path or default_registry_path()
        self._sessions: list[Session] = []
        self._loaded = False

    # -- I/O ------------------------------------------------------------- #

    def load(self) -> "Registry":
        if not self.path.exists():
            self._sessions = []
            self._loaded = True
            return self
        try:
            raw = json.loads(self.path.read_text())
        except json.JSONDecodeError as exc:
            raise RegistryError(f"cannot parse {self.path}: {exc}") from exc
        if not isinstance(raw, dict) or "sessions" not in raw:
            raise RegistryError(f"{self.path}: expected object with 'sessions' key")
        ver = raw.get("schema_version")
        if ver != SCHEMA_VERSION:
            raise RegistryError(
                f"{self.path}: schema_version={ver}, this sspx expects {SCHEMA_VERSION}"
            )
        self._sessions = [_session_from_dict(row) for row in raw["sessions"]]
        self._loaded = True
        return self

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": SCHEMA_VERSION,
            "sessions": [s.to_dict() for s in self._sessions],
        }
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2) + "\n")
        tmp.replace(self.path)

    # -- Queries --------------------------------------------------------- #

    def list_all(self) -> list[Session]:
        self._ensure_loaded()
        return list(self._sessions)

    def resolve(self, key: str) -> Session:
        """Look up by idx (digit string) or name. Raises RegistryError on miss."""
        self._ensure_loaded()
        if key.isdigit():
            idx = int(key)
            for s in self._sessions:
                if s.idx == idx:
                    return s
            raise RegistryError(f"no session with idx {idx}")
        for s in self._sessions:
            if s.name == key:
                return s
        raise RegistryError(f"no session named {key!r}")

    def _next_index(self) -> int:
        """Smallest positive integer not currently used by any row (open OR deleted).

        Nuked rows are gone from the registry, so their idx is reusable here.
        Soft-rm'd rows are still present, so their idx stays taken.
        """
        used = {s.idx for s in self._sessions}
        n = 1
        while n in used:
            n += 1
        return n

    # -- Mutations ------------------------------------------------------- #

    def new(self, name: str, engine: str) -> Session:
        self._ensure_loaded()
        if engine not in VALID_ENGINES:
            raise RegistryError(f"engine must be one of {VALID_ENGINES}, got {engine!r}")
        if not _NAME_RE.match(name):
            raise RegistryError(
                f"name {name!r} must start with a letter or digit and contain only "
                f"letters, digits, underscores, hyphens"
            )
        if name.isdigit():
            raise RegistryError(
                f"name {name!r} is numeric-only; that would collide with idx lookups. "
                f"Add a letter."
            )
        for s in self._sessions:
            if s.name == name and s.status == "open":
                raise RegistryError(
                    f"session name {name!r} already in use by idx {s.idx} (status=open). "
                    f"Soft-rm or nuke it first, or pick a new name."
                )

        idx = self._next_index()
        sess = Session(
            idx=idx,
            name=name,
            engine=engine,
            status="open",
            created=datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
        )
        self._sessions.append(sess)
        self._sessions.sort(key=lambda s: s.idx)
        session_dir(sess).mkdir(parents=True, exist_ok=True)
        self.save()
        return sess

    def soft_rm(self, key: str) -> Session:
        """Mark deleted. Row + idx stay in registry; folder is removed from disk."""
        sess = self.resolve(key)
        if sess.status == "deleted":
            raise RegistryError(f"session {sess.idx} ({sess.name}) is already deleted")
        import shutil
        d = session_dir(sess)
        if d.exists():
            shutil.rmtree(d)
        sess.status = "deleted"
        self.save()
        return sess

    def nuke(self, key: str) -> Session:
        """Remove row from registry entirely. idx is reusable. Folder is deleted."""
        sess = self.resolve(key)
        import shutil
        d = session_dir(sess)
        if d.exists():
            shutil.rmtree(d)
        self._sessions = [s for s in self._sessions if s.idx != sess.idx]
        self.save()
        return sess

    def finalize(
        self,
        key: str,
        *,
        winner_path: str,
        winner_metric: str,
        winner_score: float,
    ) -> Session:
        """Flip status to done and record the winning model's provenance."""
        self._ensure_loaded()
        sess = self.resolve(key)
        if sess.status == "deleted":
            raise RegistryError(
                f"session {sess.idx} ({sess.name}) is deleted; cannot finalize"
            )
        if sess.status == "done":
            raise RegistryError(
                f"session {sess.idx} ({sess.name}) is already done"
            )
        sess.status = "done"
        sess.winner_path = winner_path
        sess.winner_metric = winner_metric
        sess.winner_score = winner_score
        self.save()
        return sess

    # -- helpers --------------------------------------------------------- #

    def _ensure_loaded(self) -> None:
        if not self._loaded:
            self.load()


def dir_size_bytes(path: Path) -> int:
    """Recursive byte count. Returns 0 if path is missing. Ignores symlinks."""
    if not path.exists():
        return 0
    total = 0
    for p in path.rglob("*"):
        if p.is_file() and not p.is_symlink():
            try:
                total += p.stat().st_size
            except OSError:
                pass
    return total


def human_bytes(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024:
            return f"{n:.1f} {unit}" if unit != "B" else f"{n} B"
        n /= 1024
    return f"{n:.1f} PB"
