"""Per-artifact incremental result cache for UX Lint.

WHAT THIS FILE IS
    A content-addressed cache of rule results per artifact (one source file, one UI snapshot). The key is
    ``sha256(kind | artifact bytes | ruleset digest | thresholds/config digest | package version)``, so an
    unchanged file costs one hash and one file read, and any change to a rule's logic, a threshold or the
    file itself is a miss by construction, never a stale hit. The gate platform's own cache keys a whole
    gate on all its files; this one is finer (per file), which is what makes a pre-commit run after
    touching one file cost one file.

HOW IT'S REACHED
    ``UxCache(directory)`` is created by ``gates``/``cli``/``eval.runner``; ``get``/``put`` wrap every
    analysis. ``stats()`` reports hits, misses and bytes for the eval's cache-hit-rate metric.

INVARIANTS
    * Only complete results are stored (a rule failure raises before ``put``); there is no "unknown"
      entry that could turn a transient failure into a sticky pass.
    * Writes are temp-file + ``os.replace``: a reader sees a whole entry or none, two processes cannot
      corrupt each other.
    * Entries older than ``ttl_s`` (default 14 days) are misses; ``prune`` removes them and the oldest
      entries beyond ``max_bytes``.
    * The cache never reads or stores the artifact itself, only the findings.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence

from . import __version__
from .rules import UxFinding

DEFAULT_TTL_S = 14 * 86400
DEFAULT_MAX_BYTES = 256 * 1024 * 1024


def default_dir() -> Path:
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return Path(os.environ.get("UXLINT_CACHE_DIR") or os.path.join(base, "agent-tools", "uxlint"))


def digest_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def key_for(kind: str, artifact_digests: Sequence[str], ruleset: str, config: str) -> str:
    blob = json.dumps([kind, list(artifact_digests), ruleset, config, __version__], separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


@dataclass
class CacheStats:
    hits: int = 0
    misses: int = 0
    stored: int = 0

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0


class UxCache:
    def __init__(self, directory: Optional[Path] = None, *, enabled: bool = True, ttl_s: int = DEFAULT_TTL_S,
                 max_bytes: int = DEFAULT_MAX_BYTES) -> None:
        self.directory = Path(directory) if directory is not None else default_dir()
        self.enabled = enabled
        self.ttl_s = ttl_s
        self.max_bytes = max_bytes
        self._stats = CacheStats()

    def _path(self, key: str) -> Path:
        return self.directory / key[:2] / f"{key}.json"

    def get(self, key: str) -> Optional[List[UxFinding]]:
        if not self.enabled:
            self._stats.misses += 1
            return None
        path = self._path(key)
        try:
            if time.time() - path.stat().st_mtime > self.ttl_s:
                self._stats.misses += 1
                return None
            raw = json.loads(path.read_text(encoding="utf-8"))
            findings = [UxFinding.from_dict(f) for f in raw["findings"]]
        except (OSError, ValueError, KeyError, TypeError):
            self._stats.misses += 1
            return None
        self._stats.hits += 1
        return findings

    def put(self, key: str, findings: Sequence[UxFinding]) -> bool:
        if not self.enabled:
            return False
        path = self._path(key)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".tmp-")
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump({"findings": [f.to_dict() for f in findings]}, handle, separators=(",", ":"))
            os.replace(tmp, path)
        except OSError:
            return False
        self._stats.stored += 1
        return True

    def stats(self) -> CacheStats:
        return self._stats

    def reset_stats(self) -> None:
        self._stats = CacheStats()

    def clear(self) -> int:
        removed = 0
        for path in self.directory.glob("??/*.json"):
            try:
                path.unlink()
                removed += 1
            except OSError:
                continue
        return removed

    def prune(self) -> int:
        entries: List[tuple] = []
        for path in self.directory.glob("??/*.json"):
            try:
                st = path.stat()
            except OSError:
                continue
            entries.append((st.st_mtime, st.st_size, path))
        entries.sort()
        total = sum(size for _, size, _ in entries)
        cutoff = time.time() - self.ttl_s
        removed = 0
        for mtime, size, path in entries:
            if mtime >= cutoff and total <= self.max_bytes:
                break
            try:
                path.unlink()
            except OSError:
                continue
            total -= size
            removed += 1
        return removed
