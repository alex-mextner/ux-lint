"""Input adapters: each turns one file into UI graphs; rules never see which one did it.

WHAT THIS FILE IS
    The registry and the adapter contract. ``adapter_for(path, data)`` picks the adapter by extension
    (and, for ``.json``, by the document's own shape); ``parse_artifact`` runs it. A new source kind is a
    new module with ``name``, ``version``, ``accepts`` and ``parse``, listed in ``_JSON`` or
    ``_BY_EXTENSION``.

HOW IT'S REACHED
    ``engine`` (and through it ``check``, the gates and the eval).

INVARIANTS
    * Adapter modules are imported on first use; the package stays stdlib-only at import.
    * ``version`` enters the cache key: a change in an adapter's output must bump it.
"""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any, List, Optional, Protocol

from ..profile import Profile
from ..snapshot import Snapshot

_BY_EXTENSION = {".tsx": "jsx", ".jsx": "jsx", ".ts": "jsx", ".js": "jsx", ".mjs": "jsx",
                 ".html": "html", ".htm": "html", ".vue": "html", ".css": "html"}
_JSON = ("dom_snapshot", "figma", "ax_tree", "boxes")


class Adapter(Protocol):
    name: str
    version: int

    def accepts(self, path: str, data: bytes) -> bool: ...

    def parse(self, path: str, data: bytes, profile: Profile) -> List[Snapshot]: ...


def adapter_names() -> List[str]:
    return sorted(set(_BY_EXTENSION.values()) | set(_JSON))


def load(name: str) -> Any:
    return importlib.import_module(f".{name}", __package__)


def adapter_for(path: str, data: bytes) -> Optional[Any]:
    """The adapter that reads this file: by extension, and for ``.json`` by the document's shape."""
    suffix = Path(path).suffix.lower()
    if suffix in _BY_EXTENSION:
        return load(_BY_EXTENSION[suffix])
    if suffix == ".json":
        for name in _JSON:
            module = load(name)
            if module.accepts(path, data):
                return module
    return None


def parse_artifact(path: str, data: bytes, profile: Profile) -> List[Snapshot]:
    adapter = adapter_for(path, data)
    if adapter is None:
        raise ValueError(f"no adapter accepts {Path(path).name}")
    return adapter.parse(path, data, profile)
