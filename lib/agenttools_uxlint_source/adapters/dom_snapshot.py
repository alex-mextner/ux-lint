"""Captured live DOM (``agenttools.uxsnap/v1``) -> UI graph: already in graph form, geometry measured.

WHAT THIS FILE IS
    ``capture`` writes snapshots whose nodes are the graph's nodes (browser-computed style, geometry,
    accessible name, label links), so parsing is validation. Snapshots carry no source positions.

HOW IT'S REACHED
    ``adapters.adapter_for`` for ``*.uxsnap.json`` or any JSON with the snapshot schema.

INVARIANTS
    * The schema is closed: another ``schema`` value raises instead of being guessed at.
"""

from __future__ import annotations

import json
from typing import List

from ..profile import Profile
from ..snapshot import SCHEMA, Snapshot

name = "dom"
version = 1


def accepts(path: str, head: bytes) -> bool:
    return path.endswith(".uxsnap.json") or SCHEMA.encode() in head


def parse(path: str, data: bytes, profile: Profile) -> List[Snapshot]:
    snap = Snapshot.from_dict(json.loads(data))
    snap.meta.setdefault("id", path)
    return [snap]
