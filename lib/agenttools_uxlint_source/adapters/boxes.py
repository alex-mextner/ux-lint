"""Screenshot geometry (detected boxes, or ``tesseract`` TSV converted to JSON) -> UI graph.

WHAT THIS FILE IS
    Input: ``{"viewport": {"w", "h"}, "boxes": [{"x","y","w","h","text"?,"kind"?,"fs"?,"color"?,"bg"?}]}``.
    Containment gives the hierarchy, ``kind`` (button, input, image, text, container) the tag. Any
    detector (OCR, a vision model run ahead of time, a design export) can produce this; no pixels are
    read here.

HOW IT'S REACHED
    ``adapters.adapter_for`` for JSON with ``boxes`` and ``viewport``.

INVARIANTS
    * Geometry is measured; styles are only what the input states (no colour, no contrast verdict).
"""

from __future__ import annotations

import json
from typing import List

from ..profile import Profile
from ..snapshot import Node, Snapshot

name = "boxes"
version = 1
_TAGS = {"button": "button", "input": "input", "image": "img", "text": "span", "link": "a", "container": "div"}


def accepts(path: str, head: bytes) -> bool:
    return b'"boxes"' in head[:20000] and b'"viewport"' in head


def parse(path: str, data: bytes, profile: Profile) -> List[Snapshot]:
    raw = json.loads(data)
    boxes = sorted(raw["boxes"], key=lambda b: (-(b["w"] * b["h"]), b["y"], b["x"]))  # parents before children
    nodes = [Node(i=0, p=-1, tag="body", box=(0.0, 0.0, float(raw["viewport"]["w"]), float(raw["viewport"]["h"])),
                  st={"disp": "block"})]
    ordered: List[Node] = []
    for box in boxes:
        x, y, w, h = float(box["x"]), float(box["y"]), float(box["w"]), float(box["h"])
        parent = nodes[0]
        for candidate in ordered:  # the smallest box that contains this one
            cx, cy, cw, ch = candidate.box
            if cx <= x + 0.5 and cy <= y + 0.5 and cx + cw >= x + w - 0.5 and cy + ch >= y + h - 0.5 \
                    and cw * ch < parent.box[2] * parent.box[3]:
                parent = candidate
        text = str(box.get("text", "") or "")
        kind = str(box.get("kind", "text" if text else "container"))
        st = {"disp": "block", "fs": float(box.get("fs", round(h / 1.4, 1) if text else 0)), "fw": int(box.get("fw", 400))}
        if box.get("color"):
            st["col"] = box["color"]
        if box.get("bg"):
            st["bg"] = box["bg"]
        node = Node(i=len(ordered) + 1, p=parent.i, tag=_TAGS.get(kind, "div"), box=(x, y, w, h), text=text, lit=text,
                    tbox=(x, y, w, h) if text else None, st=st, inter=kind in ("button", "input", "link"),
                    at={"href": "#"} if kind == "link" else {})
        ordered.append(node)
    nodes += ordered
    nodes = _preorder(nodes)
    meta = {"id": path, "path": path, "source": "boxes", "viewport": raw["viewport"],
            "doc": raw.get("doc", raw["viewport"]), "fidelity": {"geometry": "measured", "styles": "declared"},
            "tokens": "default"}
    return [Snapshot(meta=meta, nodes=nodes)]


def _preorder(nodes: List[Node]) -> List[Node]:
    """Re-number in DOM order (the graph relies on parents preceding their subtrees)."""
    children: dict = {}
    for node in nodes[1:]:
        children.setdefault(node.p, []).append(node)
    out: List[Node] = []

    def walk(node: Node, parent: int) -> None:
        old = node.i
        node.i, node.p = len(out), parent
        out.append(node)
        for child in sorted(children.get(old, ()), key=lambda n: (n.y, n.x)):
            walk(child, node.i)

    walk(nodes[0], -1)
    return out
