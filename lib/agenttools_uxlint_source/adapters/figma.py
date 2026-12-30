"""Figma REST API node JSON (``GET /v1/files/:key/nodes`` or a document) -> UI graph.

WHAT THIS FILE IS
    Frames, instances and text layers with their absolute boxes, solid fills, strokes, radii and text
    styles. A layer's component kind comes from its name (``Button``, ``Input``, ``Checkbox`` …);
    a layer with prototype reactions is clickable. Geometry and styles are exact, so the information
    design and contrast rules run on designs before code exists. Paper exports JSX instead and goes
    through the ``jsx`` adapter.

HOW IT'S REACHED
    ``adapters.adapter_for`` for JSON with ``absoluteBoundingBox`` layers.

INVARIANTS
    * Invisible layers are dropped; only ``SOLID`` paints become colours (gradients and images give no
      contrast verdict).
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Mapping, Optional

from ..profile import Profile
from ..snapshot import Node, Snapshot

name = "figma"
version = 1
_KINDS = (("button", "button", r"button|btn|cta"), ("input", "input", r"input|text ?field|textfield"),
          ("checkbox", "input", r"checkbox"), ("switch", "button", r"switch|toggle"), ("link", "a", r"^link\b"),
          ("image", "img", r"image|photo|avatar"), ("icon", "svg", r"^icon|icon$"))


def accepts(path: str, head: bytes) -> bool:
    return b'"absoluteBoundingBox"' in head or (b'"document"' in head[:4000] and b'"schemaVersion"' in head)


def _paint(paints: Any) -> Optional[str]:
    for paint in paints or ():
        if paint.get("type") == "SOLID" and paint.get("visible", True):
            c = paint.get("color", {})
            alpha = float(c.get("a", 1.0)) * float(paint.get("opacity", 1.0))
            return f"rgba({round(c.get('r', 0) * 255)}, {round(c.get('g', 0) * 255)}, {round(c.get('b', 0) * 255)}, {alpha:g})"
    return None


def parse(path: str, data: bytes, profile: Profile) -> List[Snapshot]:
    raw = json.loads(data)
    roots: List[Mapping[str, Any]] = []
    if "document" in raw:
        roots = [raw["document"]]
    elif isinstance(raw.get("nodes"), dict):
        roots = [entry["document"] for entry in raw["nodes"].values()]
    else:
        roots = [raw]
    nodes: List[Node] = [Node(i=0, p=-1, tag="body", st={"disp": "block"})]
    offset: List[float] = [float("inf"), float("inf")]

    def bounds(layer: Mapping[str, Any]) -> None:
        box = layer.get("absoluteBoundingBox")
        if box:
            offset[0], offset[1] = min(offset[0], box["x"]), min(offset[1], box["y"])
        for child in layer.get("children", ()) or ():
            bounds(child)

    for root in roots:
        bounds(root)
    ox, oy = (0.0, 0.0) if offset[0] == float("inf") else (offset[0], offset[1])

    def walk(layer: Mapping[str, Any], parent: int) -> None:
        if layer.get("visible") is False:
            return
        box = layer.get("absoluteBoundingBox")
        kind_type = str(layer.get("type", ""))
        if not box:
            for child in layer.get("children", ()) or ():
                walk(child, parent)
            return
        label = str(layer.get("name", ""))
        tag, kind = "div", ""
        for k, t, pattern in _KINDS:
            if re.search(pattern, label, re.I) and kind_type != "TEXT":
                kind, tag = k, t
                break
        if kind_type == "TEXT":
            tag = "span"
        st: Dict[str, Any] = {"disp": "flex" if layer.get("layoutMode") else "block"}
        if layer.get("layoutMode"):
            st["fd"] = "column" if layer["layoutMode"] == "VERTICAL" else "row"
            st["gap"] = [float(layer.get("itemSpacing", 0))] * 2
        st["pad"] = [float(layer.get(k, 0)) for k in ("paddingTop", "paddingRight", "paddingBottom", "paddingLeft")]
        st["br"] = float(layer.get("cornerRadius", 0))
        fill = _paint(layer.get("fills"))
        stroke = _paint(layer.get("strokes"))
        if stroke:
            width = float(layer.get("strokeWeight", 1))
            st["bw"], st["bst"] = [width] * 4, [1] * 4
        text = ""
        if kind_type == "TEXT":
            text = " ".join(str(layer.get("characters", "")).split())
            style = layer.get("style") or {}
            st.update(fs=float(style.get("fontSize", 14)), fw=int(style.get("fontWeight", 400)),
                      ff=str(style.get("fontFamily", "")), lh=style.get("lineHeightPx"))
            if str(style.get("textCase", "")) == "UPPER":
                st["tt"] = "uppercase"
            if fill:
                st["col"] = fill
        elif fill:
            st["bg"] = fill
        index = len(nodes)
        geometry = (round(box["x"] - ox, 1), round(box["y"] - oy, 1), round(box["width"], 1), round(box["height"], 1))
        at: Dict[str, Any] = {}
        if kind == "checkbox":
            at["type"] = "checkbox"
        if tag == "img":
            at["alt"] = label
        if layer.get("reactions"):
            at["on:click"] = "{prototype}"
        nodes.append(Node(i=index, p=parent, tag=tag, box=geometry, tbox=geometry if text else None, text=text, lit=text,
                          st=st, at=at, inter=bool(kind in ("button", "input", "checkbox", "switch", "link") or layer.get("reactions")),
                          comp=label if kind else ""))
        for child in layer.get("children", ()) or ():
            walk(child, index)

    for root in roots:
        walk(root, 0)
    width = max((n.x2 for n in nodes[1:]), default=profile.viewport[0])
    height = max((n.y2 for n in nodes[1:]), default=profile.viewport[1])
    nodes[0].box = (0.0, 0.0, width, height)
    meta = {"id": path, "path": path, "source": "figma", "viewport": {"w": profile.viewport[0], "h": profile.viewport[1]},
            "doc": {"w": width, "h": height}, "theme": "light", "tokens": "default",
            "fidelity": {"geometry": "measured", "styles": "computed"}}
    return [Snapshot(meta=meta, nodes=nodes)]
