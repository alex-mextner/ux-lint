"""Accessibility tree (Chrome ``Accessibility.getFullAXTree`` or Playwright snapshot) -> UI graph.

WHAT THIS FILE IS
    Roles become the matching native tags, computed names become accessible names, ``StaticText``
    becomes the text of its parent. There is no geometry and no style, so only semantic rules (names,
    structure, required states, wording) judge it.

HOW IT'S REACHED
    ``adapters.adapter_for`` for JSON shaped like either tree.

INVARIANTS
    * Ignored nodes are skipped but their children stay attached to the nearest kept ancestor.
    * Nothing is invented: a property the tree does not carry is absent from the node.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Mapping

from ..profile import Profile
from ..snapshot import Node, Snapshot

name = "ax"
version = 1

_TAG = {"button": "button", "link": "a", "textbox": "input", "searchbox": "input", "checkbox": "input", "radio": "input",
        "slider": "input", "spinbutton": "input", "combobox": "select", "image": "img", "img": "img", "list": "ul",
        "listitem": "li", "table": "table", "row": "tr", "cell": "td", "columnheader": "th", "navigation": "nav",
        "main": "main", "form": "form", "dialog": "div", "paragraph": "p", "RootWebArea": "body", "WebArea": "body"}
_TYPES = {"checkbox": "checkbox", "radio": "radio", "slider": "range", "searchbox": "search", "spinbutton": "number"}
_TEXT = ("StaticText", "text", "InlineTextBox")


def accepts(path: str, head: bytes) -> bool:
    start = head[:20000]
    return (b'"nodeId"' in start and b'"role"' in start) or (b'"role"' in start and b'"children"' in start and b'"name"' in start)


def _attach(nodes: List[Node], parent: int, role: str, label: str, props: Mapping[str, Any]) -> int:
    if role in _TEXT:
        if label and parent >= 0:
            host = nodes[parent]
            host.text = f"{host.text} {label}".strip()
            host.lit = host.text
        return parent
    tag = _TAG.get(role, "div")
    if role == "heading":
        tag = f"h{int(props.get('level', 2) or 2)}"
    at: Dict[str, Any] = {}
    explicit = ""
    if role not in _TAG and role not in ("heading", "generic", "none", "presentation", "group"):
        explicit = role
    if role == "dialog":
        explicit = "dialog"
    if role in _TYPES:
        at["type"] = _TYPES[role]
    if tag == "a":
        at["href"] = str(props.get("url", "#ax"))
    if tag == "img" and label:
        at["alt"] = label
    for key, value in props.items():
        if key in ("checked", "expanded", "selected", "pressed", "invalid", "required", "disabled"):
            at[f"aria-{key}" if key != "disabled" else "disabled"] = str(value).lower()
    index = len(nodes)
    inter = role in ("button", "link", "textbox", "checkbox", "radio", "combobox", "slider", "tab", "menuitem", "switch")
    nodes.append(Node(i=index, p=parent, tag=tag, role=explicit, name=label, at=at, inter=inter,
                      st={"disp": "block"}))
    return index


def parse(path: str, data: bytes, profile: Profile) -> List[Snapshot]:
    raw = json.loads(data)
    nodes: List[Node] = []
    if isinstance(raw, dict) and isinstance(raw.get("nodes"), list):  # CDP
        by_id = {str(n.get("nodeId")): n for n in raw["nodes"]}
        children = {str(c) for n in raw["nodes"] for c in n.get("childIds", ())}
        roots = [n for n in raw["nodes"] if str(n.get("nodeId")) not in children]

        def walk(entry: Mapping[str, Any], parent: int) -> None:
            index = parent
            if not entry.get("ignored"):
                role = str((entry.get("role") or {}).get("value", "generic"))
                label = str((entry.get("name") or {}).get("value", "") or "")
                props = {p.get("name"): (p.get("value") or {}).get("value") for p in entry.get("properties", ())}
                index = _attach(nodes, parent, role, label, props)
            for child in entry.get("childIds", ()):
                if str(child) in by_id:
                    walk(by_id[str(child)], index)

        for root in roots:
            walk(root, -1)
    else:  # Playwright: {role, name, children}
        def walk_tree(entry: Mapping[str, Any], parent: int) -> None:
            role = str(entry.get("role", "generic"))
            index = _attach(nodes, parent, role, str(entry.get("name", "") or ""), entry)
            for child in entry.get("children", ()) or ():
                walk_tree(child, index)

        walk_tree(raw, -1)
    meta = {"id": path, "path": path, "source": "ax", "viewport": {"w": profile.viewport[0], "h": profile.viewport[1]},
            "fidelity": {"geometry": "none", "styles": "none"}}
    return [Snapshot(meta=meta, nodes=nodes)]
