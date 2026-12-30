"""Shared work of the source adapters: run the layout estimate and emit graph nodes in capture format.

WHAT THIS FILE IS
    Source adapters (``jsx``, ``html``) build a tree of ``El`` values (tag, attributes, Tailwind/CSS
    style, text, children); ``build_snapshot`` lays it out with ``layout`` and returns a ``Snapshot``
    whose ``st`` keys match what the browser capture records, so every rule reads both alike.

HOW IT'S REACHED
    ``adapters.jsx`` and ``adapters.html``.

INVARIANTS
    * ``El.transparent`` elements (wrapper components, fragments) add no box; their children flow in the
      parent, and their own box is the union of the children.
    * ``El.hidden`` elements (other ternary arm, ``display:none``) stay in the graph with computed
      styles for element checks but get a zero box, so metric rules never count them.
    * Document order is kept (pre-order), as in a browser capture.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from ..layout import LNode, layout_tree
from ..profile import Profile
from ..snapshot import Node, Snapshot
from ..tailwind import rgba_string

INTERACTIVE_TAGS = frozenset(("a", "button", "input", "select", "textarea", "summary"))
INTERACTIVE_ROLES = frozenset(("button", "link", "checkbox", "radio", "tab", "menuitem", "switch", "option", "combobox",
                               "slider", "textbox", "menuitemcheckbox", "menuitemradio", "treeitem", "spinbutton",
                               "searchbox"))


@dataclass
class El:
    tag: str
    attrs: Dict[str, Any] = field(default_factory=dict)
    style: Dict[str, Any] = field(default_factory=dict)  # resolved CSS keys (see tailwind.resolve)
    dark: Dict[str, Any] = field(default_factory=dict)  # colours in the dark theme
    text: str = ""
    lit: str = ""
    cls: str = ""
    comp: str = ""
    states: Dict[str, List[str]] = field(default_factory=dict)
    flags: List[str] = field(default_factory=list)
    loc: Optional[Tuple[int, int, int]] = None
    children: List["El"] = field(default_factory=list)
    transparent: bool = False
    hidden: bool = False
    replaced: Optional[Tuple[float, float]] = None


def _lnodes(el: El, out: List[LNode]) -> None:
    """Layout children of ``el``; transparent wrappers are spliced into their parent, hidden elements
    are laid out as ``display:none`` (no box, computed styles kept)."""
    if el.transparent and not el.hidden:
        for child in el.children:
            _lnodes(child, out)
        return
    style = {**el.style, "display": "none"} if el.hidden else el.style
    node = LNode(tag=el.tag, style=style, text=el.text, replaced=el.replaced, ref=el)
    for child in el.children:
        _lnodes(child, node.children)
    out.append(node)


def _collect(node: LNode, boxes: Dict[int, LNode]) -> None:
    boxes[id(node.ref)] = node
    for child in node.children:
        _collect(child, boxes)


def _st(computed: Dict[str, Any], dark: Dict[str, Any], default_fg: str) -> Dict[str, Any]:
    fs = float(computed.get("fs", 16.0))
    lh = computed.get("lh", ("ratio", 1.5))
    widths = [float(computed.get(k, 0.0) or 0.0) for k in ("btw", "brw", "bbw", "blw")]
    drawn = computed.get("bst") != "none"
    st: Dict[str, Any] = {
        "fs": fs, "fw": int(computed.get("fw", 400)), "lh": round(fs * lh[1], 1) if isinstance(lh, tuple) else lh,
        "ff": computed.get("ff", "sans"), "col": computed.get("col", default_fg),
        "bg": computed.get("bg", "rgba(0, 0, 0, 0)"), "bw": widths, "bst": [1 if w > 0 and drawn else 0 for w in widths],
        "br": float(computed.get("br", 0.0)),
        "pad": [float(computed.get(k, 0.0) or 0.0) for k in ("pt", "pr", "pb", "pl")],
        "gap": [float(computed.get("gy", computed.get("sy", 0.0)) or 0.0),
                float(computed.get("gx", computed.get("sx", 0.0)) or 0.0)],
        "disp": computed.get("display", ""), "bsh": bool(computed.get("bsh")),
    }
    margins = [computed.get(k, 0.0) for k in ("mt", "mr", "mb", "ml")]
    if any(margins):
        st["mar"] = [float(m) if isinstance(m, (int, float)) else 0.0 for m in margins]
    for key in ("pos", "ov", "to", "ws", "cur", "tt", "pe", "ta", "z", "op"):
        if key in computed:
            st[key] = computed[key]
    if "dir" in computed:
        st["fd"] = computed["dir"]
    if dark.get("col") and dark.get("col") != st["col"]:
        st["dcol"] = dark["col"]
    if dark.get("bg") and dark.get("bg") != st["bg"]:
        st["dbg"] = dark["bg"]
    return st


def build_snapshot(roots: List[El], *, meta: Dict[str, Any], profile: Profile, default_fs: float) -> Snapshot:
    theme = profile.theme()
    fg = theme.color("foreground") or (10.0, 10.0, 10.0, 1.0)
    bg = theme.color("background") or (255.0, 255.0, 255.0, 1.0)
    width, height = profile.viewport
    body = El("body", style={"bg": rgba_string(bg), "col": rgba_string(fg), "fs": default_fs, "display": "block"},
              children=roots)
    if profile.colors_dark:
        dark_theme = profile.theme(dark=True)
        dbg, dfg = dark_theme.color("background"), dark_theme.color("foreground")
        body.dark = {"bg": rgba_string(dbg) if dbg else None, "col": rgba_string(dfg) if dfg else None}
    top: List[LNode] = []
    _lnodes(body, top)
    layout_tree(top[0], width, {"fs": default_fs, "lh": ("ratio", 1.5), "fw": 400, "col": rgba_string(fg)})
    boxes: Dict[int, LNode] = {}
    _collect(top[0], boxes)

    nodes: List[Node] = []

    def emit(el: El, parent: int, dark_ctx: Dict[str, Any], hidden: bool) -> None:
        index = len(nodes)
        hidden = hidden or el.hidden
        dark = {**dark_ctx, **{k: v for k, v in el.dark.items() if v}}
        lnode = boxes.get(id(el))
        st = _st(lnode.computed, dark, rgba_string(fg)) if lnode is not None else {"disp": "contents"}
        role_attr = el.attrs.get("role")
        role = role_attr if isinstance(role_attr, str) and not role_attr.startswith("{") else ""
        inter = not hidden and (el.tag in INTERACTIVE_TAGS or role in INTERACTIVE_ROLES or "on:click" in el.attrs
                                or el.attrs.get("tabindex") not in (None, "-1") or st.get("cur") == "pointer")
        flags = list(el.flags)
        if hidden and "hidden" not in flags:
            flags.append("hidden")
        nodes.append(Node(
            i=index, p=parent, tag=el.tag, cls=el.cls, role=role, text=el.text,
            box=lnode.box if lnode is not None else (0.0, 0.0, 0.0, 0.0),
            tbox=lnode.tbox if lnode is not None and not hidden else None, st=st, at=el.attrs, inter=inter,
            comp=el.comp, lit=el.lit, states=el.states, flags=tuple(flags), loc=el.loc,
        ))
        for child in el.children:
            emit(child, index, dark, hidden)

    emit(body, -1, {}, False)
    _union_transparent(nodes)
    meta = {**meta, "viewport": {"w": width, "h": height},
            "doc": {"w": width, "h": top[0].box[3]}, "theme": "dark" if profile.dark else "light",
            "tokens": "project" if profile.tokens_known else "default",
            "fidelity": {"geometry": "estimated", "styles": "declared"}}
    return Snapshot(meta=meta, nodes=nodes)


def _union_transparent(nodes: List[Node]) -> None:
    """A wrapper's box is the union of its children's (pre-order: children come after parents)."""
    kids: Dict[int, List[Node]] = {}
    for node in nodes:
        kids.setdefault(node.p, []).append(node)
    for node in reversed(nodes):
        if node.st.get("disp") != "contents":
            continue
        real = [k.box for k in kids.get(node.i, ()) if k.box[2] > 0 and k.box[3] > 0]
        if real:
            x1, y1 = min(b[0] for b in real), min(b[1] for b in real)
            x2 = max(b[0] + b[2] for b in real)
            y2 = max(b[1] + b[3] for b in real)
            node.box = (x1, y1, round(x2 - x1, 1), round(y2 - y1, 1))
