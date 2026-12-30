"""Estimated box layout for source adapters: block, flex, grid, inline flow, text lines.

WHAT THIS FILE IS
    ``layout_tree(root, width)`` assigns ``box`` and ``tbox`` (document CSS px) to a tree of ``LNode``
    whose styles come from Tailwind classes or parsed CSS. It models what decides a UI's density and
    proximity: widths, padding, margins, gaps, borders, line heights, flex row/column, grid columns,
    wrapping inline content and text line counts. It does not model floats, tables' column sizing,
    margin collapsing or absolute positioning offsets; out-of-flow boxes take no space.

HOW IT'S REACHED
    ``adapters.jsx`` and ``adapters.html``; calibrated against captured screens by ``eval.prove``.

INVARIANTS
    * Inputs are never measured in a browser: a text width is ``chars × font-size × factor``.
    * Every layout node with visible content gets a box, so the metric rules can read it like a capture.
    * Deterministic: the same tree always yields the same numbers.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

Box = Tuple[float, float, float, float]
INHERITED = ("fs", "fw", "col", "ff", "lh", "tt", "ws", "tr", "ta", "vis")
INLINE_TAGS = frozenset(("span", "a", "strong", "em", "b", "i", "code", "small", "label", "abbr", "time", "kbd",
                         "svg", "img", "sup", "sub", "mark", "button", "input", "select", "textarea", "icon", "x-text"))
_OUT = ("absolute", "fixed")


@dataclass
class LNode:
    tag: str
    style: Dict[str, Any]
    text: str = ""
    children: List["LNode"] = field(default_factory=list)
    replaced: Optional[Tuple[float, float]] = None  # intrinsic size of inputs, icons, images
    box: Box = (0.0, 0.0, 0.0, 0.0)
    tbox: Optional[Box] = None
    computed: Dict[str, Any] = field(default_factory=dict)
    ref: Any = None  # adapter-private link back to the source element


def _line_height(st: Dict[str, Any]) -> float:
    fs = float(st.get("fs", 16.0))
    lh = st.get("lh", ("ratio", 1.5))
    if isinstance(lh, tuple):
        return fs * lh[1]
    return float(lh)


def text_width(text: str, st: Dict[str, Any]) -> float:
    if not text:
        return 0.0
    fs = float(st.get("fs", 16.0))
    factor = 0.6 if st.get("ff") == "mono" else 0.53
    if int(st.get("fw", 400)) >= 600:
        factor *= 1.06
    if st.get("tt") == "uppercase":
        factor *= 1.15
    factor += float(st.get("tr", 0.0))
    return len(text) * fs * factor


def _px(value: Any) -> float:
    return float(value) if isinstance(value, (int, float)) else 0.0


def _edges(st: Dict[str, Any]) -> Tuple[float, float, float, float, float, float, float, float]:
    """padding-left/right/top/bottom and border-left/right/top/bottom widths."""
    return (_px(st.get("pl")), _px(st.get("pr")), _px(st.get("pt")), _px(st.get("pb")),
            _px(st.get("blw")), _px(st.get("brw")), _px(st.get("btw")), _px(st.get("bbw")))


def _is_inline(node: LNode) -> bool:
    display = node.computed.get("display") or node.style.get("display")
    if display is None:
        return node.tag in INLINE_TAGS
    return display in ("inline", "inline-block", "inline-flex")


def _compute(node: LNode, parent: Dict[str, Any]) -> None:
    st = {k: parent[k] for k in INHERITED if k in parent}
    st.update(node.style)
    node.computed = st
    if st.get("dvy") or st.get("dvx"):
        flow = [c for c in node.children if c.style.get("pos") not in _OUT and c.style.get("display") != "none"]
        for child in flow[1:]:
            if st.get("dvy"):
                child.style.setdefault("btw", 1.0)
            if st.get("dvx"):
                child.style.setdefault("blw", 1.0)
    for child in node.children:
        _compute(child, st)


def _hidden(node: LNode) -> bool:
    return node.computed.get("display") == "none"


def _row_like(node: LNode) -> bool:
    st = node.computed
    display = st.get("display")
    if display in ("flex", "inline-flex"):
        return st.get("dir", "row") == "row"
    return False


def _intrinsic(node: LNode, cache: Dict[int, float]) -> float:
    """Max-content border-box width."""
    key = id(node)
    found = cache.get(key)
    if found is not None:
        return found
    st = node.computed
    if _hidden(node) or st.get("sr"):
        cache[key] = 0.0
        return 0.0
    w = st.get("w")
    if isinstance(w, (int, float)):
        cache[key] = float(w)
        return float(w)
    pl, pr, _, _, bl, br, _, _ = _edges(st)
    if node.replaced is not None:
        out = node.replaced[0] + 0.0
    else:
        own = text_width(node.text, st)
        kids = [c for c in node.children if not _hidden(c) and c.computed.get("pos") not in _OUT and not c.computed.get("sr")]
        outer = [_intrinsic(c, cache) + _px(c.computed.get("ml")) + _px(c.computed.get("mr")) for c in kids]
        if not kids:
            content = own
        elif _row_like(node) or all(_is_inline(c) for c in kids) and st.get("display") not in ("flex", "grid", "inline-grid"):
            gap = _px(st.get("gx") or st.get("sx"))
            content = own + sum(outer) + gap * max(0, len(kids) - 1 + (1 if own else 0))
        elif st.get("display") in ("grid", "inline-grid"):
            cols = max(1, int(st.get("cols", 1)))
            content = max(outer) * cols + _px(st.get("gx")) * (cols - 1)
        else:
            content = max(outer + [own])
        out = content + pl + pr + bl + br
    out = max(out, _px(st.get("minw")))
    maxw = st.get("maxw")
    if isinstance(maxw, (int, float)):
        out = min(out, float(maxw))
    cache[key] = out
    return out


def _shift(node: LNode, dx: float, dy: float) -> None:
    x, y, w, h = node.box
    node.box = (x + dx, y + dy, w, h)
    if node.tbox is not None:
        tx, ty, tw, th = node.tbox
        node.tbox = (tx + dx, ty + dy, tw, th)
    for child in node.children:
        _shift(child, dx, dy)


def _zero(node: LNode, x: float, y: float) -> None:
    node.box = (x, y, 0.0, 0.0)
    node.tbox = None
    for child in node.children:
        _zero(child, x, y)


class _Layout:
    def __init__(self, viewport: float) -> None:
        self.viewport = viewport
        self.widths: Dict[int, float] = {}

    def place(self, node: LNode, x: float, y: float, avail: float, stretch: bool) -> float:
        """Lay ``node`` out with its margin box at (x, y); return the margin-box height."""
        st = node.computed
        if _hidden(node):
            _zero(node, x, y)
            return 0.0
        if st.get("sr"):
            _zero(node, x, y)
            node.box = (x, y, 1.0, 1.0)
            for child in node.children:
                self.place(child, x, y, 1.0, False)
            return 0.0
        ml, mr = st.get("ml"), st.get("mr")
        mt, mb = _px(st.get("mt")), _px(st.get("mb"))
        mlp, mrp = _px(ml), _px(mr)
        room = max(0.0, avail - mlp - mrp)
        w = st.get("w")
        if isinstance(w, (int, float)):
            width = float(w)
        elif isinstance(w, tuple):
            width = avail * w[1] if w[0] == "pct" else self.viewport
        elif w == "fit" or (node.replaced is not None and not stretch) or (not stretch and w != "auto"):
            width = min(_intrinsic(node, self.widths), room) if room else _intrinsic(node, self.widths)
        elif _is_inline(node) and st.get("display") != "block" and node.replaced is None and not node.style.get("grow"):
            width = min(_intrinsic(node, self.widths), room)
        elif node.replaced is not None and st.get("display") != "block":
            width = node.replaced[0] if stretch else min(avail, room)
        else:
            width = room
        width = max(width, _px(st.get("minw")))
        maxw = st.get("maxw")
        if isinstance(maxw, (int, float)):
            width = min(width, float(maxw))
        elif isinstance(maxw, tuple) and maxw[0] == "pct":
            width = min(width, avail * maxw[1])
        bx = x + mlp
        if ml == "auto" and mr == "auto":
            bx = x + max(0.0, (avail - width) / 2.0)
        elif ml == "auto":
            bx = x + max(0.0, avail - width - mrp)
        by = y + mt
        pl, pr, pt, pb, bl, br, bt, bb = _edges(st)
        content_w = max(0.0, width - pl - pr - bl - br)
        cx, cy = bx + bl + pl, by + bt + pt
        height = self.content(node, cx, cy, content_w)
        total = height + pt + pb + bt + bb
        if node.replaced is not None and not node.children:
            total = max(total, node.replaced[1])
        h = st.get("h")
        if isinstance(h, (int, float)):
            total = float(h)
        total = max(total, _px(st.get("minh")))
        maxh = st.get("maxh")
        if isinstance(maxh, (int, float)):
            total = min(total, float(maxh))
        node.box = (round(bx, 1), round(by, 1), round(width, 1), round(total, 1))
        for child in node.children:
            if child.computed.get("pos") in _OUT:
                self.place(child, bx, by, width, False)
        return mt + total + mb

    def content(self, node: LNode, cx: float, cy: float, width: float) -> float:
        st = node.computed
        kids = [c for c in node.children if c.computed.get("pos") not in _OUT]
        display = st.get("display")
        text_h = 0.0
        node.tbox = None
        if node.text:
            tw = text_width(node.text, st)
            lines = 1
            if st.get("ws") not in ("nowrap", "pre") and width > 0 and tw > width + 1.0:
                lines = int(math.ceil((tw - 1.0) / width))
            if st.get("lc"):
                try:
                    lines = min(lines, int(st["lc"]))
                except (TypeError, ValueError):
                    pass
            text_h = lines * _line_height(st)
            offset = 0.0
            if st.get("ta") == "center":
                offset = max(0.0, (width - tw) / 2.0)
            node.tbox = (round(cx + offset, 1), round(cy, 1), round(min(tw, width) if width else tw, 1), round(text_h, 1))
        if not kids:
            return text_h
        if display in ("flex", "inline-flex"):
            if st.get("dir", "row") == "row":
                return self.row(node, kids, cx, cy, width, text_h)
            return text_h + self.column(node, kids, cx, cy + text_h, width)
        if display in ("grid", "inline-grid"):
            return text_h + self.grid(node, kids, cx, cy + text_h, width)
        return self.block(node, kids, cx, cy, width, text_h)

    def row(self, node: LNode, kids: List[LNode], cx: float, cy: float, width: float, text_h: float) -> float:
        st = node.computed
        gap = _px(st.get("gx") or st.get("sx"))
        gap_y = _px(st.get("gy"))
        lead = node.tbox[2] + gap if node.tbox is not None else 0.0
        visible = [c for c in kids if not _hidden(c) and not c.computed.get("sr")]
        for c in kids:
            if c not in visible:
                self.place(c, cx, cy, width, False)
        bases = []
        for c in visible:
            cst = c.computed
            if cst.get("grow") and not isinstance(cst.get("w"), (int, float)):
                base = 0.0
            else:
                base = _intrinsic(c, self.widths)
                w = cst.get("w")
                if isinstance(w, tuple) and w[0] == "pct":
                    base = width * w[1]
            bases.append(base + _px(cst.get("ml")) + _px(cst.get("mr")))
        lines: List[List[int]] = [[]]
        if st.get("wrap"):
            used = lead
            for k, base in enumerate(bases):
                if lines[-1] and used + gap + base > width:
                    lines.append([])
                    used = 0.0
                used += (gap if lines[-1] else 0.0) + max(base, _intrinsic(visible[k], self.widths))
                lines[-1].append(k)
        else:
            lines = [list(range(len(visible)))]
        y = cy
        total_h = 0.0
        for n, line in enumerate(lines):
            sizes = [bases[k] for k in line]
            offset0 = lead if n == 0 else 0.0
            free = width - offset0 - sum(sizes) - gap * max(0, len(line) - 1)
            growers = [j for j, k in enumerate(line) if visible[k].computed.get("grow")]
            if free > 0 and growers:
                for j in growers:
                    sizes[j] += free / len(growers)
                free = 0.0
            elif free < 0:
                shrink = [j for j, k in enumerate(line) if not visible[k].computed.get("shrink0")]
                weight = sum(sizes[j] for j in shrink)
                if weight > 0:
                    deficit = min(-free, weight)
                    for j in shrink:
                        sizes[j] -= deficit * sizes[j] / weight
                    free += deficit
            justify = st.get("justify", "start")
            x = cx + offset0
            extra = 0.0
            if free > 0:
                if justify == "center":
                    x += free / 2.0
                elif justify == "end":
                    x += free
                elif justify == "between" and len(line) > 1:
                    extra = free / (len(line) - 1)
                elif justify in ("around", "evenly") and line:
                    extra = free / (len(line) + (1 if justify == "evenly" else 0))
                    x += extra / (1 if justify == "evenly" else 2)
            heights = []
            for j, k in enumerate(line):
                child = visible[k]
                mlr = _px(child.computed.get("ml")) + _px(child.computed.get("mr"))
                w_i = max(0.0, sizes[j] - mlr)
                saved = child.computed.get("w")
                if child.computed.get("grow") or not isinstance(saved, (int, float)):
                    child.computed["w"] = round(w_i, 2)
                heights.append(self.place(child, x, y, sizes[j], True))
                if saved is None:
                    child.computed.pop("w", None)
                else:
                    child.computed["w"] = saved
                x += sizes[j] + gap + extra
            line_h = max(heights + [text_h if n == 0 else 0.0])
            align = st.get("items", "stretch")
            for j, k in enumerate(line):
                child = visible[k]
                spare = line_h - heights[j]
                if spare > 0.05:
                    if align == "center":
                        _shift(child, 0.0, spare / 2.0)
                    elif align == "end":
                        _shift(child, 0.0, spare)
                    elif align in ("stretch", "normal") and child.computed.get("h") is None:
                        bx, by, bw, bh = child.box
                        child.box = (bx, by, bw, round(bh + spare, 1))
            if node.tbox is not None and n == 0 and align == "center":
                tx, ty, tw, th = node.tbox
                node.tbox = (tx, round(y + (line_h - th) / 2.0, 1), tw, th)
            y += line_h + gap_y
            total_h += line_h + (gap_y if n else 0.0)
        return max(total_h, text_h)

    def column(self, node: LNode, kids: List[LNode], cx: float, cy: float, width: float) -> float:
        st = node.computed
        gap = _px(st.get("gy")) or _px(st.get("sy"))
        align = st.get("items", "stretch")
        y = cy
        placed = False
        for child in kids:
            visible = not _hidden(child) and not child.computed.get("sr")
            if visible and placed:
                y += gap
            if align in ("start", "center", "end") and child.computed.get("w") is None:
                w_i = min(_intrinsic(child, self.widths), width)
                x = cx if align == "start" else cx + (width - w_i) / (2.0 if align == "center" else 1.0)
                h = self.place(child, x, y, w_i, False)
            else:
                h = self.place(child, cx, y, width, True)
            y += h
            placed = placed or visible
        return y - cy

    def grid(self, node: LNode, kids: List[LNode], cx: float, cy: float, width: float) -> float:
        st = node.computed
        cols = max(1, int(st.get("cols", 1)))
        gx, gy = _px(st.get("gx")), _px(st.get("gy"))
        cell = max(0.0, (width - gx * (cols - 1)) / cols)
        y, col, row_h = cy, 0, 0.0
        for child in kids:
            if _hidden(child) or child.computed.get("sr"):
                self.place(child, cx, y, cell, False)
                continue
            span = child.computed.get("span")
            units = cols if span == "full" else max(1, int(span)) if str(span or "").isdigit() else 1
            units = min(units, cols)
            if col + units > cols:
                y += row_h + gy
                col, row_h = 0, 0.0
            h = self.place(child, cx + col * (cell + gx), y, cell * units + gx * (units - 1), True)
            row_h = max(row_h, h)
            col += units
        return y + row_h - cy

    def block(self, node: LNode, kids: List[LNode], cx: float, cy: float, width: float, text_h: float) -> float:
        st = node.computed
        sy = _px(st.get("sy"))
        y = cy + text_h
        run: List[LNode] = []
        placed = bool(node.text)

        def flush(y_: float) -> float:
            if not run:
                return y_
            x, line_h, total = cx, 0.0, 0.0
            line: List[Tuple[LNode, float]] = []

            def finish(total_: float, line_h_: float) -> float:
                for child, h in line:
                    if line_h_ - h > 0.05:
                        _shift(child, 0.0, (line_h_ - h) / 2.0)
                return total_ + line_h_

            for child in run:
                w_i = min(_intrinsic(child, self.widths) + _px(child.computed.get("ml")) + _px(child.computed.get("mr")), width)
                if line and x + w_i > cx + width + 0.5:
                    total = finish(total, line_h)
                    x, line_h, line = cx, 0.0, []
                h = self.place(child, x, y_ + total, w_i, False)
                h = max(h, _line_height(st) if child.tag != "x-text" else h)
                line.append((child, h))
                line_h = max(line_h, h)
                x += w_i
            total = finish(total, line_h)
            run.clear()
            return y_ + total

        below = 0.0  # bottom margin of the previous block sibling: adjacent block margins collapse
        for child in kids:
            if _hidden(child) or child.computed.get("sr"):
                self.place(child, cx, y, width, False)
                continue
            if _is_inline(child):
                run.append(child)
                continue
            if run:
                y, below = flush(y), 0.0
            if placed:
                y += sy
            overlap = min(below, _px(child.computed.get("mt")))
            y -= max(0.0, overlap)
            y += self.place(child, cx, y, width, True)
            below = _px(child.computed.get("mb"))
            placed = True
        y = flush(y)
        return y - cy


def layout_tree(root: LNode, width: float, inherited: Optional[Dict[str, Any]] = None) -> float:
    """Assign boxes to the whole tree; returns the document height."""
    _compute(root, inherited or {"fs": 16.0, "lh": ("ratio", 1.5), "fw": 400})
    return _Layout(width).place(root, 0.0, 0.0, width, True)
