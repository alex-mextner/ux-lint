"""The semantic UI graph: text items, repeated entries and meaning relations over one Snapshot.

WHAT THIS FILE IS
    ``build_graph(snapshot)`` turns DOM + geometry into the structures the information-design rules ask
    questions about: text items with their prominence, entry classes (repeated sibling structures such as
    list rows or cards), and semantic relations (label -> field, heading -> group). The graph is what
    lets a rule compare the *meaning* of a layout with its *geometry*: an ordinary linter sees two valid
    spacing tokens, the graph sees that a field sits closer to the neighbour's label than to its own.

HOW IT'S REACHED
    ``checks_graph`` and ``metrics`` call ``build_graph``; it is cached per snapshot digest by the caller.

INVARIANTS
    * Pure function of the snapshot; no I/O, no clock, no randomness (set iteration is never relied on).
    * An entry class needs >=3 siblings with one structural signature, stacked vertically, each carrying
      text; anything smaller is a layout, not a list, and no list-level rule applies.
    * Relations carry ``basis`` ("declared" from markup, "inferred" from geometry) and ``confidence``;
      a rule that needs certainty filters on ``declared``.
    * Prominence is relative within one screen (font size x weight x contrast); it is a ranking aid, not
      a perceptual model, and rules only compare it between fields of the same entry.
"""

from __future__ import annotations

import math
import re
import statistics
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from . import color
from .meaning import Names
from .snapshot import Box, Node, Snapshot

HEADING_TAGS = ("h1", "h2", "h3", "h4", "h5", "h6")
CONTROL_TAGS = ("input", "select", "textarea")
NON_TEXT_INPUT_TYPES = ("hidden", "submit", "button", "reset", "image", "checkbox", "radio")
MIN_BOX_PX = 20.0  # smaller squares are data (swatches, icons), not chrome
MEDIA_TAGS = ("img", "svg", "canvas", "video", "picture")


def _is_avatar(node: Node) -> bool:
    """A small circle or rounded square with a fill: a picture of someone/something, i.e. data, not chrome."""
    return 12 <= node.w <= 64 and abs(node.w - node.h) <= 2 and float(node.st.get("br", 0) or 0) >= min(node.w, node.h) / 2.0 - 1.0


@dataclass
class TextItem:
    node: int
    text: str
    box: Box
    fs: float
    fw: int
    mono: bool
    fg: Optional[color.RGBA]
    bg: color.RGBA
    contrast: float
    prominence: float
    upper: bool

    @property
    def cy(self) -> float:
        return self.box[1] + self.box[3] / 2.0


@dataclass
class Relation:
    kind: str  # label_for | heading_of
    src: int
    dst: int
    basis: str  # declared | inferred
    confidence: float = 1.0


@dataclass
class EntryFeatures:
    node: int
    height: float
    width: float
    texts: List[TextItem]
    bands: List[List[TextItem]]
    primary: Optional[TextItem]
    secondary_bands: int
    boxes: int
    dividers: int
    box_depth: int
    styles: int
    competitors: int
    constants: int
    has_disclosure: bool
    rich: bool = False


@dataclass
class EntryClass:
    signature: str
    members: List[int]
    parents: List[int]
    pitch: float
    features: List[EntryFeatures] = field(default_factory=list)
    constant_texts: set = field(default_factory=set)

    @property
    def n(self) -> int:
        return len(self.members)


@dataclass
class Graph:
    snap: Snapshot
    texts: Dict[int, TextItem]
    classes: List[EntryClass]
    relations: List[Relation]
    bg: Dict[int, color.RGBA]

    def texts_in(self, i: int) -> List[TextItem]:
        out = [self.texts[i]] if i in self.texts else []
        out += [self.texts[d.i] for d in self.snap.descendants(i) if d.i in self.texts]
        return out


# -- helpers ------------------------------------------------------------------------------------------


def _med(values: Sequence[float], default: float = 0.0) -> float:
    return float(statistics.median(values)) if values else default


def _opaque_default(snap: Snapshot) -> color.RGBA:
    """Page background when no ancestor paints one: white on a light theme, near-black on dark."""
    theme = str(snap.meta.get("theme", "")).lower()
    return (31.0, 31.0, 31.0, 1.0) if theme == "dark" else (255.0, 255.0, 255.0, 1.0)


def effective_backgrounds(snap: Snapshot) -> Dict[int, color.RGBA]:
    """Opaque backdrop each element's content is painted over (ancestors composited top-down)."""
    default = _opaque_default(snap)
    out: Dict[int, color.RGBA] = {}
    for node in snap.nodes:  # pre-order: parents first
        parent_bg = out.get(node.p, default) if node.p >= 0 else default
        own = color.parse(str(node.st.get("bg", ""))) if node.st else None
        if own is not None and own[3] > 0:
            parent_bg = color.composite(own, parent_bg) if own[3] < 1 else (own[0], own[1], own[2], 1.0)
        out[node.i] = parent_bg
    return out


def _text_item(node: Node, bg: color.RGBA) -> Optional[TextItem]:
    if not node.text or node.tbox is None:
        return None
    st = node.st
    fs = float(st.get("fs", 0) or 0)
    if fs <= 0:
        return None
    fw = int(st.get("fw", 400) or 400)
    fg = color.parse(str(st.get("col", "")))
    ratio = color.contrast(fg, bg) if fg is not None else 7.0
    weight = 1.0 + max(-0.25, min(0.75, (fw - 400) / 400.0))
    prominence = fs * weight * max(0.2, min(1.0, ratio / 7.0))
    return TextItem(
        node=node.i, text=node.text, box=node.tbox, fs=fs, fw=fw,
        mono="mono" in str(st.get("ff", "")).lower() or str(st.get("ff", "")).lower() in ("courier", "menlo", "monaco", "consolas"),
        fg=fg, bg=bg, contrast=ratio, prominence=prominence,
        upper=str(st.get("tt", "")) == "uppercase" or (node.text.isupper() and len(node.text) > 2),
    )


def _is_layout_node(node: Node) -> bool:
    return node.w > 0 and node.h > 0


def _signature(snap: Snapshot, i: int) -> str:
    node = snap.node(i)
    kids = [k for k in snap.kids(i) if _is_layout_node(k)]
    tags = ",".join(sorted({k.tag for k in kids}))
    bucket = len(kids) if len(kids) <= 3 else (4 if len(kids) <= 5 else 6)
    has_text = snap.subtree_text.get(i, False)
    return f"{node.tag}[{tags}]#{bucket}{'t' if has_text else '-'}"


def _stacked(nodes: Sequence[Node]) -> bool:
    if len(nodes) < 2:
        return False
    ordered = sorted(nodes, key=lambda n: (n.y, n.x))
    ok = sum(1 for a, b in zip(ordered, ordered[1:]) if b.y >= a.y2 - 1.0)
    return ok >= 0.6 * (len(ordered) - 1)


def _has_border(node: Node) -> bool:
    bw = node.st.get("bw") or [0, 0, 0, 0]
    bst = node.st.get("bst") or [0, 0, 0, 0]
    return any(w > 0 and s for w, s in zip(bw, bst))


def _is_divider(node: Node) -> bool:
    if node.tag == "hr" or node.role == "separator":
        return True
    bw = node.st.get("bw") or [0, 0, 0, 0]
    bst = node.st.get("bst") or [0, 0, 0, 0]
    top = bw[0] > 0 and bst[0]
    bottom = bw[2] > 0 and bst[2]
    left = bw[3] > 0 and bst[3]
    right = bw[1] > 0 and bst[1]
    return bool((top or bottom) and not (left or right))


def _is_box(node: Node, parent_bg: color.RGBA) -> bool:
    if node.inter or node.tag in MEDIA_TAGS or _is_avatar(node):
        return False
    if node.w < MIN_BOX_PX or node.h < MIN_BOX_PX and node.w < MIN_BOX_PX * 2:
        return False
    st = node.st
    if _has_border(node) and not _is_divider(node):
        return True
    own = color.parse(str(st.get("bg", ""))) if st else None
    if own is not None and own[3] >= 0.05:
        shown = color.composite(own, parent_bg)
        if abs(color.luminance(shown) - color.luminance(parent_bg)) >= 0.01:
            return True
    return bool(st.get("bsh"))


# -- bands / features ---------------------------------------------------------------------------------


def line_bands(items: Sequence[TextItem]) -> List[List[TextItem]]:
    """Group text items into visual lines: items overlapping a band by >=40% of their height share it."""
    bands: List[List[TextItem]] = []
    spans: List[Tuple[float, float]] = []
    for item in sorted(items, key=lambda t: (t.box[1], t.box[0])):
        top, bottom = item.box[1], item.box[1] + item.box[3]
        for k, (b1, b2) in enumerate(spans):
            overlap = min(bottom, b2) - max(top, b1)
            if overlap >= 0.4 * min(item.box[3], b2 - b1):
                bands[k].append(item)
                spans[k] = (min(b1, top), max(b2, bottom))
                break
        else:
            bands.append([item])
            spans.append((top, bottom))
    return bands


def _entry_features(snap: Snapshot, texts: Dict[int, TextItem], bg: Dict[int, color.RGBA], i: int,
                    constant_texts: Sequence[str]) -> EntryFeatures:
    node = snap.node(i)
    items = [texts[d.i] for d in snap.descendants(i) if d.i in texts]
    if i in texts:
        items.insert(0, texts[i])
    bands = line_bands(items)
    primary = max(items, key=lambda t: (t.prominence, -t.box[1], -t.box[0])) if items else None
    secondary = 0
    for band in bands:
        if primary is not None and primary not in band and max(t.prominence for t in band) < 0.9 * primary.prominence:
            secondary += 1
    members = [node] + list(snap.descendants(i))
    boxes = depth = 0
    box_ids = set()
    divider_lines = set()
    for m in members:
        parent_bg = bg.get(m.p, bg.get(i, (255.0, 255.0, 255.0, 1.0))) if m.p >= 0 else (255.0, 255.0, 255.0, 1.0)
        if _is_divider(m):
            bwid = m.st.get("bw") or [0, 0, 0, 0]
            divider_lines.add(round(m.y2 if bwid[2] > 0 else m.y))
        if _is_box(m, parent_bg):
            boxes += 1
            box_ids.add(m.i)
    for m in members:
        if m.i in box_ids:
            d = 1 + sum(1 for a in snap.ancestors(m.i) if a.i in box_ids and a.i != i and snap.node(i).y <= a.y)
            depth = max(depth, d)
    styles = {(round(t.fs), t.fw, t.mono, tuple(int(c) for c in (t.fg or (0, 0, 0, 1))[:3])) for t in items}
    competitors = 0
    if primary is not None:
        competitors = sum(1 for t in items if t is not primary and t.prominence >= 0.65 * primary.prominence)
    constants = sum(1 for t in items if t.text in constant_texts)
    dividers = len(divider_lines)
    rich = any(m.inter or m.tag in MEDIA_TAGS or _is_avatar(m) for m in members)
    has_disclosure = any(
        d.at.get("aria-expanded") is not None or d.tag in ("details", "summary") for d in members
    )
    return EntryFeatures(
        node=i, height=node.h, width=node.w, texts=items, bands=bands, primary=primary, secondary_bands=secondary,
        boxes=boxes, dividers=dividers, box_depth=depth, styles=len(styles), competitors=competitors,
        constants=constants, has_disclosure=has_disclosure, rich=rich,
    )


def _entry_classes(snap: Snapshot, texts: Dict[int, TextItem], bg: Dict[int, color.RGBA]) -> List[EntryClass]:
    groups: Dict[str, List[Tuple[int, List[Node]]]] = {}
    for parent in snap.nodes:
        kids = [k for k in snap.kids(parent.i) if _is_layout_node(k) and k.h >= 10]
        if len(kids) < 3:
            continue
        by_sig: Dict[str, List[Node]] = {}
        for k in kids:
            by_sig.setdefault(_signature(snap, k.i), []).append(k)
        for sig, members in by_sig.items():
            if len(members) >= 3 and sig.endswith("t") and _stacked(members):
                groups.setdefault(sig, []).append((parent.i, sorted(members, key=lambda n: n.y)))
    classes: List[EntryClass] = []
    for sig, parts in groups.items():
        members = [n for _, ms in parts for n in ms]
        pitches: List[float] = []
        for _, ms in parts:
            pitches += [b.y - a.y for a, b in zip(ms, ms[1:]) if b.y > a.y]
        cls = EntryClass(signature=sig, members=[n.i for n in members], parents=[p for p, _ in parts],
                         pitch=_med(pitches, members[0].h if members else 0.0))
        # constants: texts present in >=80% of the siblings of each parent group
        constant_texts: set = set()
        for _, ms in parts:
            counts: Dict[str, int] = {}
            for m in ms:
                seen = {texts[d.i].text for d in [m, *snap.descendants(m.i)] if d.i in texts}
                for t in seen:
                    counts[t] = counts.get(t, 0) + 1
            for t, c in counts.items():
                if c >= 0.8 * len(ms) and len(t) >= 2 and not t.replace(".", "").replace("%", "").isdigit():
                    constant_texts.add(t)
        cls.constant_texts = constant_texts
        classes.append(cls)
    # a class whose members each wrap >=2.5 members of a MORE numerous class is a container (sections
    # around rows), not an entry; its inner class is what the user scans.
    member_sets = {c.signature: set(c.members) for c in classes}
    dropped: set = set()
    for a in classes:
        for b in classes:
            if a is b or b.n < a.n:
                continue
            per_outer: Dict[int, int] = {m: 0 for m in a.members}
            for m in b.members:
                for x in snap.ancestors(m):
                    if x.i in member_sets[a.signature]:
                        per_outer[x.i] += 1
                        break
            if _med(list(per_outer.values())) >= 4:  # sections around rows; 3 meta lines inside a row are parts of the row
                dropped.add(a.signature)
                break
    keep = [c for c in classes if c.signature not in dropped]
    for c in keep:
        c.features = [_entry_features(snap, texts, bg, m, c.constant_texts) for m in c.members]
    return sorted(keep, key=lambda c: -c.n)


# -- relations ----------------------------------------------------------------------------------------


def _edge_distance(a: Box, b: Box) -> float:
    dx = max(b[0] - (a[0] + a[2]), a[0] - (b[0] + b[2]), 0.0)
    dy = max(b[1] - (a[1] + a[3]), a[1] - (b[1] + b[3]), 0.0)
    return math.hypot(dx, dy)


def _relations(snap: Snapshot, texts: Dict[int, TextItem]) -> List[Relation]:
    rels: List[Relation] = []
    names = Names(snap)
    controls = [
        n for n in snap.nodes
        if n.tag in CONTROL_TAGS and n.at.get("type", "") not in NON_TEXT_INPUT_TYPES and n.w > 0 and n.h > 0
    ]
    labelled = set()
    for c in controls:
        for lab in names.labels_of(c):
            rels.append(Relation("label_for", lab, c.i, "declared", 1.0))
            labelled.add(c.i)
        lb = c.at.get("aria-labelledby")
        if lb and c.i not in labelled:
            for ident in str(lb).split():
                if ident in names.ids:
                    rels.append(Relation("label_for", names.ids[ident], c.i, "declared", 1.0))
                    labelled.add(c.i)
    for c in controls:
        if c.i in labelled or c.at.get("aria-label"):
            continue
        best: Optional[Tuple[float, int]] = None
        for t in texts.values():
            if t.box[1] + t.box[3] > c.y + 2 and t.box[0] > c.x2:  # text above or left only
                continue
            if t.node == c.i or t.text.strip() == "":
                continue
            d = _edge_distance(t.box, c.box)
            if d <= 64 and (best is None or d < best[0]):
                best = (d, t.node)
        if best is not None:
            rels.append(Relation("label_for", best[1], c.i, "inferred", max(0.3, 1.0 - best[0] / 80.0)))
    # headings: h1-h6 / role=heading -> the following siblings in the same parent until the next heading
    heads = [n for n in snap.nodes if n.tag in HEADING_TAGS or n.role == "heading"]
    for h in heads:
        sibs = snap.kids(h.p) if h.p >= 0 else []
        after = [s for s in sibs if s.y > h.y]
        for s in sorted(after, key=lambda n: n.y):
            if s.tag in HEADING_TAGS or s.role == "heading":
                break
            rels.append(Relation("heading_of", h.i, s.i, "declared", 1.0))
            break  # the first block after a heading is what it heads; geometry rules look at that block
    return rels


_UNIT = re.compile(r"^(px|%|rem|em|ms|s|sec|min|h|d|[kKMG]i?B|B|kg|g|km|m|cm|mm|°|USD|EUR|RUB|\$|€|₽|×|x)$")
_NUMBER = re.compile(r"^[-+]?\d[\d .,]*$|^‹(?:count|num|total|size|bytes|duration|width|height|amount|price|value)\w*")
_ERRORISH = re.compile(r"^(error\b|failed\b|could ?n[o']t\b|unable to\b|invalid\b|ошибка|не удалось)", re.I)
_FIX = re.compile(r"\b(retry|try again|reload|reconnect|sign in|log in|open settings|fix|повторить)\b", re.I)


def _controls_within(snap: Snapshot, i: int) -> List[Node]:
    return [n for n in snap.descendants(i) if n.tag in CONTROL_TAGS]


def _meaning_relations(snap: Snapshot, texts: Dict[int, TextItem], classes: List[EntryClass]) -> List[Relation]:
    """action -> object, value -> unit, error -> field and fix -> error."""
    rels: List[Relation] = []
    for cls in classes:
        for features in cls.features:
            if features.primary is None:
                continue
            for d in snap.descendants(features.node):
                if d.inter and d.tag in ("button", "a"):
                    rels.append(Relation("action_object", d.i, features.primary.node, "inferred", 0.7))
    for i, item in texts.items():
        if not _NUMBER.match(item.text.strip()):
            continue
        node = snap.node(i)
        for sibling in snap.kids(node.p) if node.p >= 0 else ():
            if sibling.i != i and _UNIT.match(sibling.text.strip()):
                rels.append(Relation("value_unit", i, sibling.i, "inferred", 0.8))
                break
    described: Dict[str, int] = {}
    for n in snap.nodes:
        for key in ("aria-describedby", "aria-errormessage"):
            for ident in str(n.at.get(key, "")).split():
                described.setdefault(ident, n.i)
    for n in snap.nodes:
        if not (n.role == "alert" or _ERRORISH.match(n.text.strip())
                or any(c.startswith(("text-destructive", "text-red-", "text-error")) for c in n.cls.split())):
            continue
        if n.tag in CONTROL_TAGS or n.tag == "button":
            continue
        ident = n.at.get("id")
        if isinstance(ident, str) and ident in described:
            rels.append(Relation("error_of", n.i, described[ident], "declared", 1.0))
        else:
            # An error belongs to a field only inside that field's own wrapper: a block that also
            # holds other fields is form-level, and attaching it to the nearest one is a guess.
            scope = snap.get(n.p)
            for _ in range(2):
                if scope is None:
                    break
                controls = _controls_within(snap, scope.i)
                if controls:
                    if len(controls) == 1 and controls[0].i < n.i:
                        rels.append(Relation("error_of", n.i, controls[0].i, "inferred", 0.6))
                    break
                scope = snap.get(scope.p)
        area = snap.get(n.p)
        for candidate in snap.descendants(area.i) if area is not None else ():
            if candidate.inter and candidate.i != n.i and _FIX.search(candidate.text or candidate.name or ""):
                rels.append(Relation("fix_of", candidate.i, n.i, "inferred", 0.8))
                break
    return rels


def build_graph(snap: Snapshot) -> Graph:
    bg = effective_backgrounds(snap)
    texts: Dict[int, TextItem] = {}
    for node in snap.nodes:
        item = _text_item(node, bg.get(node.i, (255.0, 255.0, 255.0, 1.0)))
        if item is not None:
            texts[node.i] = item
    classes = _entry_classes(snap, texts, bg)
    relations = _relations(snap, texts) + _meaning_relations(snap, texts, classes)
    return Graph(snap=snap, texts=texts, classes=classes, relations=relations, bg=bg)
