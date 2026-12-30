"""The UI snapshot: DOM + geometry + computed style of one rendered screen, as plain data.

WHAT THIS FILE IS
    ``Snapshot`` is the one input of every runtime UX/DS rule (L1 technical, L2 consistency, L3
    information design, L4 visual quality). It is produced by ``capture`` from a headless browser
    (exact) or by ``synth`` from JSX source (estimated), and it is a pure value: JSON in, JSON out,
    a stable digest, no browser needed to analyse it. Rules therefore run in milliseconds, cache by
    digest, and can be replayed in an eval years later.

HOW IT'S REACHED
    ``Snapshot.from_dict(json.load(f))`` / ``Snapshot.load(path)``; ``capture.capture_many`` and
    ``synth.snapshot_from_jsx`` return one. ``graph.build_graph`` consumes it.

INVARIANTS
    * Only elements that take part in layout are stored (``display:none`` subtrees are dropped,
      ``display:contents`` boxes are kept without geometry). ``i`` is the DOM pre-order index, so a
      parent always precedes its children and ``children`` is built in one pass.
    * Geometry is in CSS pixels in *document* coordinates (scroll offsets already added), rounded to
      0.1. Style numbers are pixels; colours are the browser's ``rgb()/rgba()`` strings.
    * ``text`` is the element's OWN text nodes only (not descendants), whitespace-collapsed and cut at
      ``MAX_TEXT``; ``tbox`` is the union of those text nodes' client rects.
    * The schema is closed: ``from_dict`` refuses another ``schema`` value rather than guessing.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

SCHEMA = "agenttools.uxsnap/v1"
MAX_TEXT = 240
Box = Tuple[float, float, float, float]  # x, y, w, h


@dataclass
class Node:
    i: int
    p: int
    tag: str
    cls: str = ""
    role: str = ""
    name: str = ""
    text: str = ""
    box: Box = (0.0, 0.0, 0.0, 0.0)
    tbox: Optional[Box] = None
    st: Dict[str, Any] = field(default_factory=dict)
    at: Dict[str, Any] = field(default_factory=dict)
    sc: Optional[Tuple[int, int, int, int]] = (
        None  # scrollWidth, clientWidth, scrollHeight, clientHeight
    )
    hit: Optional[bool] = None
    inter: bool = False
    labels: Tuple[int, ...] = ()
    comp: str = (
        ""  # component name in source ("Button", "TokenRow"), "" for plain elements
    )
    lit: str = ""  # literal part of ``text`` (copy rules never judge runtime values)
    states: Dict[str, Any] = field(
        default_factory=dict
    )  # state variant -> utilities/declarations
    flags: Tuple[
        str, ...
    ] = ()  # repeated, conditional, dynamic, spread, else-branch, hidden
    loc: Optional[Tuple[int, int, int]] = None  # source line, column, end line

    @property
    def x(self) -> float:
        return self.box[0]

    @property
    def y(self) -> float:
        return self.box[1]

    @property
    def w(self) -> float:
        return self.box[2]

    @property
    def h(self) -> float:
        return self.box[3]

    @property
    def x2(self) -> float:
        return self.box[0] + self.box[2]

    @property
    def y2(self) -> float:
        return self.box[1] + self.box[3]

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "i": self.i,
            "p": self.p,
            "tag": self.tag,
            "box": list(self.box),
        }
        for key, value in (
            ("cls", self.cls),
            ("role", self.role),
            ("name", self.name),
            ("text", self.text),
            ("st", self.st),
            ("at", self.at),
            ("comp", self.comp),
            ("lit", self.lit),
            ("states", self.states),
        ):
            if value:
                out[key] = value
        if self.flags:
            out["flags"] = list(self.flags)
        if self.loc is not None:
            out["loc"] = list(self.loc)
        if self.tbox is not None:
            out["tbox"] = list(self.tbox)
        if self.sc is not None:
            out["sc"] = list(self.sc)
        if self.hit is not None:
            out["hit"] = self.hit
        if self.inter:
            out["inter"] = True
        if self.labels:
            out["labels"] = list(self.labels)
        return out

    @staticmethod
    def from_dict(raw: Mapping[str, Any]) -> "Node":
        box = raw.get("box") or [0, 0, 0, 0]
        tbox = raw.get("tbox")
        sc = raw.get("sc")
        return Node(
            i=int(raw["i"]),
            p=int(raw["p"]),
            tag=str(raw["tag"]),
            cls=str(raw.get("cls", "")),
            role=str(raw.get("role", "")),
            name=str(raw.get("name", "")),
            text=str(raw.get("text", "")),
            box=(float(box[0]), float(box[1]), float(box[2]), float(box[3])),
            tbox=None
            if tbox is None
            else (float(tbox[0]), float(tbox[1]), float(tbox[2]), float(tbox[3])),
            st=dict(raw.get("st") or {}),
            at=dict(raw.get("at") or {}),
            sc=None if sc is None else (int(sc[0]), int(sc[1]), int(sc[2]), int(sc[3])),
            hit=raw.get("hit"),
            inter=bool(raw.get("inter", False)),
            labels=tuple(int(n) for n in raw.get("labels", ())),
            comp=str(raw.get("comp", "")),
            lit=str(raw.get("lit", "")),
            states=dict(raw.get("states") or {}),
            flags=tuple(raw.get("flags", ())),
            loc=None
            if raw.get("loc") is None
            else (int(raw["loc"][0]), int(raw["loc"][1]), int(raw["loc"][2])),
        )


@dataclass
class Snapshot:
    meta: Dict[str, Any]
    nodes: List[Node]
    children: Dict[int, List[int]] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        if not self.children:
            self.children = {}
            for node in self.nodes:
                if node.p >= 0:
                    self.children.setdefault(node.p, []).append(node.i)
        self._by_i = {n.i: n for n in self.nodes}
        if len(self._by_i) != len(self.nodes):
            raise ValueError("Duplicate node")
        checked = set()
        for node in self.nodes:
            path = set()
            current = node.i
            while current >= 0 and current not in checked:
                if current in path or current not in self._by_i:
                    raise ValueError("Invalid parent chain")
                path.add(current)
                current = self._by_i[current].p
            checked.update(path)
        # Verify contiguous pre-order before using slices. A breadth-first
        # list can have dense IDs and still place siblings inside a subtree.
        children = {}
        for node in self.nodes:
            if node.i < 0:
                raise ValueError("Negative node ID")
            if node.p >= 0:
                children.setdefault(node.p, []).append(node.i)
        self.children = children
        stack = [node.i for node in reversed(self.nodes) if node.p < 0]
        order = []
        while stack:
            current = stack.pop()
            order.append(current)
            stack.extend(reversed(children.get(current, ())))
        self._aligned = order == list(range(len(self.nodes))) and all(
            n.i == k for k, n in enumerate(self.nodes)
        )
        self._end = list(range(len(self.nodes)))
        if self._aligned:
            for n in reversed(self.nodes):
                if n.p >= 0 and self._end[n.i] > self._end[n.p]:
                    self._end[n.p] = self._end[n.i]
        # subtree_text[i] is True when node i or any descendant carries own text (one reverse pass: parents precede children)
        self.subtree_text: Dict[int, bool] = {n.i: bool(n.text) for n in self.nodes}
        for i in reversed(order):
            n = self._by_i[i]
            if n.p >= 0 and self.subtree_text.get(n.i):
                self.subtree_text[n.p] = True

    # -- access -------------------------------------------------------------------------------
    def node(self, i: int) -> Node:
        return self._by_i[i]

    def get(self, i: int) -> Optional[Node]:
        return self._by_i.get(i)

    def kids(self, i: int) -> List[Node]:
        return [self._by_i[c] for c in self.children.get(i, ())]

    def descendants(self, i: int) -> Iterator[Node]:
        if (
            self._aligned
        ):  # pre-order: the descendants of i are the contiguous slice after it
            return iter(self.nodes[i + 1 : self._end[i] + 1])
        return self._descendants_walk(i)

    def _descendants_walk(self, i: int) -> Iterator[Node]:
        stack = list(reversed(self.children.get(i, ())))
        while stack:
            cur = stack.pop()
            yield self._by_i[cur]
            stack.extend(reversed(self.children.get(cur, ())))

    def ancestors(self, i: int) -> Iterator[Node]:
        cur = self._by_i[i].p
        while cur >= 0 and cur in self._by_i:
            yield self._by_i[cur]
            cur = self._by_i[cur].p

    @property
    def viewport(self) -> Tuple[float, float]:
        vp = self.meta.get("viewport") or {}
        return float(vp.get("w", 0)), float(vp.get("h", 0))

    @property
    def doc(self) -> Tuple[float, float]:
        d = self.meta.get("doc") or {}
        return float(d.get("w", 0)), float(d.get("h", 0))

    # -- identity -----------------------------------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": SCHEMA,
            "meta": self.meta,
            "nodes": [n.to_dict() for n in self.nodes],
        }

    def digest(self) -> str:
        """Hash of what rules can see; ``meta`` keys that name the capture (not the screen) are left out."""
        stable_meta = {
            k: v
            for k, v in self.meta.items()
            if k not in ("captured_at", "capture_ms", "id", "source")
        }
        blob = json.dumps(
            {"meta": stable_meta, "nodes": [n.to_dict() for n in self.nodes]},
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    @staticmethod
    def from_dict(raw: Mapping[str, Any]) -> "Snapshot":
        if raw.get("schema") != SCHEMA:
            raise ValueError(f"not a {SCHEMA} snapshot (schema={raw.get('schema')!r})")
        return Snapshot(
            meta=dict(raw.get("meta") or {}),
            nodes=[Node.from_dict(n) for n in raw.get("nodes", ())],
        )

    @staticmethod
    def load(path: Path) -> "Snapshot":
        return Snapshot.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                self.to_dict(),
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )


def merge_boxes(boxes: Sequence[Box]) -> Optional[Box]:
    """Union bounding box of non-empty boxes, or None."""
    real = [b for b in boxes if b[2] > 0 and b[3] > 0]
    if not real:
        return None
    x1 = min(b[0] for b in real)
    y1 = min(b[1] for b in real)
    x2 = max(b[0] + b[2] for b in real)
    y2 = max(b[1] + b[3] for b in real)
    return (x1, y1, x2 - x1, y2 - y1)
