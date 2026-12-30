"""Graph and metric rules over a Snapshot (L1 technical, L2 consistency, L3 information design, L4 visual).

WHAT THIS FILE IS
    ``analyze_snapshot`` runs every snapshot rule of the registry over one rendered screen and returns
    ``UxFinding`` values; with a ``baseline`` (the same screen before the change) it also runs the
    regression rules. Rules read the semantic graph (``graph.build_graph``): entry classes for
    list-level information design, relations for label/heading proximity, raw nodes for technical checks.
    Nothing here touches a browser, a clock or the network, so a result is a pure function of
    (snapshot digest, thresholds, ruleset version) and is cached on exactly that.

HOW IT'S REACHED
    ``agenttools_uxlint_source.gates`` (gate plugins), the CLI (``uxlint run``), and ``eval.runner``.

INVARIANTS
    * A list-level rule applies only to an entry class (>=3 stacked siblings of one structure, each with
      text); a single tall card or a form is never judged by list density.
    * Medians, not means: one odd entry (a long error row) must not decide a verdict about the list.
    * Every finding carries the measured numbers in ``evidence``; thresholds live in ``Thresholds``.
    * Regression findings use the same rule ids as the absolute ones with ``evidence.mode ==
      "regression"``; a screen that is bad in both versions is reported once, as absolute.
"""

from __future__ import annotations

import re
import statistics
from dataclasses import replace
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from . import color
from .graph import EntryClass, Graph, TextItem, _edge_distance, _is_layout_node, build_graph
from .rules import RULES, Thresholds, UxFinding
from .snapshot import Snapshot


def _med(values: Iterable[float], default: float = 0.0) -> float:
    data = list(values)
    return float(statistics.median(data)) if data else default


def _band_height(band: Sequence[TextItem]) -> float:
    return max(t.box[1] + t.box[3] for t in band) - min(t.box[1] for t in band)


def class_stats(snap: Snapshot, cls: EntryClass, th: Thresholds) -> Dict[str, Any]:
    """Medians over the entries of one class; the numbers every list-level rule and the eval report use."""
    fs = cls.features
    vh = snap.viewport[1] or 800.0
    pitch = cls.pitch or _med(f.height for f in fs)
    primary_band_items: List[int] = []
    primary_band_h: List[float] = []
    meta_share: List[float] = []
    middle: List[int] = []
    attention: List[int] = []
    for f in fs:
        if f.primary is None or not f.bands:
            continue
        band = next((b for b in f.bands if f.primary in b), f.bands[0])
        primary_band_items.append(len(band))
        ph = _band_height(band)
        primary_band_h.append(ph)
        meta_share.append(max(0.0, 1.0 - ph / f.height) if f.height > 0 else 0.0)
        p1 = f.primary.prominence or 1.0
        middle.append(sum(1 for t in f.texts if t is not f.primary and th.middle_tier_lo <= t.prominence / p1 < th.middle_tier_hi))
        attention.append(sum(1 for t in f.texts if t is not f.primary and t.prominence / p1 >= th.attention_lo))
    texts_n = _med(len(f.texts) for f in fs)
    chrome = _med(f.boxes + f.dividers for f in fs)
    return {
        "n": cls.n, "signature": cls.signature, "pitch": round(pitch, 1),
        "per_viewport": round(vh / pitch, 1) if pitch else 0.0,
        "height": round(_med(f.height for f in fs), 1), "lines": _med(len(f.bands) for f in fs),
        "secondary_lines": _med(f.secondary_bands for f in fs), "boxes": _med(f.boxes for f in fs),
        "dividers": _med(f.dividers for f in fs), "box_depth": _med(f.box_depth for f in fs),
        "styles": _med(f.styles for f in fs), "texts": texts_n, "constants": _med(f.constants for f in fs),
        "constants_fraction": round(_med(f.constants for f in fs) / texts_n, 2) if texts_n else 0.0,
        "primary_band_items": _med(primary_band_items), "meta_height_share": round(_med(meta_share), 2),
        "primary_density": round(_med(primary_band_items) / _med(f.height for f in fs) * 100, 1)
        if fs and _med(f.height for f in fs) else 0.0,
        "middle_tier": _med(middle), "attention": _med(attention), "chrome": chrome,
        "rich": round(sum(1 for f in fs if f.rich) / len(fs), 2) if fs else 0.0, "boxes_total": _med(f.boxes for f in fs),
        "chrome_per_text": round(chrome / texts_n, 2) if texts_n else 0.0,
        "disclosure": any(f.has_disclosure for f in fs), "viewport_h": vh,
    }


def main_class(graph: Graph, th: Thresholds) -> Optional[EntryClass]:
    """The entry class a regression compares: the most numerous list on the screen."""
    classes = [c for c in graph.classes if c.n >= th.entries_min]
    return max(classes, key=lambda c: (c.n, sum(f.height for f in c.features)), default=None)


# -- L3 / L4 list rules -----------------------------------------------------------------------------------


def _list_rules(snap: Snapshot, graph: Graph, th: Thresholds, path: str) -> List[UxFinding]:
    out: List[UxFinding] = []
    for cls in graph.classes:
        if cls.n < th.entries_min:
            continue
        s = class_stats(snap, cls, th)
        first = cls.members[0]
        scope = f"{cls.n} entries (pitch {s['pitch']:g}px)"
        rich = s["rich"] >= 0.5  # controls/avatars/media can explain an entry's height: escalate, do not alert
        amb = {"ambiguous": True} if rich else {}
        sections = any(d.tag in ("h1", "h2") for m in cls.members for d in snap.descendants(m))  # page sections
        if (s["per_viewport"] <= th.vert_per_viewport_max and s["pitch"] >= th.vert_pitch_min and not sections
                and (s["lines"] >= 3 or s["secondary_lines"] >= 2 or s["boxes"] >= 2)):
            out.append(UxFinding(
                "layout.vertical-economy",
                f"Only {s['per_viewport']:g} of {cls.n} entries fit in a {s['viewport_h']:g}px viewport: "
                f"each entry is {s['height']:g}px tall for {s['lines']:g} lines of text and {s['boxes']:g} nested boxes.",
                path, node=first, confidence=0.4 if rich else 0.8, evidence={**s, **amb},
                fix="Keep one compact row per entry; move secondary lines behind a disclosure.",
            ))
        if s["secondary_lines"] >= th.secondary_lines_min and s["meta_height_share"] >= th.meta_height_share_min:
            out.append(UxFinding(
                "information.density",
                f"{scope}: {s['secondary_lines']:g} secondary lines per entry take {s['meta_height_share']:.0%} of "
                f"the entry height; the primary line carries {s['primary_band_items']:g} fields ({s['primary_density']:g} per 100px).",
                path, node=first, confidence=0.4 if rich else 0.75, evidence={**s, **amb},
                fix="Show the values users scan on one line; demote or merge the metadata.",
            ))
        if s["attention"] >= th.attention_min:
            out.append(UxFinding(
                "information.hierarchy",
                f"{scope}: {s['attention']:g} fields per entry draw at least {th.attention_lo:.0%} of the primary field's "
                f"prominence, so name, value and details compete.",
                path, node=first, confidence=0.7, evidence=s,
                fix="Make one field clearly primary and reduce the rest to a single secondary tier.",
            ))
        if s["secondary_lines"] >= th.secondary_lines_min and not s["disclosure"]:
            out.append(UxFinding(
                "information.progressive-disclosure",
                f"{scope}: {s['secondary_lines']:g} secondary lines are shown on every entry and no entry has a "
                f"disclosure control.",
                path, node=first, confidence=0.4 if rich else 0.7, evidence={**s, **amb},
                fix="Collapse rarely needed details behind a toggle (aria-expanded) or a detail view.",
            ))
        if s["constants"] >= th.constants_min and s["constants_fraction"] >= th.constants_fraction_min:
            out.append(UxFinding(
                "information.redundancy",
                f"{scope}: {s['constants']:g} of {s['texts']:g} text items per entry are identical on sibling entries "
                f"({s['constants_fraction']:.0%}).",
                path, node=first, confidence=0.7, evidence=s,
                fix="Hoist repeated captions into a column header or the section title.",
            ))
        if s["chrome_per_text"] >= th.chrome_per_text_min and (
                s["chrome"] >= th.chrome_items_min or (s["box_depth"] >= 2 and s["boxes"] >= th.nested_boxes_min)):
            out.append(UxFinding(
                "visual.complexity",
                f"{scope}: {s['boxes']:g} boxes and {s['dividers']:g} dividers (nesting depth {s['box_depth']:g}) "
                f"around {s['texts']:g} text items.",
                path, node=first, confidence=0.7, evidence=s,
                fix="Drop nested boxes and inner dividers; one separator or none is enough for a list.",
            ))
        out += _rhythm_and_alignment(snap, cls, th, path)
        out += _sibling_inconsistency(snap, cls, th, path)
    return out


_TABLE_PARTS = frozenset(("table", "thead", "tbody", "tfoot", "tr", "td", "th"))


def _rhythm_and_alignment(snap: Snapshot, cls: EntryClass, th: Thresholds, path: str) -> List[UxFinding]:
    out: List[UxFinding] = []
    by_parent: Dict[int, set] = {}
    for m in cls.members:
        by_parent.setdefault(snap.node(m).p, set()).add(m)
    for parent, members in by_parent.items():
        if len(members) < 4 or any(snap.node(m).tag in _TABLE_PARTS for m in members):
            continue  # table layout spaces rows itself; its estimate says nothing about the author's rhythm
        # A gap is judged only between entries that are neighbours: headings separated by their
        # sections' prose are not one list with uneven spacing.
        ordered = sorted((k for k in snap.kids(parent) if _is_layout_node(k)), key=lambda n: n.y)
        gaps = [b.y - a.y2 for a, b in zip(ordered, ordered[1:]) if a.i in members and b.i in members]
        if len(gaps) >= 3 and max(gaps) - min(gaps) > th.rhythm_tolerance_px and min(gaps) >= -1:
            out.append(UxFinding(
                "visual.rhythm",
                f"Gaps between {len(members)} sibling entries range {min(gaps):g}-{max(gaps):g}px.",
                path, node=min(members), confidence=0.6, severity="info",
                evidence={"gaps": [round(g, 1) for g in gaps[:12]], "parent": parent},
            ))
    xs = sorted({round(x, 1) for x in (min((t.box[0] for t in f.texts), default=0.0) for f in cls.features)})
    near = [(a, b) for a, b in zip(xs, xs[1:]) if 0.5 < b - a <= 3.0]
    if near and cls.n >= 4:
        out.append(UxFinding(
            "visual.alignment-drift",
            f"Left edges of the first text in {cls.n} entries differ by {near[0][1] - near[0][0]:g}px "
            f"({near[0][0]:g} vs {near[0][1]:g}): a near-miss alignment.",
            path, node=cls.members[0], confidence=0.6, severity="info", evidence={"edges": xs[:8]},
        ))
    return out


def _sibling_inconsistency(snap: Snapshot, cls: EntryClass, th: Thresholds, path: str) -> List[UxFinding]:
    sigs: Dict[Tuple[Any, ...], int] = {}
    for m in cls.members:
        n = snap.node(m)
        pad = tuple(round(v / th.sibling_pad_tolerance_px) for v in (n.st.get("pad") or [0, 0, 0, 0]))
        key = (pad, round(float(n.st.get("br", 0) or 0)), round(float(n.st.get("fs", 0) or 0)))
        sigs[key] = sigs.get(key, 0) + 1
    if len(sigs) > 1:
        top = max(sigs.values())
        odd = sum(sigs.values()) - top
        if odd >= max(2, 0.1 * cls.n):
            return [UxFinding(
                "ds.sibling-inconsistency",
                f"{odd} of {cls.n} sibling entries use a different padding/radius/font size than the {top} most common.",
                path, node=cls.members[0], confidence=0.6, evidence={"variants": len(sigs), "odd": odd, "n": cls.n},
            )]
    return []


# -- L3 relations: proximity -------------------------------------------------------------------------------


def _relation_rules(snap: Snapshot, graph: Graph, th: Thresholds, path: str) -> List[UxFinding]:
    out: List[UxFinding] = []
    declared: Dict[int, List[int]] = {}
    for r in graph.relations:
        if r.kind == "label_for" and r.basis == "declared":
            declared.setdefault(r.dst, []).append(r.src)
    all_labels = {lab for labs in declared.values() for lab in labs}
    controls = {n.i for n in snap.nodes if n.i in declared}
    for control in sorted(controls):
        cnode = snap.node(control)
        own = min(declared[control], key=lambda l: _edge_distance(snap.node(l).box, cnode.box))
        d_own = _edge_distance(snap.node(own).box, cnode.box)
        if d_own < th.proximity_min_own_px:
            continue
        nearest: Optional[Tuple[float, int]] = None
        for lab in all_labels:
            if lab in declared[control]:
                continue
            d = _edge_distance(snap.node(lab).box, cnode.box)
            if nearest is None or d < nearest[0]:
                nearest = (d, lab)
        if nearest is not None and nearest[0] + th.proximity_margin_px <= d_own:
            own_text = snap.node(own).text or snap.node(own).name
            other_text = snap.node(nearest[1]).text or snap.node(nearest[1]).name
            out.append(UxFinding(
                "information.proximity",
                f"Field \"{own_text}\" is {d_own:g}px from its own label but {nearest[0]:g}px from the label "
                f"\"{other_text}\" of another field: the layout groups it with the wrong label.",
                path, node=control, confidence=0.85,
                evidence={"own_label": own_text, "own_px": round(d_own, 1), "other_label": other_text,
                          "other_px": round(nearest[0], 1)},
                fix="Put the label closer to its field than to the neighbouring field's label (e.g. 8px vs 24px).",
            ))
    # heading -> group: the heading must be closer to what it introduces than to what precedes it
    for r in graph.relations:
        if r.kind != "heading_of":
            continue
        head, block = snap.node(r.src), snap.node(r.dst)
        siblings = [s for s in snap.kids(head.p) if s.y2 <= head.y + 1 and s.h > 0] if head.p >= 0 else []
        if not siblings or block.h <= 0:
            continue
        prev = max(siblings, key=lambda s: s.y2)
        above, below = head.y - prev.y2, block.y - head.y2
        if below > 0 and above + th.proximity_margin_px <= below:
            out.append(UxFinding(
                "information.group-heading",
                f"Heading \"{head.text}\" is {above:g}px below the previous block but {below:g}px above the group it introduces.",
                path, node=head.i, confidence=0.8,
                evidence={"above_px": round(above, 1), "below_px": round(below, 1), "heading": head.text},
            ))
    for n in snap.nodes:
        if n.tag in ("input", "select", "textarea") and n.at.get("type", "") not in ("hidden", "submit", "button", "reset", "image") \
                and n.w > 0 and n.h > 0 and n.i not in controls and not n.at.get("aria-label") and not n.at.get("aria-labelledby") \
                and not n.name:
            has_inferred = any(r.kind == "label_for" and r.dst == n.i for r in graph.relations)
            if not has_inferred:
                out.append(UxFinding("information.label-missing", f"<{n.tag}> has no label, aria-label or nearby text.",
                                     path, node=n.i, confidence=0.9))
    return out


# -- L1 technical / a11y -------------------------------------------------------------------------------------


def _technical_rules(snap: Snapshot, graph: Graph, th: Thresholds, path: str) -> List[UxFinding]:
    out: List[UxFinding] = []
    measured = _geometry(snap) == "measured"
    vw = snap.viewport[0]
    for n in snap.nodes if measured else ():
        if n.text and n.sc and n.st.get("ov", ["", ""])[0] in ("hidden", "clip") and n.st.get("to") != "ellipsis" \
                and n.sc[0] > n.sc[1] + 1 and n.st.get("ws") in ("nowrap", "pre"):
            out.append(UxFinding(
                "ux.clipped-text", f"\"{n.text[:40]}\" is {n.sc[0]}px wide in a {n.sc[1]}px box and is cut without an ellipsis.",
                path, node=n.i, confidence=0.85, evidence={"scroll_w": n.sc[0], "client_w": n.sc[1]},
            ))
        if vw and (n.x2 > vw + 1.0 or n.x < -1.0) and n.w > 0 and (n.text or n.inter):
            out.append(UxFinding(
                "ux.offscreen-content", f"<{n.tag}> \"{(n.text or n.name)[:30]}\" spans x {n.x:g}..{n.x2:g} in a {vw:g}px viewport.",
                path, node=n.i, confidence=0.7, evidence={"x": n.x, "x2": n.x2, "viewport_w": vw},
            ))
        # a control partly scrolled or clipped out of view is not "covered": its centre may not be on screen
        if n.inter and n.hit is False and n.w > 0 and n.h > 0 and n.st.get("pe") != "none" and not n.st.get("vis"):
            out.append(UxFinding(
                "ux.unreachable-control", f"<{n.tag}> \"{(n.name or n.text)[:30]}\" is covered by another element at its centre.",
                path, node=n.i, confidence=0.85,
            ))
        if n.inter and n.tag in ("button", "input", "select") or (n.inter and n.role in ("button", "checkbox", "switch", "tab", "menuitem")):
            if 0 < n.w < th.target_min_px or 0 < n.h < th.target_min_px:
                if not (n.tag == "input" and n.at.get("type") in ("checkbox", "radio") and n.st.get("op", 1) == 0):
                    out.append(UxFinding(
                        "a11y.target-size", f"<{n.tag}> target is {n.w:g}x{n.h:g}px, below {th.target_min_px:g}x{th.target_min_px:g}.",
                        path, node=n.i, severity="info", confidence=0.7, evidence={"w": n.w, "h": n.h},
                    ))
    if not measured:
        out += _declared_target_size(snap, th, path)
    out += _contrast(snap, graph, th, path)
    return out


def _declared_target_size(snap: Snapshot, th: Thresholds, path: str) -> List[UxFinding]:
    """From source only an explicit small size is certain: ``h-4 w-4`` on a button, ``w-1`` on a drag handle."""
    out: List[UxFinding] = []
    for n in snap.nodes:
        if "hidden" in n.flags or not (n.inter or "on:pointerdown" in n.at or "on:mousedown" in n.at) or "custom" in n.flags:
            continue
        if n.tag == "input" and n.at.get("type") in ("checkbox", "radio", "hidden"):
            continue
        explicit = {}
        for cls in n.cls.split():
            m = re.match(r"^(h|w|size)-(\d+(?:\.\d+)?|px|\[(\d+)px\])$", cls)
            if m:
                px = 1.0 if m.group(2) == "px" else float(m.group(3)) if m.group(3) else float(m.group(2)) * 4
                for axis in ("h", "w") if m.group(1) == "size" else (m.group(1),):
                    explicit[axis] = px
        small = {axis: px for axis, px in explicit.items() if 0 < px < th.target_min_px}
        if not small or any(c.startswith(("p-", "px-", "py-", "before:", "after:")) for c in n.cls.split()):
            continue
        if len(small) < 2 and not ("on:pointerdown" in n.at or "on:mousedown" in n.at):
            continue
        size = " x ".join(f"{explicit.get(a, 0):g}" for a in ("w", "h"))
        out.append(UxFinding(
            "a11y.target-size", f"<{n.tag}> target is {size}px by its classes, below {th.target_min_px:g}px.", path,
            line=n.loc[0] if n.loc else 0, col=n.loc[1] if n.loc else 0, end_line=n.loc[2] if n.loc else 0, node=n.i,
            severity="info", confidence=0.65, evidence={"explicit": explicit, "check": "target:explicit-size"},
            fix="Grow the hit area (padding or a pseudo-element) while keeping the visual size.",
        ))
    return out


def _contrast(snap: Snapshot, graph: Graph, th: Thresholds, path: str) -> List[UxFinding]:
    """AA contrast of every text. Judged from source only when the project tokens are known, in both
    themes; small uppercase section captions without controls report as ``info`` (de-emphasis)."""
    declared = str((snap.meta.get("fidelity") or {}).get("styles", "computed")) == "declared"
    if declared and snap.meta.get("tokens") != "project":
        return []
    sizes = sorted(item.fs for item in graph.texts.values())
    body = sizes[len(sizes) // 2] if sizes else 16.0
    out: List[UxFinding] = []

    def judge(node_i: int, text: str, fs: float, fw: int, ratio: float, upper: bool, theme: str) -> None:
        large = fs >= 24 or (fs >= 18.66 and fw >= 700)
        need = th.contrast_large if large else th.contrast_aa
        if ratio + 0.05 >= need or len(text) < 2:
            return
        node = snap.node(node_i)
        caption = upper and fs <= 0.85 * body and not any(d.inter for d in [node, *snap.descendants(node_i)])
        disabled = any(k in node.at for k in ("disabled", "aria-disabled")) or any(
            "disabled" in a.at for a in snap.ancestors(node_i))
        if disabled:
            return
        out.append(UxFinding(
            "a11y.text-contrast",
            f"\"{text[:30]}\" has contrast {ratio:.1f}:1 (needs {need:g}:1){' in the dark theme' if theme == 'dark' else ''}.",
            path, line=node.loc[0] if node.loc else 0, col=node.loc[1] if node.loc else 0,
            end_line=node.loc[2] if node.loc else 0, node=node_i,
            severity="info" if caption else "warn", confidence=0.5 if caption else 0.8,
            evidence={"ratio": round(ratio, 2), "need": need, "theme": theme, "caption": caption},
        ))

    for item in graph.texts.values():
        if item.fg is None or item.fg[3] <= 0:
            continue
        judge(item.node, item.text, item.fs, item.fw, item.contrast, item.upper, str(snap.meta.get("theme", "light")))
    if declared:
        dark = _dark_backgrounds(snap)
        if dark:
            flagged = {f.node for f in out}
            for item in graph.texts.values():
                fg = color.parse(str(snap.node(item.node).st.get("dcol", "")))
                if fg is None or item.node in flagged:
                    continue
                judge(item.node, item.text, item.fs, item.fw, color.contrast(fg, dark[item.node]), item.upper, "dark")
    return out


def _dark_backgrounds(snap: Snapshot) -> Dict[int, color.RGBA]:
    if not any("dbg" in n.st for n in snap.nodes[:1]):
        return {}
    base = color.parse(str(snap.nodes[0].st.get("dbg", ""))) or (9.0, 9.0, 11.0, 1.0)
    out: Dict[int, color.RGBA] = {}
    for node in snap.nodes:
        under = out.get(node.p, base) if node.p >= 0 else base
        own = color.parse(str(node.st.get("dbg", node.st.get("bg", ""))))
        if own is not None and own[3] > 0:
            under = color.composite(own, under) if own[3] < 1 else (own[0], own[1], own[2], 1.0)
        out[node.i] = under
    return out


def _type_scale(snap: Snapshot, graph: Graph, path: str) -> List[UxFinding]:
    """A size used once, 1px away from a size used many times: a near-miss of the type scale."""
    counts: Dict[float, List[int]] = {}
    for item in graph.texts.values():
        counts.setdefault(round(item.fs, 1), []).append(item.node)
    out: List[UxFinding] = []
    if sum(len(v) for v in counts.values()) < 8:
        return out
    for size, nodes in counts.items():
        near = [s for s, n in counts.items() if s != size and abs(s - size) <= 1.0 and len(n) >= 5]
        if len(nodes) == 1 and near:
            node = snap.node(nodes[0])
            out.append(UxFinding(
                "ds.type-scale-outlier", f"One {size:g}px text where {len(counts[near[0]])} others use {near[0]:g}px.",
                path, line=node.loc[0] if node.loc else 0, node=node.i, severity="info", confidence=0.6,
                evidence={"size": size, "near": near[0]},
            ))
    return out


def _geometry(snap: Snapshot) -> str:
    return str((snap.meta.get("fidelity") or {}).get("geometry", "measured"))


# -- regression ---------------------------------------------------------------------------------------------


def compare_snapshots(before: Snapshot, after: Snapshot, th: Thresholds = Thresholds(), path: Optional[str] = None,
                      graphs: Optional[Tuple[Graph, Graph]] = None) -> List[UxFinding]:
    """Findings caused by the change itself: the same screen, the same list, but worse information design."""
    path = path or str(after.meta.get("id", "snapshot"))
    gb, ga = graphs or (build_graph(before), build_graph(after))
    cb, ca = main_class(gb, th), main_class(ga, th)
    if cb is None or ca is None:
        return []
    sb, sa = class_stats(before, cb, th), class_stats(after, ca, th)
    out: List[UxFinding] = []
    fields_before = sb["texts"]
    fields_after = sa["texts"]
    if sa["per_viewport"] > 0 and sb["per_viewport"] > 0 and sa["per_viewport"] <= th.vert_regress_ratio * sb["per_viewport"] \
            and sa["per_viewport"] <= th.vert_regress_per_vp_max:
        out.append(UxFinding(
            "layout.vertical-economy",
            f"Entries visible per viewport fell from {sb['per_viewport']:g} to {sa['per_viewport']:g} "
            f"(pitch {sb['pitch']:g}px -> {sa['pitch']:g}px) while fields per entry went {fields_before:g} -> {fields_after:g}.",
            path, node=ca.members[0], confidence=0.9,
            evidence={"mode": "regression", "before": sb, "after": sa},
            fix="Add the new data through progressive disclosure; keep the entry height of the previous version.",
        ))
    if sb["primary_density"] > 0 and sa["primary_density"] <= th.vert_regress_ratio * sb["primary_density"] \
            and sa["secondary_lines"] > sb["secondary_lines"]:
        out.append(UxFinding(
            "information.density-regression",
            f"Primary fields per 100px of entry height fell from {sb['primary_density']:g} to {sa['primary_density']:g}; "
            f"secondary lines per entry rose from {sb['secondary_lines']:g} to {sa['secondary_lines']:g}.",
            path, node=ca.members[0], confidence=0.85, evidence={"mode": "regression", "before": sb, "after": sa},
        ))
    if sa["attention"] >= sb["attention"] + 3 and sa["attention"] >= th.attention_min:
        out.append(UxFinding(
            "information.hierarchy",
            f"Fields competing with the primary one rose from {sb['attention']:g} to {sa['attention']:g} per entry.",
            path, node=ca.members[0], confidence=0.75, evidence={"mode": "regression", "before": sb, "after": sa},
        ))
    return out


# -- entry point -------------------------------------------------------------------------------------------


def analyze_snapshot(snap: Snapshot, *, baseline: Optional[Snapshot] = None, th: Thresholds = Thresholds(),
                     path: Optional[str] = None, graph: Optional[Graph] = None) -> List[UxFinding]:
    """All snapshot rules on ``snap``; plus the regression rules when ``baseline`` (the previous version) is given."""
    path = path or str(snap.meta.get("id", "snapshot"))
    graph = graph or build_graph(snap)
    findings = _list_rules(snap, graph, th, path) + _relation_rules(snap, graph, th, path) + _technical_rules(snap, graph, th, path)
    findings += _type_scale(snap, graph, path)
    if baseline is not None:
        regress = compare_snapshots(baseline, snap, th, path, (build_graph(baseline), graph))
        have = {(f.rule) for f in findings}
        findings += [f for f in regress if f.rule not in have or f.rule == "information.density-regression"]
    if _geometry(snap) != "measured":
        findings = [_estimated(snap, f) for f in findings if f.rule != "visual.alignment-drift"]
    known = set(RULES)
    return [f for f in findings if f.rule in known]


def _estimated(snap: Snapshot, finding: UxFinding) -> UxFinding:
    """Metric verdicts on an estimated layout are less certain; point them at the source line."""
    node = snap.get(finding.node) if finding.node is not None else None
    changes: Dict[str, Any] = {}
    if node is not None and node.loc is not None and not finding.line:
        changes.update(line=node.loc[0], col=node.loc[1], end_line=node.loc[2])
    if RULES[finding.rule].tier >= 2 and finding.rule.startswith(("information.", "layout.vertical", "visual.")):
        changes.update(confidence=round(finding.confidence * 0.85, 3), evidence={**finding.evidence, "geometry": "estimated"})
    return replace(finding, **changes) if changes else finding
