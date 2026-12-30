"""What an element means: its kind/role, its accessible name, and the text it shows.

WHAT THIS FILE IS
    Pure functions over a ``Snapshot``: ``kind`` (explicit ARIA role, else the implicit role of the
    native element), ``accessible_name`` (name and how sure we are), ``words`` (the written copy of a
    subtree) and ``is_exact`` (native or design-system element whose internals are known). They are the
    same for every adapter; a browser capture already carries the computed name, which wins.

HOW IT'S REACHED
    ``graph`` (relations) and the rule modules.

INVARIANTS
    * ``unknown`` is returned whenever a part of the content could name the element (a custom
      component, a spread of props, a runtime value without words): rules that report a missing name
      only fire on ``missing``.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

from .snapshot import Node, Snapshot

_INPUT_ROLES = {"checkbox": "checkbox", "radio": "radio", "range": "slider", "number": "spinbutton",
                "search": "searchbox", "button": "button", "submit": "button", "reset": "button", "image": "button",
                "hidden": "", "file": "button", "color": "button"}
_TAG_ROLES = {"button": "button", "summary": "button", "textarea": "textbox", "img": "image", "nav": "navigation",
              "main": "main", "ul": "list", "ol": "list", "li": "listitem", "table": "table", "tr": "row", "td": "cell",
              "th": "columnheader", "form": "form", "dialog": "dialog", "progress": "progressbar", "option": "option",
              "fieldset": "group", "hr": "separator", "header": "banner", "footer": "contentinfo", "aside": "complementary",
              "article": "article", "h1": "heading", "h2": "heading", "h3": "heading", "h4": "heading", "h5": "heading",
              "h6": "heading", "output": "status", "meter": "meter", "tbody": "rowgroup", "thead": "rowgroup"}
NAMED_BY_CONTENT = frozenset(("button", "link", "tab", "menuitem", "menuitemcheckbox", "menuitemradio", "option",
                              "heading", "checkbox", "radio", "switch", "treeitem", "cell", "columnheader", "gridcell",
                              "rowheader", "tooltip"))


def kind(node: Node) -> str:
    if node.role:
        return node.role.split()[0]
    if node.tag == "a":
        return "link" if node.at.get("href") is not None else ""
    if node.tag == "input":
        return _INPUT_ROLES.get(str(node.at.get("type", "text")).lower(), "textbox")
    if node.tag == "select":
        return "listbox" if node.at.get("multiple") is not None else "combobox"
    if node.tag == "svg":
        return "image"
    return _TAG_ROLES.get(node.tag, "")


def is_exact(node: Node) -> bool:
    """A native element or a design-system component whose DOM we know."""
    return "custom" not in node.flags and node.tag != "x-component"


def is_custom_control(node: Node) -> bool:
    """A non-native element pretending to be a control (``<div onClick>``, ``<span role=button>``)."""
    return node.tag in ("div", "span", "li", "p", "section", "article", "td", "tr", "img", "svg", "label", "h1", "h2",
                        "h3", "h4", "h5", "h6", "ul") and is_exact(node)


def hidden_from_at(node: Node) -> bool:
    return str(node.at.get("aria-hidden", "")).strip("{}") == "true"


def subtree_words(snap: Snapshot, i: int) -> Tuple[str, bool]:
    """(literal words, has runtime text) of a subtree as assistive technology reads it."""
    words: List[str] = []
    runtime = False
    skip_until = -1
    node = snap.node(i)
    for part in [node, *snap.descendants(i)]:
        if part.i <= skip_until:
            continue
        if part.i != i and (hidden_from_at(part) or (part.tag == "x-code")):
            skip_until = max((d.i for d in snap.descendants(part.i)), default=part.i)
            continue
        text = part.lit or ("" if "‹" in part.text else part.text)
        if text:
            words.append(text)
        if "‹" in part.text:
            runtime = True
    return " ".join(words).strip(), runtime


class Names:
    """Accessible names over one snapshot (ids and labels indexed once)."""

    def __init__(self, snap: Snapshot) -> None:
        self.snap = snap
        self.ids: Dict[str, int] = {}
        self.label_for: Dict[str, int] = {}
        for node in snap.nodes:
            ident = node.at.get("id")
            if isinstance(ident, str) and ident:
                self.ids.setdefault(ident, node.i)
            if node.tag == "label":
                target = node.at.get("for")
                if isinstance(target, str) and target:
                    self.label_for.setdefault(target, node.i)

    def labels_of(self, node: Node) -> List[int]:
        """Label elements that name a control: browser labels, ``for=id``, or a wrapping ``<label>``."""
        out = list(node.labels)
        ident = node.at.get("id")
        if isinstance(ident, str) and ident in self.label_for:
            out.append(self.label_for[ident])
        for parent in self.snap.ancestors(node.i):
            if parent.tag == "label":
                out.append(parent.i)
                break
        return list(dict.fromkeys(out))

    def name(self, node: Node) -> Tuple[str, str]:
        """(accessible name, "present" | "missing" | "unknown")."""
        if node.name:
            return node.name, "present"
        at = node.at
        by = at.get("aria-labelledby")
        if isinstance(by, str) and by:
            found = [subtree_words(self.snap, self.ids[b])[0] for b in by.split() if b in self.ids]
            return (" ".join(found), "present") if found else ("", "unknown")
        label = at.get("aria-label")
        if label is not None:
            text = str(label)
            if text.startswith("{"):
                return text, "present"
            return (text.strip(), "present") if text.strip() else ("", "missing")
        role = kind(node)
        if node.tag in ("input", "select", "textarea") or role in ("textbox", "combobox", "slider", "spinbutton", "searchbox"):
            labels = self.labels_of(node)
            if labels:
                return " ".join(subtree_words(self.snap, l)[0] for l in labels if self.snap.get(l)), "present"
        if node.tag == "img":
            alt = at.get("alt")
            if alt is None:
                return "", "unknown" if "..." in at else "missing"
            return str(alt), "present"
        if node.tag == "input" and str(at.get("type", "")) in ("submit", "button", "reset"):
            value = at.get("value")
            if value:
                return str(value), "present"
            return ("", "present") if at.get("type") != "button" else ("", "missing")
        if "..." in at or at.get("dangerouslysetinnerhtml") is not None:
            return "", "unknown"
        if role in NAMED_BY_CONTENT or node.tag in ("button", "summary", "a"):
            words, runtime = subtree_words(self.snap, node.i)
            if words:
                return words, "present"
            if runtime:
                return "", "present"
            for part in self.snap.descendants(node.i):
                if hidden_from_at(part):
                    continue
                if part.tag == "img" and part.at.get("alt"):
                    return str(part.at.get("alt")), "present"
                if part.tag == "svg" and (part.at.get("aria-label") or part.at.get("title")):
                    return str(part.at.get("aria-label") or part.at.get("title")), "present"
                if part.tag == "x-component" or ("custom" in part.flags and part.tag != "svg") or "dynamic" in part.flags:
                    return "", "unknown"
                if part.name:
                    return part.name, "present"
            if "dynamic" in node.flags or "custom" in node.flags:
                return "", "unknown"
        title = at.get("title")
        if title:
            return str(title), "present"
        if node.tag in ("input", "textarea") and at.get("placeholder"):
            return str(at.get("placeholder")), "present"
        return "", "missing"
