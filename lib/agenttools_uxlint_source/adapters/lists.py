"""Which collection a ``.map`` reads, and whether the module itself shows that it can be empty.

WHAT THIS FILE IS
    ``receiver`` walks back from a ``.map(`` call over its member/call chain (``a?.b.filter(..)``,
    ``(a ?? [])``, ``Object.entries(a)``); ``Lists`` collects how a module declares its collections and
    answers ``evidence``: why this list can be empty (filtered, optional, from state, a hook or a prop,
    a result set). A list with no such evidence is never reported as missing an empty state.

HOW IT'S REACHED
    ``adapters.jsx`` annotates every mapped element with ``map-source`` and ``map-evidence``.

INVARIANTS
    * Evidence must come from the module's own code. A member of a record (``tour.docs``) is not
      evidence just because the record is state or a prop.
"""

from __future__ import annotations

import re
from typing import List, Sequence, Set, Tuple

_IDENT_END = re.compile(r"([A-Za-z_$][\w$]*)\s*$")
_DOT_END = re.compile(r"\??\.\s*$")
_CHAIN = re.compile(r"\s*([A-Za-z_$][\w$]*(?:\??\.[A-Za-z_$][\w$]*)*)")
# State is evidence only when it starts empty: ``useState(LIBS.map(..))`` starts full.
_STATE = re.compile(r"\[\s*([A-Za-z_$][\w$]*)\s*(?:,\s*[\w$]*\s*)?\]\s*=\s*(?:React\.)?useState\b(?:<[^()]*>)?"
                    r"\(\s*(?:\[\s*\]|null|undefined|''|\"\"|)\s*\)")
_HOOK_OBJ = re.compile(r"(?:const|let)\s*\{([^{}]*)\}\s*=\s*use[A-Z]\w*\s*[(<]")
_HOOK_ONE = re.compile(r"(?:const|let)\s+([A-Za-z_$][\w$]*)\s*=\s*use[A-Z]\w*\s*[(<]")
_PARAMS = re.compile(r"(?:function\s+[A-Z]\w*\s*(?:<[^()]*>)?|(?:const|let)\s+[A-Z]\w*[^=]*=\s*(?:\w+\()?)"
                     r"\s*\(\s*\{([^{}]*)\}")
_FILTERED = re.compile(r"(?:const|let)\s+([A-Za-z_$][\w$]*)\s*(?::[^=\n]+)?=\s*(?:useMemo\s*\(\s*\(\)\s*=>[^;]{0,200}?|[^;=]{0,160}?)"
                       r"\.filter\s*\(", re.S)
# ``const rows = query.data ?? []``: the code says the collection can be absent, so it can be empty.
_DEFAULTED = re.compile(r"(?:const|let)\s+([A-Za-z_$][\w$]*)\s*(?::[^=\n]+)?=\s*[^;]{0,200}?(?:\?\?|\|\|)\s*\[\s*\]", re.S)
_ELEMENT = re.compile(r"([A-Za-z_$][\w$]*(?:\??\.[A-Za-z_$][\w$]*)*)(?:\?\.)?\[\s*(?:\d+|[A-Za-z_$][\w$.]*(?:\s*[-+%]\s*[\w$.]+)?)\s*\]")
_RESULTS = re.compile(r"result|match|filtered|found|search", re.I)
_FETCHED = re.compile(r"^(data|response|result|payload)$")


def _match_back(text: str, close: int, opener: str, closer: str) -> int:
    depth = 0
    for i in range(close, max(-1, close - 600), -1):
        c = text[i]
        if c == closer:
            depth += 1
        elif c == opener:
            depth -= 1
            if not depth:
                return i
    return -1


def _ident_before(text: str, end: int) -> Tuple[str, int]:
    """The identifier that ends at ``end`` (spaces allowed) and where it starts; ("", end) if none."""
    lo = max(0, end - 80)
    m = _IDENT_END.search(text, lo, end)
    return (m.group(1), m.start(1)) if m else ("", end)


def _dot_before(text: str, end: int) -> Tuple[bool, int, bool]:
    """(a ``.``/``?.`` precedes ``end``, where it starts, it is optional)."""
    m = _DOT_END.search(text, max(0, end - 6), end)
    return (True, m.start(), m.group(0).startswith("?")) if m else (False, end, False)


def receiver(text: str, dot: int) -> Tuple[str, Tuple[str, ...], Set[str]]:
    """(collection chain, methods applied to it before ``.map``, flags) for the call whose dot is ``dot``."""
    parts: List[str] = []
    ops: List[str] = []
    flags: Set[str] = set()
    if text.startswith("?", dot):
        flags.add("optional")
    end = dot
    while end > 0:
        while end > 0 and text[end - 1] in " \t\r\n":
            end -= 1
        if not end:
            break
        c = text[end - 1]
        if c == ")":
            start = _match_back(text, end - 1, "(", ")")
            if start < 0:
                break
            method, at = _ident_before(text, start)
            if method:
                has_dot, before, optional = _dot_before(text, at)
                if not has_dot:
                    parts.insert(0, method + "()")
                    break
                owner, owner_at = _ident_before(text, before)
                if (owner == "Object" and method in ("keys", "values", "entries")) or (owner == "Array" and method == "from"):
                    argument = text[start + 1:end - 1]
                    m = _CHAIN.match(argument)
                    if not m:
                        flags.add("literal")
                        break
                    parts = m.group(1).replace("?.", ".").split(".") + parts
                    if "?." in m.group(1) or re.search(r"\?\?|\|\|", argument):
                        flags.add("optional")
                    break
                ops.append(method)
                if optional:
                    flags.add("optional")
                end = before
                continue
            inner = text[start + 1:end - 1]
            m = re.match(r"\s*([A-Za-z_$][\w$.?]*)\s*(?:\?\?|\|\|)", inner)
            if m:
                flags.add("optional")
                parts = m.group(1).replace("?.", ".").split(".") + parts
            break
        if c == "]":
            start = _match_back(text, end - 1, "[", "]")
            if start < 0:
                break
            if start and (text[start - 1].isalnum() or text[start - 1] in "_$)]"):
                parts.insert(0, "[]")
                end = start
                continue
            inner = text[start + 1:end - 1].strip()
            m = _CHAIN.match(inner[3:]) if inner.startswith("...") else None
            if m:
                parts = m.group(1).replace("?.", ".").split(".") + parts
            else:
                flags.add("literal")
            break
        name, at = _ident_before(text, end)
        if not name:
            break
        parts.insert(0, name)
        has_dot, before, optional = _dot_before(text, at)
        if not has_dot:
            break
        if optional:
            flags.add("optional")
        end = before
    return ".".join(parts).replace(".[]", "[]"), tuple(reversed(ops)), flags


class Lists:
    """How one module declares its collections."""

    def __init__(self, text: str) -> None:
        self.state: Set[str] = set(_STATE.findall(text))
        self.hooks: Set[str] = set(_HOOK_ONE.findall(text))
        for group in _HOOK_OBJ.findall(text):
            self.hooks |= _names(group)
        self.props: Set[str] = set()
        for group in _PARAMS.findall(text):
            self.props |= _names(group)
        self.filtered: Set[str] = set(_FILTERED.findall(text))
        self.defaulted: Set[str] = set(_DEFAULTED.findall(text))
        self.indexed: Set[str] = {m.replace("?.", ".") for m in _ELEMENT.findall(text)}

    def evidence(self, chain: str, ops: Sequence[str], flags: Set[str]) -> str:
        """Why the collection can be empty, or "" when nothing in the module says it can."""
        if not chain or "literal" in flags or chain in self.indexed:
            return ""
        if "filter" in ops or chain in self.filtered:
            return "filtered"
        if "optional" in flags or chain in self.defaulted:
            return "optional"
        root, _, rest = chain.partition(".")
        if not rest:
            for kind, names in (("state", self.state), ("hook", self.hooks), ("prop", self.props)):
                if root in names:
                    return kind
        if _RESULTS.search(chain.rsplit(".", 1)[-1]):
            return "results"
        if rest and _FETCHED.match(root):
            return "fetched"
        return ""


def _names(group: str) -> Set[str]:
    """Local names bound by a destructuring pattern (``a, b: c, d = 1, ...rest``)."""
    out: Set[str] = set()
    for part in group.split(","):
        part = part.split("=")[0].strip()
        if ":" in part:
            part = part.split(":", 1)[1].strip()
        if re.fullmatch(r"[A-Za-z_$][\w$]*", part):
            out.add(part)
    return out
