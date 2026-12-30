"""A small TSX/JSX parser: JSX trees, attributes, text, expression containers and component spans.

WHAT THIS FILE IS
    ``parse_tsx(text)`` finds every JSX tree of a .tsx/.jsx module without a JavaScript toolchain
    (stdlib only). It skips strings, template literals, comments and regex literals, starts a JSX parse
    only where an expression may begin (after ``(``, ``=``, ``?``, ``=>``, ``return`` ...) and backs off
    when the ``<`` turns out to be a TypeScript generic. Code inside ``{...}`` is scanned recursively,
    so elements rendered by ``.map`` or ``&&`` are found with that context recorded on them.

HOW IT'S REACHED
    ``adapters.jsx`` builds the UI graph from the result; nothing else imports it.

INVARIANTS
    * Offsets are character offsets into the input; ``Module.position`` turns them into 1-based lines
      and columns.
    * A failed element parse never aborts the module: the scanner advances one character and goes on.
    * Nothing is evaluated: an expression has a value only when it is a literal.
    * The scanner jumps between the characters that can change its state (``" ' ` / < { }``) instead of
      walking every character; the token before a ``<`` or ``/`` is read backwards on demand.
"""

from __future__ import annotations

import bisect
import html
import re
from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Union

_TAG = re.compile(r"[A-Za-z_$][\w$]*(?:[.:\-][A-Za-z_$0-9][\w$\-]*)*")
_ATTR = re.compile(r"[A-Za-z_$][\w$\-:.]*")
_CODE_STOP = re.compile(r"[\"'`/<{}]")
_JSX_STOP = re.compile(r"[<{>}]")
_SPACE = re.compile(r"\s*")
_EXPR_KEYWORDS = frozenset(("return", "yield", "default", "else", "case", "await", "of", "in", "typeof",
                            "delete", "throw", "new", "do", "void"))
_BEFORE_JSX = frozenset("(,=:[!&|?{};>")
_BEFORE_REGEX = frozenset("(,=:[!&|?{};+-*%<>~^")
_REPEAT = re.compile(r"\.(?:map|flatMap)\s*\(|Array\.from\s*\(|Object\.(?:entries|keys|values)\([^)]*\)\s*\.map")
_GUARD = re.compile(r"&&|\|\||\?(?![.?])|\?\?")
_TERNARY = re.compile(r"(?<![?])\?(?![.?])")
_COMMENT = re.compile(r"/\*.*?\*/|//[^\n]*", re.S)
_COMPONENT = re.compile(
    r"^(?:export\s+(?:default\s+)?)?(?:async\s+)?(?:function\s+([A-Z]\w*)|(?:const|let|var)\s+([A-Z]\w*)\b"
    r"|class\s+([A-Z]\w*))", re.M)
_DEFAULT_ANON = re.compile(r"^export\s+default\s+(?:async\s+)?(?:function\s*\(|\()", re.M)


class _Fail(Exception):
    """This ``<`` did not start a JSX element."""


@dataclass
class Attr:
    name: str  # "..." for a spread
    value: Optional[str]  # literal value when the attribute is a literal
    expr: Optional[str]  # expression source for {…} values
    start: int
    end: int
    vstart: int = 0
    vend: int = 0
    elements: List["Element"] = field(default_factory=list)


@dataclass
class Text:
    value: str
    start: int
    end: int


@dataclass
class Expr:
    src: str
    start: int
    end: int
    elements: List["Element"] = field(default_factory=list)


@dataclass
class Element:
    tag: str  # "" for a fragment
    attrs: List[Attr]
    children: List[Union["Element", Text, Expr]]
    start: int
    end: int
    repeated: bool = False  # rendered once per item of a collection
    conditional: bool = False  # rendered only sometimes
    else_branch: bool = False  # the second arm of a ternary
    open_end: int = 0  # offset just past the opening tag

    def attr(self, name: str) -> Optional[Attr]:
        for a in self.attrs:
            if a.name == name:
                return a
        return None


@dataclass
class Module:
    text: str
    roots: List[Element]
    components: List[Tuple[str, int, int]]  # (name, start, end) of top-level components
    line_starts: List[int]

    def position(self, offset: int) -> Tuple[int, int]:
        line = bisect.bisect_right(self.line_starts, offset)
        return line, offset - self.line_starts[line - 1] + 1

    def component_at(self, offset: int) -> str:
        name = ""
        for comp, start, end in self.components:
            if start <= offset < end:
                name = comp
        return name


def literal_value(src: str) -> Optional[str]:
    """The value of an expression that is a plain literal, else None."""
    s = src.strip()
    if len(s) >= 2 and s[0] in "\"'" and s[-1] == s[0] and s[0] not in s[1:-1].replace("\\" + s[0], ""):
        return s[1:-1].replace("\\" + s[0], s[0]).replace("\\n", " ")
    if len(s) >= 2 and s[0] == "`" and s[-1] == "`" and "${" not in s and "`" not in s[1:-1]:
        return s[1:-1]
    if s in ("true", "false", "null", "undefined") or re.fullmatch(r"-?\d+(?:\.\d+)?", s):
        return s
    return None


def jsx_text(chunk: str) -> str:
    """JSX whitespace rules: lines are trimmed and joined, entities decoded."""
    if "\n" not in chunk:
        out = re.sub(r"[ \t\r]+", " ", chunk)
    else:
        lines = [ln.strip() for ln in chunk.split("\n")]
        out = " ".join(ln for ln in lines if ln)
    return html.unescape(out).replace("\xa0", " ") if "&" in out else out


class _Scanner:
    def __init__(self, s: str) -> None:
        self.s = s
        self.n = len(s)
        self.comment_starts: List[int] = []
        self.comment_ends: List[int] = []
        self.budget = 0  # guards against pathological backtracking

    # -- backwards context ---------------------------------------------------------------------
    def _record_comment(self, start: int, end: int) -> None:
        k = bisect.bisect_left(self.comment_starts, start)
        if k < len(self.comment_starts) and self.comment_starts[k] == start:
            return
        self.comment_starts.insert(k, start)
        self.comment_ends.insert(k, end)

    def prev_token(self, p: int) -> str:
        s = self.s
        q = p - 1
        while q >= 0:
            c = s[q]
            if c in " \t\r\n":
                q -= 1
                continue
            k = bisect.bisect_right(self.comment_starts, q) - 1
            if k >= 0 and q < self.comment_ends[k]:
                q = self.comment_starts[k] - 1
                continue
            if c.isalnum() or c in "_$":
                r = q
                while r >= 0 and (s[r].isalnum() or s[r] in "_$"):
                    r -= 1
                return s[r + 1:q + 1]
            return c
        return ""

    # -- skipping ------------------------------------------------------------------------------
    def skip_comment(self, i: int) -> int:
        s = self.s
        nxt = s[i + 1:i + 2]
        if nxt == "/":
            j = s.find("\n", i)
            j = self.n if j < 0 else j
        elif nxt == "*":
            j = s.find("*/", i + 2)
            j = self.n if j < 0 else j + 2
        else:
            return -1
        self._record_comment(i, j)
        return j

    def skip_string(self, i: int) -> int:
        s = self.s
        quote = s[i]
        j = i + 1
        while j < self.n:
            c = s[j]
            if c == "\\":
                j += 2
                continue
            if c == quote:
                return j + 1
            if c == "\n":
                break
            j += 1
        return i + 1  # unterminated on its line: an apostrophe, not a string

    def skip_regex(self, i: int) -> int:
        s = self.s
        j = i + 1
        in_class = False
        while j < self.n:
            c = s[j]
            if c == "\\":
                j += 2
                continue
            if c == "\n":
                break
            if in_class:
                in_class = c != "]"
            elif c == "[":
                in_class = True
            elif c == "/":
                return j + 1
            j += 1
        return i + 1

    def skip_template(self, i: int, found: List[Element]) -> int:
        s = self.s
        j = i + 1
        while j < self.n:
            c = s[j]
            if c == "\\":
                j += 2
                continue
            if c == "`":
                return j + 1
            if c == "$" and s.startswith("${", j):
                j = self.scan_code(j + 2, found, "}") + 1
                continue
            j += 1
        return self.n

    def ws(self, i: int) -> int:
        return _SPACE.match(self.s, i).end()  # type: ignore[union-attr]

    def ws_and_comments(self, i: int) -> int:
        while True:
            i = self.ws(i)
            if self.s.startswith("/", i):
                j = self.skip_comment(i)
                if j >= 0:
                    i = j
                    continue
            return i

    # -- code ----------------------------------------------------------------------------------
    def scan_code(self, i: int, found: List[Element], closer: Optional[str]) -> int:
        """Scan JavaScript from ``i``; collect JSX roots; return the index of the unmatched closer (or n)."""
        s, n = self.s, self.n
        depth = 0
        while True:
            m = _CODE_STOP.search(s, i)
            if m is None:
                return n
            i = m.start()
            c = s[i]
            if c == "/":
                j = self.skip_comment(i)
                if j >= 0:
                    i = j
                    continue
                prev = self.prev_token(i)
                regex = not prev or prev in _EXPR_KEYWORDS or (len(prev) == 1 and prev in _BEFORE_REGEX)
                i = self.skip_regex(i) if regex else i + 1
            elif c in "\"'":
                i = self.skip_string(i)
            elif c == "`":
                i = self.skip_template(i, found)
            elif c == "{":
                depth += 1
                i += 1
            elif c == "}":
                if depth == 0 and closer == "}":
                    return i
                depth -= 1
                i += 1
            else:  # "<"
                nxt = s[i + 1:i + 2]
                if nxt == ">" or nxt.isalpha() or nxt in ("_", "$"):
                    prev = self.prev_token(i)
                    if not prev or prev in _EXPR_KEYWORDS or (len(prev) == 1 and prev in _BEFORE_JSX):
                        try:
                            element, j = self.element(i)
                        except (_Fail, RecursionError):
                            i += 1
                            continue
                        found.append(element)
                        i = j
                        continue
                i += 1

    # -- JSX -----------------------------------------------------------------------------------
    def element(self, i: int) -> Tuple[Element, int]:
        s = self.s
        start = i
        i += 1
        self.budget -= 1
        if self.budget < 0:
            raise _Fail
        attrs: List[Attr] = []
        if s.startswith(">", i):
            tag = ""
            i += 1
        else:
            m = _TAG.match(s, i)
            if m is None:
                raise _Fail
            tag = m.group(0)
            i = self.ws(m.end())
            if s.startswith("<", i):  # <Select<Value> …>
                i = self.ws(self.skip_angle(i))
            attrs, i, closed = self.attributes(i)
            if closed:
                return Element(tag, attrs, [], start, i, open_end=i), i
        open_end = i
        children: List[Union[Element, Text, Expr]] = []
        while True:
            m = _JSX_STOP.search(s, i)
            if m is None:
                raise _Fail
            j = m.start()
            c = s[j]
            if j > i:
                chunk = s[i:j]
                if chunk.strip():
                    children.append(Text(jsx_text(chunk), i, j))
                elif "\n" not in chunk:
                    children.append(Text(" ", i, j))
            if c == "{":
                expr, i = self.container(j)
                if expr is not None:
                    children.append(expr)
                continue
            if c in ">}":
                raise _Fail
            if s.startswith("</", j):
                k = self.ws(j + 2)
                if tag:
                    closing = _TAG.match(s, k)
                    if closing is None or closing.group(0) != tag:
                        raise _Fail
                    k = self.ws(closing.end())
                if not s.startswith(">", k):
                    raise _Fail
                return Element(tag, attrs, children, start, k + 1, open_end=open_end), k + 1
            child, i = self.element(j)
            children.append(child)

    def skip_angle(self, i: int) -> int:
        depth = 0
        for j in range(i, min(self.n, i + 400)):
            c = self.s[j]
            if c == "<":
                depth += 1
            elif c == ">" and self.s[j - 1] != "=":
                depth -= 1
                if depth == 0:
                    return j + 1
        raise _Fail

    def attributes(self, i: int) -> Tuple[List[Attr], int, bool]:
        s = self.s
        attrs: List[Attr] = []
        while True:
            i = self.ws_and_comments(i)
            if i >= self.n:
                raise _Fail
            c = s[i]
            if c == ">":
                return attrs, i + 1, False
            if s.startswith("/>", i):
                return attrs, i + 2, True
            if c == "{":
                found: List[Element] = []
                end = self.scan_code(i + 1, found, "}")
                if end >= self.n:
                    raise _Fail
                inner = _COMMENT.sub("", s[i + 1:end]).strip()
                if inner.startswith("..."):
                    attrs.append(Attr("...", None, inner[3:], i, end + 1, i + 1, end, found))
                elif inner:
                    raise _Fail
                i = end + 1
                continue
            m = _ATTR.match(s, i)
            if m is None:
                raise _Fail
            name, a_start = m.group(0), i
            i = self.ws(m.end())
            if not s.startswith("=", i):
                attrs.append(Attr(name, "true", None, a_start, m.end(), m.end(), m.end()))
                continue
            i = self.ws(i + 1)
            c = s[i:i + 1]
            if c in ("\"", "'"):
                j = s.find(c, i + 1)
                if j < 0:
                    raise _Fail
                raw = s[i + 1:j]
                attrs.append(Attr(name, html.unescape(raw) if "&" in raw else raw, None, a_start, j + 1, i, j + 1))
                i = j + 1
            elif c == "{":
                found = []
                end = self.scan_code(i + 1, found, "}")
                if end >= self.n:
                    raise _Fail
                src = s[i + 1:end].strip()
                self.mark_context(found, i + 1)
                attrs.append(Attr(name, literal_value(src), src, a_start, end + 1, i, end + 1, found))
                i = end + 1
            elif c == "<":
                element, j = self.element(i)
                attrs.append(Attr(name, None, s[i:j], a_start, j, i, j, [element]))
                i = j
            else:
                raise _Fail

    def container(self, i: int) -> Tuple[Optional[Expr], int]:
        found: List[Element] = []
        end = self.scan_code(i + 1, found, "}")
        if end >= self.n:
            raise _Fail
        src = self.s[i + 1:end]
        body = _COMMENT.sub("", src).strip() if ("/*" in src or "//" in src) else src.strip()
        if not body:
            return None, end + 1
        self.mark_context(found, i + 1)
        return Expr(body, i, end + 1, found), end + 1

    def mark_context(self, found: List[Element], expr_start: int) -> None:
        for el in found:
            prefix = self.s[expr_start:el.start]
            if _REPEAT.search(prefix):
                el.repeated = True
            if _GUARD.search(prefix):
                el.conditional = True
                if _TERNARY.search(prefix) and prefix.rstrip().rstrip("(").rstrip().endswith(":"):
                    el.else_branch = True


def parse_tsx(text: str) -> Module:
    scanner = _Scanner(text)
    scanner.budget = 20 * text.count("<") + 2000
    roots: List[Element] = []
    scanner.scan_code(0, roots, None)
    for el in roots:  # elements built outside JSX: `const rows = items.map(x => <Row/>)`
        prefix = text[max(0, el.start - 300):el.start]
        statement = prefix[prefix.rfind(";") + 1:]
        if _REPEAT.search(statement):
            el.repeated = True
        if re.search(r"&&|\?\s*\(?\s*$|:\s*\(?\s*$", statement.rstrip()):
            el.conditional = True
    starts = [0]
    pos = text.find("\n")
    while pos >= 0:
        starts.append(pos + 1)
        pos = text.find("\n", pos + 1)
    found = [(m.group(1) or m.group(2) or m.group(3), m.start()) for m in _COMPONENT.finditer(text)]
    found += [("default", m.start()) for m in _DEFAULT_ANON.finditer(text)]
    found.sort(key=lambda item: item[1])
    components = [(name, start, found[k + 1][1] if k + 1 < len(found) else len(text) + 1)
                  for k, (name, start) in enumerate(found)]
    return Module(text, roots, components, starts)
