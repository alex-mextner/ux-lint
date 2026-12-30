"""Regions of a module that change what a code fact means: generated code, colour sets, deliberate ignores.

WHAT THIS FILE IS
    ``source_templates`` marks template literals that hold another file's source (project templates,
    code generators): their classes are not this UI's. ``categorical`` marks data literals that use
    three or more hues: a colour per category, which theme tokens cannot express. ``deliberate_ignore``
    says whether a ``catch`` that ignores an error is explained by its comment or only cleans up.

HOW IT'S REACHED
    ``adapters.jsx`` when it emits ``x-classes`` and ``x-catch`` facts.
"""

from __future__ import annotations

import re
from typing import List, Tuple

_GENERATED = re.compile(r"^\s*(?:import\s|export\s|<!DOCTYPE|<html[\s>])|\bexport\s+(?:default\s+)?(?:async\s+)?"
                        r"(?:function|const|class)\b", re.I)
_DATA = re.compile(r"(?:const|let)\s+[A-Za-z_$][\w$]*\s*(?::[^=\n]+)?=\s*([\[{])")
_SWITCH = re.compile(r"\bswitch\s*\([^()]*(?:\([^()]*\))?[^()]*\)\s*\{")
_HUE = re.compile(r"(?<![\w-])(?:bg|text|border|ring|fill|stroke|from|via|to|outline|shadow|decoration|accent|caret|divide)-"
                  r"(red|orange|amber|yellow|lime|green|emerald|teal|cyan|sky|blue|indigo|violet|purple|fuchsia|pink|rose)-\d{2,3}")
_COMMENT = re.compile(r"//([^\n]*)|/\*(.*?)\*/", re.S)
_PERFUNCTORY = frozenset(
    "ignore ignored ignoring noop no op empty silently silent swallow swallowed error errors this it the a an "
    "intentionally intentional deliberately fail fails failed failure failures todo fixme eslint disable next line "
    "block catch do nothing handle handled expected safe to be here ok okay fine just".split())
_CLEANUP = re.compile(r"(?:\s*(?:await\s+)?[\w$.?]+\??\.(?:dispose|close|abort|unsubscribe|disconnect|destroy|stop|kill|"
                      r"terminate|removeEventListener|revokeObjectURL|unmount|cancel|off|remove)\s*\((?:[^()]|\([^()]*\))*\)\s*;?)+\s*")
_SKIP = re.compile(r"[\"'`/]")


def _string_end(text: str, i: int) -> int:
    quote, j, n = text[i], i + 1, len(text)
    while j < n and text[j] != quote:
        if text[j] == "\\":
            j += 1
        elif text[j] == "\n" and quote != "`":
            return i
        j += 1
    return j


def source_templates(text: str) -> List[Tuple[int, int]]:
    """Spans of template literals whose content is the source of another file."""
    spans: List[Tuple[int, int]] = []
    i, n = 0, len(text)
    while i < n:
        m = _SKIP.search(text, i)
        if not m:
            break
        i = m.start()
        if text[i] == "/":
            if text.startswith("//", i):
                j = text.find("\n", i)
                i = n if j < 0 else j
            elif text.startswith("/*", i):
                j = text.find("*/", i + 2)
                i = n if j < 0 else j + 2
            else:
                i += 1
            continue
        j = _string_end(text, i)
        if text[i] == "`" and _GENERATED.search(text[i + 1:j]):
            spans.append((i, j))
        i = j + 1
    return spans


def _close(text: str, i: int) -> int:
    opener = text[i]
    closer = "]" if opener == "[" else "}"
    depth, j, n = 0, i, len(text)
    while j < n:
        c = text[j]
        if c == opener:
            depth += 1
        elif c == closer:
            depth -= 1
            if not depth:
                return j + 1
        elif c in "\"'`":
            j = _string_end(text, j)
        j += 1
    return n


def categorical(text: str) -> List[Tuple[int, int]]:
    """Spans of constant arrays/objects and switches that colour by category (three or more hues)."""
    spans: List[Tuple[int, int]] = []
    for start in [m.start(1) for m in _DATA.finditer(text)] + [m.end() - 1 for m in _SWITCH.finditer(text)]:
        end = _close(text, start)
        if len(set(_HUE.findall(text, start, end))) >= 3:
            spans.append((start, end))
    return spans


def inside(spans: List[Tuple[int, int]], offset: int) -> bool:
    return any(a <= offset < b for a, b in spans)


def _try_body(text: str, catch_at: int) -> str:
    """The statements of the ``try`` block that ``catch`` at ``catch_at`` closes."""
    end = text.rfind("}", 0, catch_at)
    if end < 0:
        return ""
    depth = 0
    for i in range(end, max(-1, end - 2000), -1):
        if text[i] == "}":
            depth += 1
        elif text[i] == "{":
            depth -= 1
            if not depth:
                return text[i + 1:end] if re.search(r"\btry\s*$", text[max(0, i - 12):i]) else ""
    return ""


def deliberate_ignore(text: str, start: int, end: int) -> bool:
    """The catch spanning ``start..end`` explains why it ignores the error, or only guards a cleanup."""
    for line, block in _COMMENT.findall(text[start:end]):
        comment = line or block
        if re.search(r"\b(TODO|FIXME)\b", comment):
            continue
        words = [w for w in re.findall(r"[A-Za-z\u0400-\u04FF']+", comment) if w.lower() not in _PERFUNCTORY]
        if len(words) >= 2:
            return True
    body = _try_body(text, start)
    return bool(body) and bool(_CLEANUP.fullmatch(_COMMENT.sub("", body)))


_OBJECT = re.compile(r"(?:const|let)\s+([A-Za-z_$][\w$]*)\s*(?::[^=\n]+)?=\s*\{")
HOST_THEME = "var(--vscode-"


def host_styles(text: str) -> List[str]:
    """Style objects that paint with the host application's theme (a VS Code webview)."""
    if HOST_THEME not in text:
        return []
    return [m.group(1) for m in _OBJECT.finditer(text) if HOST_THEME in text[m.end() - 1:_close(text, m.end() - 1)]]
