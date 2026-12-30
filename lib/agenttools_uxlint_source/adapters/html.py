"""HTML, CSS and Vue templates -> UI graph with an estimated layout (stdlib ``html.parser``).

WHAT THIS FILE IS
    Elements, attributes and text from the markup; styles from Tailwind classes, ``<style>`` rules
    with simple selectors and ``style=`` declarations. A Vue single-file component contributes its
    ``<template>``: ``v-for`` repeats an element (8 copies), ``v-if`` marks it conditional,
    ``{{ … }}`` becomes a placeholder, ``@click`` / ``:attr`` become handlers and dynamic values.
    Stylesheets yield ``@apply`` class strings and ``:focus { outline: none }`` rules.

HOW IT'S REACHED
    ``adapters.adapter_for`` for ``.html/.htm/.vue/.css``.

INVARIANTS
    * The cascade is approximate (specificity of tag/class/id, then order); a selector it cannot
      parse is skipped, never applied.
"""

from __future__ import annotations

import re
from html.parser import HTMLParser
from typing import Any, Dict, List, Optional, Tuple

from ..profile import Profile
from ..snapshot import Snapshot
from ..tailwind import Theme, css_color, resolve, rgba_string
from .common import El, build_snapshot
from .jsx import placeholder, style_object

name = "html"
version = 1
_VOID = frozenset(("area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track", "wbr"))
_SKIP = frozenset(("script", "noscript", "template"))
_UA = {"h1": {"fs": 32.0, "fw": 700, "mt": 21.0, "mb": 21.0}, "h2": {"fs": 24.0, "fw": 700, "mt": 20.0, "mb": 20.0},
       "h3": {"fs": 18.7, "fw": 700, "mt": 18.0, "mb": 18.0}, "p": {"mt": 16.0, "mb": 16.0}, "strong": {"fw": 700},
       "b": {"fw": 700}, "body": {"mt": 8.0, "mb": 8.0, "ml": 8.0, "mr": 8.0}, "ul": {"pl": 40.0}, "ol": {"pl": 40.0},
       "button": {"pl": 6.0, "pr": 6.0, "pt": 1.0, "pb": 1.0, "display": "inline-block"}}
_HIDDEN_TAGS = frozenset(("head", "title", "meta", "link", "style"))


def accepts(path: str, head: bytes) -> bool:
    return path.lower().endswith((".html", ".htm", ".vue", ".css"))


def _declarations(body: str, theme: Theme) -> Dict[str, Any]:
    camel: Dict[str, str] = {}
    for decl in body.split(";"):
        prop, sep, value = decl.partition(":")
        if not sep:
            continue
        key = re.sub(r"-([a-z])", lambda m: m.group(1).upper(), prop.strip().lower())
        camel[key] = value.strip().replace("!important", "").strip()
    expr = "{" + ", ".join(f"{k}: '{v}'" for k, v in camel.items()) + "}"
    out = style_object(expr)
    for key in ("col", "bg"):
        if key in out:
            found = css_color(out[key])
            if found is None:
                out.pop(key)
            else:
                out[key] = rgba_string(found)
    if camel.get("outline") in ("none", "0"):
        out["outline_none"] = True
    return out


class _Rules:
    def __init__(self, css: str, theme: Theme) -> None:
        self.rules: List[Tuple[Tuple[int, int], List[Tuple[str, str, str]], Dict[str, Any]]] = []
        css = re.sub(r"/\*.*?\*/", "", css, flags=re.S)
        for order, m in enumerate(re.finditer(r"([^{}@]+)\{([^{}]*)\}", css)):
            for selector in m.group(1).split(","):
                parts = []
                for piece in selector.strip().split():
                    pm = re.fullmatch(r"([a-zA-Z][\w-]*)?((?:\.[\w-]+)*)(#[\w-]+)?", piece)
                    if not pm or not piece:
                        parts = []
                        break
                    parts.append((pm.group(1) or "", pm.group(2), (pm.group(3) or "")[1:]))
                if parts:
                    spec = sum((1 if i else 0) * 100 + c.count(".") * 10 + (1 if t else 0) for t, c, i in parts)
                    self.rules.append(((spec, order), parts, _declarations(m.group(2), theme)))
        self.rules.sort(key=lambda r: r[0])

    def style_for(self, chain: List[Tuple[str, List[str], str]]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for _, parts, decls in self.rules:
            if self._matches(parts, chain):
                out.update(decls)
        return out

    @staticmethod
    def _matches(parts: List[Tuple[str, str, str]], chain: List[Tuple[str, List[str], str]]) -> bool:
        k = len(chain) - 1
        for j in range(len(parts) - 1, -1, -1):
            tag, classes, ident = parts[j]
            wanted = [c for c in classes.split(".") if c]
            while k >= 0:
                t, cs, i = chain[k]
                ok = (not tag or tag == t) and (not ident or ident == i) and all(c in cs for c in wanted)
                k -= 1
                if ok:
                    break
                if j == len(parts) - 1:
                    return False
            else:
                return False
        return True


class _Tree(HTMLParser):
    def __init__(self, vue: bool) -> None:
        super().__init__(convert_charrefs=True)
        self.vue = vue
        self.root = El("x-root")
        self.stack: List[El] = [self.root]
        self.css: List[str] = []
        self.in_style = False

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        if tag == "style":
            self.in_style = True
            return
        line, col = self.getpos()
        at: Dict[str, Any] = {}
        flags: List[str] = []
        repeated = False
        for raw, value in attrs:
            value = "true" if value is None else value
            key = raw
            if self.vue:
                if raw.startswith("@") or raw.startswith("v-on:"):
                    key, value = "on:" + raw.lstrip("@").replace("v-on:", "").split(".")[0], "{" + value + "}"
                elif raw.startswith(":") or raw.startswith("v-bind:"):
                    key, value = raw.lstrip(":").replace("v-bind:", ""), "{" + value + "}"
                elif raw == "v-for":
                    repeated = True
                    continue
                elif raw in ("v-if", "v-else-if", "v-show"):
                    flags.append("conditional")
                    continue
                elif raw == "v-else":
                    flags.append("conditional")
                    continue
            elif raw.startswith("on"):
                key, value = "on:" + raw[2:], "{" + value + "}"
            at[key] = value
        el = El(tag, attrs=at, cls=str(at.get("class", "")), loc=(line, col + 1, line), flags=flags)
        if repeated:
            el.flags.append("repeated")
        self.stack[-1].children.append(el)
        if tag not in _VOID:
            self.stack.append(el)

    def handle_startendtag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        self.handle_starttag(tag, attrs)
        if tag not in _VOID:
            self.handle_endtag(tag)

    def handle_endtag(self, tag: str) -> None:
        if tag == "style":
            self.in_style = False
            return
        for k in range(len(self.stack) - 1, 0, -1):
            if self.stack[k].tag == tag:
                del self.stack[k:]
                return

    def handle_data(self, data: str) -> None:
        if self.in_style:
            self.css.append(data)
            return
        parent = self.stack[-1]
        if parent.tag in _SKIP:
            return
        words = " ".join(data.split())
        if not words:
            return
        literal = words
        if self.vue and "{{" in words:
            literal = re.sub(r"\{\{.*?\}\}", " ", words).strip()
            words = re.sub(r"\{\{\s*(.*?)\s*\}\}", lambda m: placeholder(m.group(1), 0), words)
            parent.flags.append("dynamic")
        parent.text = f"{parent.text} {words}".strip()
        parent.lit = f"{parent.lit} {literal}".strip()


def _expand(el: El) -> List[El]:
    """``v-for`` elements become 8 copies so list rules see a list."""
    el.children = [c for child in el.children for c in _expand(child)]
    if "repeated" not in el.flags:
        return [el]
    copies = []
    for k in range(8):
        copy = El(el.tag, attrs=dict(el.attrs), style=dict(el.style), cls=el.cls, loc=el.loc, flags=list(el.flags),
                  text=el.text.replace("‹", f"‹{k}"), lit=el.lit, children=el.children, replaced=el.replaced,
                  states=el.states)
        copies.append(copy)
    return copies


def _style(el: El, rules: _Rules, chain: List[Tuple[str, List[str], str]], theme: Theme) -> None:
    if el.tag in _SKIP or el.tag in _HIDDEN_TAGS:
        el.hidden = True
    here = chain + [(el.tag, el.cls.split(), str(el.attrs.get("id", "")))]
    style: Dict[str, Any] = dict(_UA.get(el.tag, {}))
    style.update(rules.style_for(here))
    resolved = resolve(el.cls, theme)
    style.update(resolved.style)
    el.states = dict(resolved.states)
    inline = el.attrs.get("style")
    if isinstance(inline, str) and not inline.startswith("{"):
        style.update(_declarations(inline, theme))
    if "hidden" in el.attrs:
        style["display"] = "none"
    el.style = style
    if el.tag == "img":
        el.replaced = (float(el.attrs.get("width", 40) or 40), float(el.attrs.get("height", 40) or 40)) \
            if str(el.attrs.get("width", "40")).isdigit() else (40.0, 40.0)
    elif el.tag == "input" and el.attrs.get("type") != "hidden":
        el.replaced = (13.0, 13.0) if el.attrs.get("type") in ("checkbox", "radio") else (170.0, 21.0)
    elif el.tag == "svg":
        el.replaced = (16.0, 16.0)
        el.children = []
    for child in el.children:
        _style(child, rules, here, theme)


def _css_findings(text: str) -> List[El]:
    out: List[El] = []
    for m in re.finditer(r"@apply\s+([^;{}]+)", text):
        line = text.count("\n", 0, m.start()) + 1
        out.append(El("x-classes", cls=m.group(1).strip(), loc=(line, 1, line)))
    for m in re.finditer(r"([^{};]*:focus(?!-within)[^{};]*)\{([^{}]*)\}", text):
        body = m.group(2)
        if re.search(r"outline\s*:\s*(none|0)\b", body) and not re.search(r"box-shadow|border(-color)?\s*:|background|outline-offset|text-decoration", body):
            line = text.count("\n", 0, m.start(2)) + 1
            out.append(El("button", cls="outline-none", comp="css", loc=(line, 1, line), hidden=True,
                          attrs={"css-selector": " ".join(m.group(1).split())[:80]}))
    return out


def parse(path: str, data: bytes, profile: Profile) -> List[Snapshot]:
    text = data.decode("utf-8", "replace")
    theme = profile.theme()
    if path.lower().endswith(".css"):
        roots = [El("x-code", children=_css_findings(text), hidden=True)]
        snap = build_snapshot(roots, meta={"id": path, "path": path, "source": "html"}, profile=profile, default_fs=16.0)
        return [snap]
    vue = path.lower().endswith(".vue")
    markup = text
    offset = 0
    css: List[str] = []
    if vue:
        template = re.search(r"<template[^>]*>(.*)</template>", text, re.S)
        markup = template.group(1) if template else ""
        offset = text[:template.start(1)].count("\n") if template else 0
        css = re.findall(r"<style[^>]*>(.*?)</style>", text, re.S)
    tree = _Tree(vue)
    tree.feed(markup)
    tree.close()
    rules = _Rules("\n".join(tree.css + css), theme)
    for child in tree.root.children:
        _style(child, rules, [], theme)
    roots = [c for child in tree.root.children for c in _expand(child)]
    if offset:
        stack = list(roots)
        while stack:
            el = stack.pop()
            if el.loc and el.loc[0] <= offset + 100000:
                el.loc = (el.loc[0] + offset, el.loc[1], el.loc[2] + offset)
            stack.extend(el.children)
    snap = build_snapshot(roots, meta={"id": path, "path": path, "source": "html"}, profile=profile,
                          default_fs=profile.base_font)
    return [snap]
