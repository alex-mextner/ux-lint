"""Hand-written behaviour, copy, design-system, cognitive and product rules over the UI graph.

WHAT THIS FILE IS
    The rules a table row cannot express: they need relations (action -> object, error -> field),
    class semantics (hover-only reveal, focus replacement, raw colours), the code facts an adapter
    records (key handlers, swallowed errors, messages) or counts over a container. One function per
    principle family; every rule reads only the graph, never the file.

HOW IT'S REACHED
    ``engine_graph`` calls ``run(ctx)``.

INVARIANTS
    * A rule judges written words from ``lit`` (runtime values never count as copy).
    * Anything that depends on a component's internals skips ``custom`` components.
    * Autofixes are offered only where the change cannot alter behaviour (identical CSS, an added
      rel, the ellipsis character).
"""

from __future__ import annotations

import json
import re
from dataclasses import replace
from functools import lru_cache
from typing import Any, Dict, Iterable, List, Set, Tuple

from .context import Ctx
from .meaning import hidden_from_at, is_exact, kind, subtree_words
from .rules import DATA_DIR, UxFinding
from .snapshot import Node
from .tailwind import split_variants

_PALETTE = r"(?:slate|gray|zinc|neutral|stone|red|orange|amber|yellow|lime|green|emerald|teal|cyan|sky|blue|indigo|violet|purple|fuchsia|pink|rose)-\d{2,3}"
_COLOR_PREFIX = r"(?:bg|text|border|border-[trblxy]|ring|fill|stroke|from|via|to|outline|shadow|decoration|accent|caret|divide|ring-offset)"
_RAW_CLASS = re.compile(rf"^{_COLOR_PREFIX}-\[(?:#[0-9a-fA-F]{{3,8}}|rgba?\(|hsla?\(|oklch\()")
_PALETTE_CLASS = re.compile(rf"^{_COLOR_PREFIX}-(?:{_PALETTE}|white|black)(?:/\d+)?$")
# A colour literal, not a JS call: ``hsl(value)`` is code, ``hsl(210 10% 20%)`` is a colour.
_COLOR_LITERAL = (r"#[0-9a-fA-F]{3,8}\b|(?:rgb|hsl)a?\(\s*[\d.]+(?:deg)?%?(?:\s*[, ]\s*[\d.]+%?){2}"
                  r"(?:\s*[,/]\s*[\d.]+%?)?\s*\)")
_RAW_STYLE = re.compile(r"(?<![\w-])(color|background|background-?[cC]olor|border-?[cC]olor|fill|stroke|outline-?[cC]olor|box-?[sS]hadow)"
                        r"\s*:\s*['\"`]?(?:[\d.a-z-]+\s+){0,5}(" + _COLOR_LITERAL + ")")
_STYLE_Z = re.compile(r"(?<![\w-])(?:zIndex|z-index)\s*:\s*['\"]?(\d{3,})")
# Files that define tokens (raw values belong there); a component named token-picker.tsx is not one.
_TOKEN_FILE = re.compile(r"(^|/)(global\.css|globals\.css|tailwind\.config\.[a-z]+)$|(^|/)(tokens|theme)/[^/]*\.(?:ts|js|css|json)$"
                         r"|(^|/)(theme|tokens?|colou?rs?|palette|color-utils)[\w.-]*\.(?:ts|js|mjs|cjs|css|scss|json)$", re.I)
_DS_DIR = re.compile(r"(^|/)components/ui/|(^|/)ui-kit/|(^|/)design-system/")
_SEMANTIC_CLASS = re.compile(rf"^{_COLOR_PREFIX}-(?:foreground|muted-foreground|background|muted|card|border|input|popover|accent|primary|"
                             r"secondary|destructive)(?:-foreground)?(?:/\d+)?$")
_NEUTRAL_CLASS = re.compile(rf"^{_COLOR_PREFIX}-(?:gray|slate|zinc|neutral|stone)-\d{{2,3}}")
_NAMED_WIDTH = re.compile(r"^(?:max-)?w-([a-z][\w-]*)$")
_SCALE_WIDTH = re.compile(r"^(?:full|auto|screen(?:-\w+)?|min|max|fit|none|px|prose|xs|sm|md|lg|xl|[2-7]xl|svw|lvw|dvw)$")
_FIELDS = ("input", "select", "textarea")
_SPACING = re.compile(r"^(-?)(p[xytrblse]?|m[xytrblse]?|gap(?:-[xy])?|space-[xy]|top|right|bottom|left|inset(?:-[xy])?)-\[(\d*\.?\d+)(px|rem)\]$")
_SCALE = (0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60, 64, 72, 80, 96)
_RADIUS_EXACT = {"rounded-[2px]": "rounded-sm", "rounded-[4px]": "rounded", "rounded-[9999px]": "rounded-full"}
_Z_EXACT = {"z-[0]": "z-0", "z-[10]": "z-10", "z-[20]": "z-20", "z-[30]": "z-30", "z-[40]": "z-40", "z-[50]": "z-50"}
_FOCUS_OK = re.compile(r"(?:focus(?:-visible)?|group-focus(?:-visible)?|focus-within):(?:ring|outline(?!-none)|border|shadow|bg|underline)|(?<![\w-])ring-(?!offset-0|0\b)|data-\[(?:state|selected|highlighted|active)")
_INTERACTIVE_COMP = re.compile(r"(Button|Input|Textarea|Select|Trigger|Link|Toggle|Switch|Checkbox)$")
_DESTRUCTIVE = re.compile(r"^\s*(delete|remove|discard|destroy|erase|reset|clear all|revoke|uninstall|drop|wipe|удалить|сбросить|очистить)\b", re.I)
_PLURAL_NOUNS = (r"items?|files?|results?|tokens?|errors?|warnings?|changes?|comments?|users?|elements?|rows?|matches?|"
                 r"projects?|components?|messages?|steps?|fields?|selected items?|occurrences?|usages?")
_PLURAL = re.compile(rf"‹(?!i18n)[^›]*›\s+({_PLURAL_NOUNS})\b", re.I)
_CAPS = re.compile(r"^[A-ZА-Я0-9][A-ZА-Я0-9 '&/\-]{7,}[A-ZА-Я0-9!?.]$")
_MOD_KEYS = re.compile(r"⌘|⌥|\bCmd\s?\+|\bCtrl\s?\+|\bCommand\s?\+|\bOption\s?\+|\bWin\s?\+|\bAlt\s?\+")


@lru_cache(maxsize=1)
def phrases() -> Dict[str, Any]:
    return json.loads((DATA_DIR / "tables" / "wording.json").read_text(encoding="utf-8"))


def _classes(node: Node, *, states: bool = False) -> List[str]:
    out = node.cls.split() + list(node.states.get("conditional", ()))
    if states:
        for variant, utils in node.states.items():
            if variant != "conditional":
                out += [f"{variant}:{u}" for u in utils]
    return out


def _utils(node: Node) -> List[str]:
    return [split_variants(c)[1].lstrip("!") for c in _classes(node)] + [u for v, us in node.states.items() if v != "conditional" for u in us]


def _code_nodes(ctx: Ctx, tag: str) -> Iterable[Node]:
    return (n for n in ctx.snap.nodes if n.tag == tag)


def _shown(node: Node) -> bool:
    return "hidden" not in node.flags


def _ancestor_comps(ctx: Ctx, node: Node) -> Set[str]:
    return {a.comp for a in ctx.snap.ancestors(node.i) if a.comp}


# -- names and keyboard -------------------------------------------------------------------------------


def names(ctx: Ctx) -> List[UxFinding]:
    out: List[UxFinding] = []
    for node in ctx.snap.nodes:
        if node.tag.startswith("x-") or not is_exact(node) or "..." in node.at or hidden_from_at(node):
            continue
        role = kind(node)
        if node.tag == "button" or (node.tag == "input" and node.at.get("type") == "button"):
            if ctx.names.name(node)[1] == "missing":
                out.append(ctx.finding("a11y.icon-button-name", node, "A button with only an icon (or nothing) has no accessible name.",
                                       confidence=0.85, fix="Add aria-label naming the action and its object.",
                                       evidence={"check": "aria.name:button"}))
        elif role in ("link", "tab", "menuitem", "switch", "checkbox", "radio", "option", "slider", "combobox", "image") \
                and (node.tag == "a" or node.role) and node.tag != "input":
            if role == "image" and node.tag == "svg":
                continue
            if ctx.names.name(node)[1] == "missing":
                out.append(ctx.finding("a11y.control-name", node, f"A {role} has no accessible name.",
                                       evidence={"check": f"aria.name:{role}"}, fix="Add visible text or aria-label."))
    return out


def keyboard_access(ctx: Ctx) -> List[UxFinding]:
    out: List[UxFinding] = []
    for node in ctx.snap.nodes:
        if node.tag in ("div", "span", "li", "p", "section", "article") and "on:click" in node.at and not node.role \
                and "a11y-suppressed" not in node.flags and is_exact(node):
            handler = str(node.at.get("on:click", ""))
            if re.search(r"=>\s*\w+\.stopPropagation\(\)\s*\}?$", handler):
                continue
            if any(k in node.at for k in ("tabindex", "on:keydown", "on:keyup", "aria-hidden", "...")):
                continue
            out.append(ctx.finding("a11y.click-non-interactive", node, f"<{node.tag}> has onClick but no role, tabIndex or keyboard handler.",
                                   confidence=0.7, fix="Use <button type=\"button\">, or add role, tabIndex and key handling.",
                                   evidence={"check": "keyboard:click-non-interactive"}))
        classes = _classes(node, states=True)
        if any(split_variants(c)[1] in ("outline-none", "outline-hidden") for c in classes) and "a11y-suppressed" not in node.flags:
            interactive = node.tag in ("button", "a", "input", "textarea", "select", "summary") or bool(_INTERACTIVE_COMP.search(node.comp))
            if interactive and not _FOCUS_OK.search(" ".join(classes)) and "tabindex" != "-1":
                out.append(ctx.finding("a11y.focus-ring-removed", node, "outline-none without a focus ring/outline/border replacement.",
                                       confidence=0.75, fix="Add focus-visible:ring-2 focus-visible:ring-ring (or a border change).",
                                       evidence={"check": "focus:outline-none"}))
    return out


def key_handlers(ctx: Ctx) -> List[UxFinding]:
    out: List[UxFinding] = []
    for node in _code_nodes(ctx, "x-keys"):
        keys = [k for k in str(node.at.get("keys", "")).split(",") if k]
        is_global = node.at.get("global") == "true"
        guard = node.at.get("input-guard") == "true"
        if "Delete" in keys and "Backspace" not in keys:
            out.append(ctx.finding("interaction.delete-without-backspace", node, "Delete is handled but Backspace is not: Mac keyboards have no Delete key.",
                                   severity="warn" if is_global else "info", confidence=0.75 if is_global else 0.55,
                                   fix="Handle Backspace together with Delete (guarded against text fields).",
                                   evidence={"check": "keyboard:delete-backspace", "keys": keys}))
        risky = [k for k in keys if k in ("Delete", "Backspace", "Enter", " ", "Space") or (len(k) == 1 and k.isalpha()) or k.startswith("Arrow")]
        if is_global and not guard and risky:
            out.append(ctx.finding("interaction.global-key-steals-input", node,
                                   f"A window-level key handler acts on {', '.join(risky[:3])} without checking that the user is not typing.",
                                   severity="warn" if node.at.get("prevent") == "true" else "info", confidence=0.65,
                                   fix="Return early when event.target is an input, textarea or contenteditable.",
                                   evidence={"check": "keyboard:global-input-guard", "keys": keys}))
        letters = [k[-1].lower() if re.fullmatch(r"Key[A-Z]", k) else k for k in keys
                   if (len(k) == 1 and k.isalpha()) or re.fullmatch(r"Key[A-Z]", k)]
        if letters and node.at.get("prevent") == "true" and node.at.get("modifiers") == "false":
            out.append(ctx.finding("interaction.shortcut-modifiers", node,
                                   f"The shortcut on \"{letters[0]}\" ignores modifier keys, so it also swallows Ctrl/Cmd+{letters[0].upper()}.",
                                   fix="Skip the event when metaKey, ctrlKey or altKey is pressed.",
                                   evidence={"check": "keyboard:modifiers", "keys": letters}))
    return out


# -- states, feedback, recovery ----------------------------------------------------------------------


def hover_only(ctx: Ctx) -> List[UxFinding]:
    out: List[UxFinding] = []
    for node in ctx.snap.nodes:
        classes = _classes(node)
        if not (set(classes) & {"opacity-0", "invisible", "hidden", "w-0"}):
            continue
        variants = [split_variants(c)[0] + [split_variants(c)[1]] for c in _classes(node, states=True)]
        reveals = [v for v in variants if v[-1] in ("opacity-100", "visible", "block", "flex", "inline-flex", "w-auto")
                   and any(p.endswith("hover") or p == "group-hover" or p.startswith("group-hover/") for p in v[:-1])]
        if not reveals:
            continue
        if any(any("focus" in p for p in v[:-1]) for v in variants):
            continue
        subtree = [node, *ctx.snap.descendants(node.i)]
        if not any(n.tag in ("button", "a", "input", "select") or n.role in ("button", "menuitem") or "on:click" in n.at for n in subtree):
            continue
        if ctx.profile.choice("hover_reveal", "focus-visible") == "allowed":
            continue
        out.append(ctx.finding("interaction.hover-only", node, "Controls appear only on hover: keyboard and touch users cannot find them.",
                               fix="Also reveal on focus-within / focus-visible.", evidence={"check": "state:hover-only"}))
    return out


_PENDING = re.compile(r"disabled|loading|pending|busy|isSaving|submitting", re.I)


def _positioned(node: Node) -> bool:
    """An overlay marker (pin, sticker): it sits over other content, so no items is simply no markers."""
    return bool({"absolute", "fixed"} & set(_utils(node))) or node.st.get("pos") in ("absolute", "fixed")


def pending_states(ctx: Ctx) -> List[UxFinding]:
    out: List[UxFinding] = []
    async_names = set(ctx.facts.get("async_functions", ()))
    literal_arrays = set(ctx.facts.get("literal_arrays", ()))
    lengths = set(ctx.facts.get("length_checks", ()))
    seen_sources: Set[str] = set()
    for node in ctx.snap.nodes:
        if "on:click" in node.at and (node.tag == "button" or node.comp.endswith("Button")):
            handler = str(node.at["on:click"]).strip("{}")
            name = re.match(r"^\s*(?:\(\)\s*=>\s*)?(?:void\s+)?([A-Za-z_$][\w$]*)", handler)
            is_async = "await " in handler or handler.lstrip().startswith("async") or bool(name and name.group(1) in async_names)
            if is_async and not any(_PENDING.search(f"{k}={v}") for k, v in node.at.items() if k != "on:click") \
                    and "..." not in node.at:
                out.append(ctx.finding("interaction.async-no-pending", node, "An async action has no pending or disabled state: it can be fired twice.",
                                       severity="info", confidence=0.6, fix="Disable the button and show progress while it runs.",
                                       evidence={"check": "state:async-pending"}))
        source = node.at.get("map-source")
        if isinstance(source, str) and source and source not in seen_sources:
            seen_sources.add(source)
            last = source.rsplit(".", 1)[-1]
            if not node.at.get("map-evidence") or last.isupper() or source in literal_arrays or last in lengths \
                    or ctx.facts.get("empty_component") or _positioned(node) \
                    or any(a.tag == "datalist" for a in ctx.snap.ancestors(node.i)):
                continue  # an empty suggestion list leaves its input fully usable
            out.append(ctx.finding("interaction.list-empty-state", node, f"The list \"{source}\" is rendered with no check for an empty result.",
                                   severity="info", confidence=0.55, fix="Show an empty state with the next step when the list is empty.",
                                   evidence={"check": "state:list-empty", "source": source}))
    return out


def errors(ctx: Ctx) -> List[UxFinding]:
    out: List[UxFinding] = []
    for node in _code_nodes(ctx, "x-catch"):
        if "benign" in node.flags:
            continue
        empty = not node.at.get("body")
        out.append(ctx.finding("feedback.swallowed-error", node,
                               "A failure is swallowed: the user sees nothing and cannot retry." if empty
                               else "A failure is only logged to the console: the user sees nothing and cannot retry.",
                               severity="info" if empty else "warn", confidence=0.55 if empty else 0.7,
                               fix="Show what failed and offer the next step.", evidence={"check": "feedback:swallowed"}))
    for node in ctx.snap.nodes:
        errorish = node.role == "alert" or any(c.startswith(("text-destructive", "text-red-", "text-error")) for c in node.cls.split())
        if not errorish or not node.text or node.tag.startswith("x-") or node.tag == "button":
            continue
        announced = node.role in ("alert", "status") or "aria-live" in node.at or any(
            a.role in ("alert", "status") or "aria-live" in a.at for a in ctx.snap.ancestors(node.i))
        dynamic = "conditional" in node.flags or "collapsed" in node.flags or "else-branch" in node.flags or "alt-state" in node.flags
        if not announced and dynamic and ("‹" in node.text or re.match(r"(?i)^(error|failed|could not)", node.text)):
            out.append(ctx.finding("feedback.error-not-announced", node, "An error appears without role=\"alert\" or aria-live: screen readers stay silent.",
                                   severity="info", confidence=0.6, fix="Add role=\"alert\" to the error container.",
                                   evidence={"check": "feedback:announce"}))
    for rel in ctx.graph.relations:
        if rel.kind != "error_of" or rel.basis != "inferred":
            continue
        field, error = ctx.snap.node(rel.dst), ctx.snap.node(rel.src)
        if field.tag in ("input", "textarea", "select") and "aria-describedby" not in field.at and "aria-errormessage" not in field.at \
                and "..." not in field.at:
            out.append(ctx.finding("a11y.error-not-associated", field, "The error text next to this field is not linked with aria-describedby.",
                                   confidence=0.55, fix="Set aria-invalid and aria-describedby on the field.",
                                   evidence={"check": "relation:error-field", "error_line": error.loc[0] if error.loc else 0}))
    fixes = {rel.dst for rel in ctx.graph.relations if rel.kind == "fix_of"}
    fields = {rel.src for rel in ctx.graph.relations if rel.kind == "error_of"}
    for node in ctx.snap.nodes:
        if "alt-state" not in node.flags or node.i in fixes or node.i in fields or not node.text:
            continue
        if not re.match(r"(?i)^(error|failed|could not|unable|something went wrong)", node.text):
            continue
        root = node
        for a in ctx.snap.ancestors(node.i):
            if "alt-state" in a.flags:
                root = a
        if any(d.tag in ("button", "a") or "on:click" in d.at for d in [root, *ctx.snap.descendants(root.i)]):
            continue
        out.append(ctx.finding("error.no-next-step", node, "An error screen offers no way forward (retry, settings, support).",
                               confidence=0.55, fix="Add a retry or the action that fixes it.", evidence={"check": "relation:error-fix"}))
    return out


def actions(ctx: Ctx) -> List[UxFinding]:
    out: List[UxFinding] = []
    confirm, undo = bool(ctx.facts.get("confirm")), bool(ctx.facts.get("undo"))
    policy = ctx.profile.choice("confirm_destructive", "either")
    satisfied = undo if policy == "undo" else confirm if policy == "confirm" else confirm or undo
    repeated_names: Dict[Tuple[str, str], List[Node]] = {}
    for node in ctx.snap.nodes:
        if node.tag not in ("button", "a") and node.role not in ("button", "menuitem"):
            continue
        name = ctx.names.name(node)[0] if is_exact(node) else ""
        if not name or "‹" in name or name.startswith("{"):
            continue
        if ctx.from_source and "on:click" in node.at and _DESTRUCTIVE.match(name) and not satisfied:
            out.append(ctx.finding("interaction.destructive-unconfirmed", node, f"\"{name[:40]}\" destroys something with no confirmation or undo in this component.",
                                   confidence=0.5, fix="Offer undo, or confirm naming the object.",
                                   evidence={"check": "relation:destructive-action"}))
        if "repeated" in node.flags and "conditional" not in node.flags:
            repeated_names.setdefault((node.comp, name.strip().lower()), []).append(node)
    for (comp, name), nodes in repeated_names.items():
        if len(nodes) >= 3 and len({n.loc for n in nodes}) == 1 and "aria-label" in nodes[0].at:
            out.append(ctx.finding("a11y.ambiguous-action-name", nodes[0], f"Every entry's action is named \"{name}\": which entry is unclear.",
                                   severity="info", confidence=0.55, fix="Include the entry's name in aria-label.",
                                   evidence={"check": "relation:action-object"}))
    return out


# -- design system -----------------------------------------------------------------------------------


_WHITE_TEXT = re.compile(r"^text-(?:white|black)(?:/\d+)?$")
_THEMED_BG = re.compile(r"^bg-(?:background|card|muted|popover|accent|input|secondary|primary|destructive|sidebar|foreground|border|"
                        r"white|black|transparent|inherit|current|none|opacity|clip|repeat|cover|contain|center|no-repeat)\b")
_STATUS_HUES = {"green": "success", "emerald": "success", "yellow": "warning", "amber": "warning", "orange": "warning"}


def _on_fixed_colour(ctx: Ctx, node: Node) -> bool:
    """White or black text over a fixed (non-theme) background reads the same in every theme."""
    return any(n is not None and any(u.startswith("bg-") and not _THEMED_BG.match(u) for u in _utils(n))
               for n in (node, ctx.snap.get(node.p)))


def _paired_status(ctx: Ctx, node: Node, cls: str) -> bool:
    """A light and dark colour for a status the theme has no token for is the right way to write it."""
    m = re.match(rf"^({_COLOR_PREFIX})-(green|emerald|yellow|amber|orange)-\d", cls)
    if not m:
        return False
    dark = [*node.states.get("dark", ()), *(c[5:] for c in _classes(node) if c.startswith("dark:"))]
    if not any(u.startswith(m.group(1) + "-") for u in dark):
        return False
    family = _STATUS_HUES[m.group(2)]
    return not any(family in name for name in ctx.profile.theme().colors)


def tokens(ctx: Ctx) -> List[UxFinding]:
    out: List[UxFinding] = []
    if _TOKEN_FILE.search(ctx.path):
        return out
    in_ds = bool(_DS_DIR.search(ctx.path))
    themed = any(_SEMANTIC_CLASS.match(split_variants(c)[1]) for n in ctx.snap.nodes for c in _classes(n))
    for node in ctx.snap.nodes:
        classes = [split_variants(c)[1].lstrip("!") for c in _classes(node)] + \
                  [u for v, us in node.states.items() if v != "conditional" for u in us]
        raw = [c for c in classes if _RAW_CLASS.match(c) and "var(--" not in c]
        if raw:
            edits: List[Dict[str, Any]] = []
            for c in raw:
                exact = {"[#fff]": "white", "[#ffffff]": "white", "[#000]": "black", "[#000000]": "black"}
                for hexed, word in exact.items():
                    if c.lower().endswith(hexed):
                        edits += ctx.edit(node, c, c[: -len(hexed)] + word)
            out.append(ctx.finding("ds.raw-color", node, f"Raw colour in class `{raw[0][:48]}`; use a semantic token (bg-background, text-foreground, ...).",
                                   evidence={"check": f"token:{raw[0].split('-[')[0]}:raw", "classes": raw[:6]},
                                   fix="Replace with the design token.", edits=edits))
        style = str(node.at.get("style", ""))
        found = _RAW_STYLE.search(style) if style else None
        if found:
            head, *rest = found.group(1).split("-")
            prop = head + "".join(part.capitalize() for part in rest)
            out.append(ctx.finding("ds.raw-color", node, f"Raw colour `{found.group(2)[:32]}` in an inline style; use a CSS variable or token.",
                                   confidence=0.7, evidence={"check": f"token:{prop}:style", "token": found.group(2)[:40]}))
        # A file that already uses theme tokens mixes themes when it adds a neutral palette colour; with a
        # profile that requires tokens every palette colour counts. A ``dark:`` partner is a deliberate pair.
        if ctx.profile.semantic_tokens or (themed and "dark" not in node.states):
            palette = [c for c in classes if _PALETTE_CLASS.match(c) and not re.match(r"^bg-(black|white)/\d+$", c)
                       and (ctx.profile.semantic_tokens or _NEUTRAL_CLASS.match(c)) and not _paired_status(ctx, node, c)]
            if any(_WHITE_TEXT.match(c) for c in palette) and _on_fixed_colour(ctx, node):
                palette = [c for c in palette if not _WHITE_TEXT.match(c)]
            if palette and "categorical" not in node.flags:
                prefix = re.match(_COLOR_PREFIX, palette[0])
                out.append(ctx.finding("ds.palette-color", node, f"Palette colour `{palette[0]}` ignores the theme; use a semantic token.",
                                       evidence={"check": f"token:{prefix.group(0) if prefix else 'color'}:palette", "classes": palette[:6]},
                                       fix="bg-background/card/muted, text-foreground/muted-foreground, border-border ..."))
        out += _arbitrary(ctx, node, classes)
        if node.tag == "x-classes" or in_ds:
            continue
        replacement = ctx.profile.replacements.get(node.tag)
        if replacement and not node.comp and is_exact(node) and not _host_surface(ctx, node) \
                and str(node.at.get("type", "text")) not in ("checkbox", "radio", "file", "hidden", "range", "color", "submit"):
            out.append(ctx.finding("ds.component-reuse", node, f"Raw <{node.tag}> where the design system has <{replacement}>.",
                                   evidence={"check": f"reuse:{node.tag}"}, fix=f"Use <{replacement}>."))
        hint = ctx.profile.choice("hint_component")
        if hint and "title" in node.at and is_exact(node) and node.tag not in ("iframe", "svg", "x-message") and not node.comp:
            out.append(ctx.finding("ds.native-title", node, f"Native title tooltip; this project uses <{hint}> (no touch or keyboard access otherwise).",
                                   evidence={"check": "reuse:title"}, fix=f"Wrap in <{hint} label=...> and drop title."))
    return out


_RESIZE_CURSOR = re.compile(r"cursor-(?:col|row|ew|ns|nesw|nwse|[nsew])-resize")


def _is_handle(node: Node, classes: List[str]) -> bool:
    """A resize/drag handle: its negative margin widens the hit area, a geometric value, not a spacing step."""
    return node.role == "separator" or any(_RESIZE_CURSOR.fullmatch(c) for c in classes) \
        or bool(re.search(r"resize|drag", str(node.at.get("aria-label", "")), re.I))


def _host_surface(ctx: Ctx, node: Node) -> bool:
    """Painted only with the host application's theme (VS Code webview): it follows the host, not the web DS."""
    style = str(node.at.get("style", ""))
    if not style or node.cls:
        return False
    return "var(--vscode-" in style or bool(set(re.findall(r"[A-Za-z_$][\w$]*", style)) & set(ctx.facts.get("host_styles", ())))


def _arbitrary(ctx: Ctx, node: Node, classes: List[str]) -> List[UxFinding]:
    out: List[UxFinding] = []
    for c in classes:
        m = _SPACING.match(c)
        if m:
            sign, prop, number, unit = m.groups()
            px = float(number) * (16.0 if unit == "rem" else 1.0)
            step = px / 4.0
            if step in _SCALE:
                new = f"{sign}{prop}-{step:g}"
                out.append(ctx.finding("ds.arbitrary-value", node, f"`{c}` equals the scale step `{new}`.", confidence=0.95,
                                       evidence={"check": f"token:{prop}:arbitrary"}, fix=f"Use {new}.",
                                       edits=ctx.edit(node, c, new)))
            elif px > 1 and not (sign and prop.startswith("m") and _is_handle(node, classes)):
                out.append(ctx.finding("ds.arbitrary-value", node, f"`{c}` is off the spacing scale.", confidence=0.6,
                                       evidence={"check": f"token:{prop}:arbitrary"}, fix="Use the nearest scale step."))
        elif c in _RADIUS_EXACT and not ctx.profile.radii:
            out.append(ctx.finding("ds.arbitrary-value", node, f"`{c}` equals `{_RADIUS_EXACT[c]}`.", confidence=0.9,
                                   evidence={"check": "token:rounded:arbitrary"}, edits=ctx.edit(node, c, _RADIUS_EXACT[c])))
        z = re.match(r"^-?z-\[(.+)\]$", c)
        if z:
            replacement = _Z_EXACT.get(c)
            out.append(ctx.finding("ds.z-index", node, f"`{c}` is a magic z-index; layering breaks when another one is added.",
                                   severity="info" if replacement else "warn", evidence={"check": "token:z:arbitrary"},
                                   fix="Use the z scale or named layer tokens.",
                                   edits=ctx.edit(node, c, replacement) if replacement else ()))
    zs = _STYLE_Z.search(str(node.at.get("style", "")))
    if zs:
        out.append(ctx.finding("ds.z-index", node, f"Inline zIndex {zs.group(1)} is a magic number.",
                               evidence={"check": "token:z:style"}, fix="Use a named layer token."))
    return out


# -- layout from source ------------------------------------------------------------------------------

_LONG_RUNTIME = re.compile(r"‹(?:name|title|path|file|filename|url|label|description|message|branch|value|email|text)[·x]?")
_UNBREAKABLE = re.compile(r"‹(?:path|file|filename|url|email|branch)[·x]?")


def layout_source(ctx: Ctx) -> List[UxFinding]:
    if not ctx.from_source:
        return []
    out: List[UxFinding] = []
    controls: set = set()
    surfaces: set = set()
    for node in ctx.snap.nodes:
        target = surfaces if node.tag in ("iframe", "canvas") else controls if node.inter or node.tag in _FIELDS else None
        p = node.p
        while target is not None and p >= 0 and p not in target:
            target.add(p)
            p = ctx.snap.get(p).p
    for node in ctx.snap.nodes:
        classes = node.cls.split()
        if node.tag in ("div", "section", "aside", "form", "ul", "main"):
            for c in classes:
                m = re.match(r"^(min-)?w-\[(\d+)px\]$", c)
                if m and int(m.group(2)) >= (320 if m.group(1) else 240):
                    out.append(ctx.finding("layout.fixed-width", node, f"`{c}` fixes a container width: narrow panels and zoom overflow.",
                                           confidence=0.55, evidence={"check": "overflow:fixed-width"}, fix="Use w-full with a max-width."))
        pinned = [c for c in classes for m in [_NAMED_WIDTH.match(c)] if m and not _SCALE_WIDTH.match(m.group(1))]
        control = node.inter or node.tag in _FIELDS
        if pinned and (control or node.i in controls) and "mx-auto" not in classes:
            parent = ctx.snap.get(node.p)
            disp = parent.st.get("disp") if parent is not None else ""
            shares = disp == "grid" or disp in ("flex", "inline-flex") and not str(parent.st.get("fd", "row")).startswith("column")
            if control or shares or set(classes) & {"overflow-hidden", "overflow-x-hidden", "whitespace-nowrap"}:
                out.append(ctx.finding("layout.width-token-pinned", node,
                                       f"`{pinned[0]}` pins controls to a named container size: they cannot follow a resized panel.",
                                       confidence=0.6, evidence={"check": "overflow:width-token"}, fix="Use w-full or flex-1."))
        surface = node.i in surfaces or re.search(r"canvas|viewport", f"{node.at.get('ref', '')} {node.at.get('data-testid', '')}", re.I)
        if (surface and "h-full" in classes and set(classes) & {"overflow-auto", "overflow-x-auto", "overflow-scroll", "overflow-x-scroll"}
                and not any(c.startswith("overscroll-") for c in classes) and "overscroll" not in str(node.at.get("style", ""))):
            out.append(ctx.finding("layout.overscroll-uncontained", node,
                                   "A full-height pan surface without overscroll containment: a horizontal swipe navigates the browser back.",
                                   confidence=0.6, evidence={"check": "overflow:overscroll"}, fix="Add overscroll-contain."))
        if not node.text or "‹" not in node.text:
            continue
        parent = ctx.snap.get(node.p)
        utils = set(_utils(node))
        # A wrapping word-broken name with nothing after it just wraps; only unbreakable strings (paths, URLs)
        # or a trailing sibling make it push.
        if parent is not None and parent.st.get("disp") in ("flex", "inline-flex") and parent.st.get("fd", "row") == "row" \
                and not parent.st.get("wrap") and "flex-wrap" not in parent.cls and len(ctx.snap.kids(parent.i)) > 1 \
                and (_UNBREAKABLE.match(node.text) or any(k.i > node.i for k in ctx.snap.kids(parent.i))) \
                and _LONG_RUNTIME.match(node.text) and not utils & {"truncate", "min-w-0", "break-words", "break-all", "overflow-hidden", "shrink-0"} \
                and not any(u.startswith("line-clamp") for u in utils):
            out.append(ctx.finding("layout.flex-text-overflow", node, "Runtime text in a flex row can grow past its siblings.",
                                   confidence=0.5, fix="Add min-w-0 and truncate (or break-words).",
                                   evidence={"check": "overflow:flex-child"}))
        if "truncate" in utils and "title" not in node.at and not _ancestor_comps(ctx, node) & {"Tooltip", "HintTooltip"} \
                and not any("Tooltip" in a.comp for a in ctx.snap.ancestors(node.i)) and _LONG_RUNTIME.match(node.text):
            out.append(ctx.finding("layout.truncate-hidden", node, "Truncated runtime text has no tooltip or title to read it in full.",
                                   confidence=0.5, fix="Wrap it in the project's hint component.",
                                   evidence={"check": "overflow:truncate-hidden"}))
    return out + _state_fill(ctx)


_FILL = re.compile(r"(?<![\w-])(?:h-full|h-screen|h-dvh|min-h-full|min-h-screen|flex-1|grow|inset-0)(?![\w-])")
_SIZED = re.compile(r"(?<![\w-])(?:h-\S+|min-h-\S+|flex-1|grow|basis-\S+|inset-\S+|absolute|fixed)(?![\w-])")


def _state_fill(ctx: Ctx) -> List[UxFinding]:
    """One state of a view fills the box; another, whose content expects a height, is left unsized."""
    out: List[UxFinding] = []
    branches = ctx.facts.get("branches", ())
    for component, tag, classes, line, needs_height, end in branches:
        if classes is None or not needs_height or _SIZED.search(classes):
            continue
        if any(c == component and other and _FILL.search(other) for c, _, other, *_ in branches):
            found = ctx.finding("layout.state-fill-mismatch", None,
                                f"<{tag}> has no height while another state of this view fills the box: its h-full content collapses.",
                                confidence=0.6, fix="Give this root h-full like the other states.", evidence={"check": "layout:state-fill"})
            out.append(replace(found, line=line, end_line=end))
    return out


# -- cognitive ---------------------------------------------------------------------------------------


def _icon_only(ctx: Ctx, node: Node) -> bool:
    if node.tag != "button" or "..." in node.at:
        return False
    words, runtime = subtree_words(ctx.snap, node.i)
    return not words and not runtime and any(d.tag == "svg" for d in ctx.snap.descendants(node.i))


def cognitive(ctx: Ctx) -> List[UxFinding]:
    out: List[UxFinding] = []
    limit = ctx.th.choices_max
    for node in ctx.snap.nodes:
        if "hidden" in node.flags:
            continue
        kids = ctx.snap.kids(node.i)
        primaries = [k for k in kids if k.comp == "Button" and str(k.at.get("variant", "default")) == "default" and "conditional" not in k.flags]
        if len(primaries) >= 2 and "repeated" not in primaries[0].flags:
            out.append(ctx.finding("cognitive.primary-actions", primaries[1], f"{len(primaries)} primary buttons compete side by side.",
                                   confidence=0.65, fix="Keep one primary; make the others secondary or ghost.",
                                   evidence={"check": "load:primary-actions", "count": len(primaries)}))
        icons = [k for k in kids if _icon_only(ctx, k)]
        if len(icons) > ctx.th.icon_row_max and ctx.profile.choice("icon_only", "with-name") == "discouraged":
            out.append(ctx.finding("cognitive.icon-row", node, f"{len(icons)} icon-only actions in one row must each be learned.",
                                   confidence=0.55, fix="Group them or move rare ones into a labelled menu.",
                                   evidence={"check": "load:icon-row", "count": len(icons)}))
        role = kind(node)
        if role in ("radiogroup", "tablist") or node.tag == "select":
            wanted = {"radiogroup": "radio", "tablist": "tab"}.get(role, "option")
            options = [d for d in ctx.snap.descendants(node.i) if kind(d) == wanted and "repeated" not in d.flags]
            threshold = 15 if node.tag == "select" else limit
            if len(options) > threshold:
                out.append(ctx.finding("cognitive.too-many-choices", node, f"{len(options)} choices in one {role or 'select'}.",
                                       confidence=0.6, fix="Group, search, or show the common ones first.",
                                       evidence={"check": f"load:{wanted}", "count": len(options)}))
        if node.tag == "form" or node.role == "dialog":
            inner = list(ctx.snap.descendants(node.i))
            fields = [d for d in inner if d.tag in ("input", "textarea", "select") and str(d.at.get("type", "text")) not in ("hidden", "checkbox", "radio")]
            sections = any(d.tag in ("fieldset", "h2", "h3", "h4", "legend") for d in inner)
            if len(fields) > ctx.th.form_fields_max and not sections:
                out.append(ctx.finding("cognitive.long-form", node, f"{len(fields)} fields with no sections or headings.",
                                       confidence=0.6, fix="Group related fields under headings or steps.",
                                       evidence={"check": "load:form-fields", "count": len(fields)}))
    return out


# -- wording and product ------------------------------------------------------------------------------

_GENERIC_ERROR_VIA = frozenset(("toast.error", "toast.warning", "setError", "showError", "notifyError", "alert",
                                "setErrorMessage", "showErrorMessage", "vscode.window.showErrorMessage"))


def _copy_targets(ctx: Ctx) -> Iterable[Tuple[Node, str, str]]:
    """(node, literal words, context) of every written string on screen or in a message."""
    for node in ctx.snap.nodes:
        if node.tag == "x-message":
            yield node, node.lit, "message"
        elif node.lit and not node.tag.startswith("x-c") and node.tag not in ("code", "pre", "kbd", "style", "script"):
            where = "button" if node.tag == "button" else "link" if node.tag == "a" else "text"
            yield node, node.lit, where
        for attr in ("placeholder", "aria-label", "title", "alt"):
            value = node.at.get(attr)
            if isinstance(value, str) and value and not value.startswith("{"):
                yield node, value, attr


def wording(ctx: Ctx) -> List[UxFinding]:
    table = phrases()
    out: List[UxFinding] = []
    errors_table = set(table["generic_error"])
    for node, text, where in _copy_targets(ctx):
        stripped = text.strip()
        low = stripped.lower().rstrip(".!…")
        via = str(node.at.get("via", ""))
        if where == "message" and via in _GENERIC_ERROR_VIA:
            named = low.startswith("failed to ") and len(low.split()) <= 5
            if low in errors_table or low.startswith("oops") or named:
                out.append(ctx.finding("copy.generic-error", node, f"Generic error copy \"{stripped[:40]}\": name the object and the cause, then a next step.",
                                       severity="info" if named else "warn", confidence=0.6 if named else 0.85,
                                       evidence={"check": f"word:generic_error:{'failed to' if named else low}", "text": stripped[:60]}))
        elif where in ("text",) and low in errors_table and len(low) > 6:
            out.append(ctx.finding("copy.generic-error", node, f"Generic error copy \"{stripped[:40]}\": say what failed and what to do.",
                                   confidence=0.7, evidence={"check": f"word:generic_error:{low}", "text": stripped[:60]}))
        if where in ("button", "link") and low in table["generic_link"] and "aria-label" not in node.at and where == "link":
            out.append(ctx.finding("copy.generic-link", node, f"Link text \"{stripped}\" says nothing out of context.",
                                   evidence={"check": f"word:generic_link:{low}"}, fix="Name the destination."))
        if where == "button" and low in table["vague_action"] and "aria-label" not in node.at:
            out.append(ctx.finding("copy.vague-action", node, f"\"{stripped}\" does not say what happens.",
                                   evidence={"check": f"word:vague_action:{low}"}, fix="Name the action (\"Delete project\")."))
        filler = next((p for p in table["filler"] if re.search(rf"(?<![\w-]){re.escape(p)}(?![\w-])", stripped, re.I)), None) \
            if where != "aria-label" else None
        if filler and not (where == "text" and re.match(r"(?i)^todos?\b", stripped) and "TODO" not in stripped):
            out.append(ctx.finding("copy.filler", node, f"Placeholder text \"{stripped[:40]}\" is visible to users.",
                                   evidence={"check": f"word:filler:{filler}"}, fix="Write the real copy."))
        if "..." in stripped and where != "title":
            out.append(ctx.finding("copy.ellipsis", node, "Use the ellipsis character … instead of three dots.", confidence=0.9,
                                   evidence={"check": "word:ellipsis"}, edits=ctx.edit(node, "...", "…") if "..." in text else ()))
        if where in ("text", "button", "link") and _CAPS.match(stripped) and " " in stripped:
            out.append(ctx.finding("copy.all-caps", node, f"\"{stripped[:30]}\" is typed in capitals.", confidence=0.6,
                                   evidence={"check": "word:all-caps"}, fix="Write sentence case and style with uppercase."))
        modifier = _MOD_KEYS.search(stripped) if where != "message" else None
        if modifier and not ctx.facts.get("platform_check"):
            out.append(ctx.finding("copy.platform-modifier", node, f"\"{stripped[:30]}\" names a modifier for one operating system only.",
                                   confidence=0.7, fix="Show ⌘ on macOS and Ctrl elsewhere.",
                                   evidence={"check": f"word:platform-modifier:{modifier.group(0).replace(' ', '')}"}))
    for node in ctx.snap.nodes:
        if node.tag.startswith("x-"):
            continue
        plural = _PLURAL.search(node.text) if node.text else None
        if plural:
            out.append(ctx.finding("copy.plural", node, f"\"{plural.group(1)}\" after a count reads \"1 …s\" for one.",
                                   confidence=0.55, fix="Pluralise by count (Intl.PluralRules or a helper).",
                                   evidence={"check": f"word:plural:{plural.group(1).lower()}"}))
        low = node.lit.strip().lower()
        if low and re.search(r"(?:^|\s|:)(undefined|nan|\[object object\])(?:$|\s|[.,!])", low) and node.tag not in ("code", "pre"):
            out.append(ctx.finding("product.internal-value", node, f"\"{node.lit.strip()[:30]}\" shows a program value to users.",
                                   severity="info", confidence=0.6, evidence={"check": "word:internal-value"}))
    return out


_ERROR_EXPR = re.compile(r"\b(?:error|err|exception|e)\??\.(?:message|stack)\b|String\(\s*(?:error|err|e)\s*\)|\b(?:error|err)\.toString\(\)")


def product(ctx: Ctx) -> List[UxFinding]:
    out: List[UxFinding] = []
    for node in ctx.snap.nodes:
        expr = str(node.at.get("expr", "")) if node.tag != "x-message" else node.text
        if not expr:
            continue
        inside_code = node.tag in ("code", "pre") or any(a.tag in ("code", "pre") for a in ctx.snap.ancestors(node.i))
        if _ERROR_EXPR.search(expr) and not inside_code:
            out.append(ctx.finding("product.raw-error-shown", node, "A raw exception message reaches the user.",
                                   confidence=0.6, fix="Say what failed in the user's words; log the detail.",
                                   evidence={"check": "product:raw-error"}))
        if "JSON.stringify" in expr and not inside_code:
            out.append(ctx.finding("product.raw-data-shown", node, "Serialised data is shown to the user.",
                                   fix="Render the fields people need.", evidence={"check": "product:raw-json"}))
        units = re.search(r"\b[\w.]*?(Bytes|bytes|Ms|Millis|Milliseconds)\b(?!\s*\()", expr)
        if units and not re.search(r"format|pretty|humanize|toFixed|/\s*\d", expr, re.I):
            out.append(ctx.finding("product.raw-units", node, f"\"{units.group(0)}\" is shown in machine units.", confidence=0.5,
                                   fix="Format it (KB/MB, s/min).", evidence={"check": "product:raw-units"}))
    return out


def motion(ctx: Ctx) -> List[UxFinding]:
    out: List[UxFinding] = []
    for node in ctx.snap.nodes:
        classes = _classes(node, states=True)
        if any(split_variants(c)[1] in ("animate-bounce", "animate-ping") for c in classes) \
                and not any(c.startswith(("motion-safe:", "motion-reduce:")) for c in classes):
            out.append(ctx.finding("motion.reduced-motion", node, "A bouncing or pinging animation ignores prefers-reduced-motion.",
                                   fix="Prefix with motion-safe:.", evidence={"check": "motion:reduce"}))
    return out


def run(ctx: Ctx) -> List[UxFinding]:
    out: List[UxFinding] = []
    for family in (names, keyboard_access, key_handlers, hover_only, pending_states, errors, actions, tokens,
                   layout_source, cognitive, wording, product, motion):
        out += family(ctx)
    return out
