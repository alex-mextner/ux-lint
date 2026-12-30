"""Table-driven element checks: HTML, WAI-ARIA, names, content model, keyboard, states, fields.

WHAT THIS FILE IS
    Generic operators over the UI graph that evaluate the requirement tables in ``data/`` (one row =
    one check): ``tables/elements.json`` (attribute rules), ``standards.json`` (ARIA roles, attributes,
    ARIA-in-HTML), ``tables/behaviour.json`` (content model, keyboard keys, state coverage, field
    kinds). Adding a requirement means adding a row with its public source, not code.

HOW IT'S REACHED
    ``engine_graph`` calls ``run(ctx)``.

INVARIANTS
    * Elements of unknown components (``custom``, ``x-component``) are never reported for something
      missing; a spread of props makes a missing attribute undecidable.
    * Every finding carries the row or table id in ``evidence["check"]`` so proofs and coverage count it.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from typing import Any, Dict, Iterable, List, Mapping, Optional, Set, Tuple

from .context import Ctx
from .meaning import hidden_from_at, is_custom_control, is_exact, kind, subtree_words
from .rules import DATA_DIR, UxFinding
from .snapshot import Node
from .tailwind import split_variants

_DYNAMIC = "{"
_ARIA_ROLE_OF_KIND = {"image": "img"}
_WIDGET_ROLES = frozenset(("button", "link", "checkbox", "radio", "switch", "tab", "menuitem", "menuitemcheckbox",
                           "menuitemradio", "option", "slider", "spinbutton", "textbox", "combobox", "searchbox", "treeitem"))
_FIELD_TAGS = ("input", "textarea")


@lru_cache(maxsize=1)
def standards() -> Dict[str, Any]:
    return json.loads((DATA_DIR / "standards.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def element_rows() -> Tuple[Dict[str, Any], ...]:
    return tuple(json.loads((DATA_DIR / "tables" / "elements.json").read_text(encoding="utf-8"))["rows"])


@lru_cache(maxsize=1)
def behaviour() -> Dict[str, Any]:
    return json.loads((DATA_DIR / "tables" / "behaviour.json").read_text(encoding="utf-8"))


def _value(node: Node, name: str) -> Optional[str]:
    value = node.at.get(name)
    return None if value is None else str(value)


def _dynamic(value: Optional[str]) -> bool:
    return value is not None and value.startswith(_DYNAMIC)


def _present(node: Node, spec: str) -> bool:
    if spec.startswith("role="):
        return node.role == spec[5:]
    return spec in node.at


def focusable(node: Node) -> bool:
    tab = _value(node, "tabindex")
    if tab is not None:
        return not tab.startswith("-") and not _dynamic(tab)
    if "disabled" in node.at:
        return False
    if node.tag in ("button", "select", "textarea", "summary"):
        return is_exact(node)
    if node.tag == "input":
        return is_exact(node) and _value(node, "type") != "hidden"
    return node.tag == "a" and node.at.get("href") is not None


def interactive(node: Node) -> bool:
    return focusable(node) or (node.role in _WIDGET_ROLES and is_exact(node))


def _unknown_between(ctx: Ctx, ancestor: Node, node: Node) -> bool:
    for parent in ctx.snap.ancestors(node.i):
        if parent.i == ancestor.i:
            return False
        if parent.tag == "x-component" or "custom" in parent.flags:
            return True
    return False


# -- attribute rows ----------------------------------------------------------------------------------


def _row_applies(ctx: Ctx, row: Mapping[str, Any], node: Node) -> bool:
    if row.get("tags"):
        if node.tag not in row["tags"] or not is_exact(node):
            return False
    elif node.tag.startswith("x-") or not is_exact(node):
        return False
    if row.get("has") and row["has"] not in node.at:
        return False
    if any(_present(node, m) for m in row.get("missing", ())):
        return False
    if any(_present(node, u) for u in row.get("unless", ())):
        return False
    for name, expected in (row.get("equals") or {}).items():
        value = _value(node, name)
        if value is None or value.strip().lower() != expected.lower():
            return False
    for name, pattern in (row.get("regex") or {}).items():
        value = _value(node, name)
        if value is None or not re.search(pattern, value, re.I):
            return False
    for name, tokens in (row.get("token_missing") or {}).items():
        value = _value(node, name)
        if _dynamic(value) or any(t in (value or "").split() for t in tokens):
            return False
    wanted = row.get("ancestor")
    if wanted and not any(a.tag == wanted for a in ctx.snap.ancestors(node.i)):
        return False
    absent = row.get("ancestor_absent")
    if absent and any(kind(a) in absent or a.tag in absent for a in ctx.snap.ancestors(node.i)):
        return False
    for key in ("missing_child", "missing_descendant"):
        tag = row.get(key)
        if tag:
            parts = list(ctx.snap.descendants(node.i))
            if any(p.tag == tag for p in parts) or any(p.tag == "x-component" for p in parts):
                return False
            if not parts and key == "missing_descendant":
                return False
    if row.get("empty_name") and ctx.names.name(node)[1] != "missing":
        return False
    return True


def attribute_rows(ctx: Ctx) -> List[UxFinding]:
    out: List[UxFinding] = []
    rows = element_rows()
    for node in ctx.snap.nodes:
        if node.tag.startswith("x-"):
            continue
        for row in rows:
            if not _row_applies(ctx, row, node):
                continue
            message = row["message"].replace("{tag}", node.tag).replace("{href}", _value(node, "href") or "")
            edits = ()
            fix = row.get("autofix")
            if fix and (not row.get("autofix_when_missing") or row["autofix_when_missing"] not in node.at):
                edits = ctx.edit(node, fix[0], fix[1])
            out.append(ctx.finding(row["rule"], node, message, severity=row.get("severity"), fix=row.get("fix", ""),
                                   evidence={"check": f"element:{row['id']}", "source": row.get("source", "")}, edits=edits))
    return out


# -- ARIA --------------------------------------------------------------------------------------------


def _explicit_roles(node: Node) -> List[str]:
    if not node.role:
        return []
    return node.role.split()


def _native_role(node: Node) -> str:
    probe = Node(i=node.i, p=node.p, tag=node.tag, at=node.at)
    found = kind(probe)
    return _ARIA_ROLE_OF_KIND.get(found, found)


def _allowed_roles(node: Node) -> Any:
    spec = standards()["elements"].get(node.tag)
    if spec is None:
        return True
    variants = spec.get("variants") or {}
    if node.tag == "a" and node.at.get("href") is not None:
        return variants.get("href", {}).get("roles", spec["roles"])
    if node.tag == "input":
        kind_ = str(node.at.get("type", "text")).lower()
        if kind_ == "checkbox":
            key = "checkboxPressed" if "aria-pressed" in node.at else "checkbox"
        else:
            key = {"button": "button", "submit": "button", "reset": "button", "radio": "radio", "image": "image",
                   "hidden": "hidden"}.get(kind_, "noRoles" if kind_ not in ("text", "search", "tel", "url", "email") else "textWithList")
        return variants.get(key, {}).get("roles", spec["roles"])
    if node.tag == "img" and _value(node, "alt"):
        return variants.get("nonEmptyAlt", {}).get("roles", spec["roles"])
    return spec["roles"]


def aria(ctx: Ctx) -> List[UxFinding]:
    std = standards()
    roles, attrs = std["roles"], std["attrs"]
    out: List[UxFinding] = []

    def report(rule: str, node: Node, message: str, check: str, **kw: Any) -> None:
        out.append(ctx.finding(rule, node, message, evidence={"check": check}, **kw))

    for node in ctx.snap.nodes:
        if node.tag.startswith("x-"):
            continue
        explicit = _explicit_roles(node)
        aria_attrs = [a for a in node.at if a.startswith("aria-")]
        if not explicit and not aria_attrs:
            continue
        for name in aria_attrs:
            spec = attrs.get(name)
            value = _value(node, name) or ""
            if spec is None:
                report("a11y.aria-unknown-attr", node, f"{name} is not an ARIA attribute.", f"aria.unknown-attr:{name}",
                       fix="Check the spelling against WAI-ARIA 1.2.")
                continue
            if _dynamic(value):
                continue
            bad = False
            if spec.get("values"):
                tokens = value.split() if spec["type"] == "nmtokens" else [value]
                bad = not all(t.lower() in spec["values"] for t in tokens) and not (value == "" and name == "aria-current")
            elif spec["type"] == "boolean":
                bad = value.lower() not in ("true", "false")
            elif spec["type"] in ("int", "integer"):
                bad = not re.fullmatch(r"-?\d+", value)
            elif spec["type"] == "decimal":
                bad = not re.fullmatch(r"-?\d+(\.\d+)?", value)
            if bad:
                report("a11y.aria-invalid-value", node, f'{name}="{value}" is not a valid value.',
                       f"aria.value:{name}", fix=f"Use one of: {', '.join(spec.get('values', [spec['type']]))}.")
        role = next((r for r in explicit if r in roles and not roles[r]["abstract"]), "")
        if explicit and not role and not _dynamic(explicit[0]):
            report("a11y.aria-unknown-role", node, f'role="{node.role}" is not a WAI-ARIA role.', f"aria.unknown-role:{node.role}",
                   fix="Use a WAI-ARIA 1.2 role or the native element.")
            continue
        exact = is_exact(node)
        effective = role or (_native_role(node) if exact else "")
        if role and exact:
            allowed = _allowed_roles(node)
            implicit = _native_role(node)
            if allowed is not True and role != implicit and (allowed is False or role not in allowed):
                report("a11y.aria-role-not-allowed", node, f'<{node.tag}> must not take role="{role}".',
                       f"aria.element-role:{node.tag}:{role}", fix="Use the element whose native role you need.")
        if effective in roles:
            spec = roles[effective]
            for name in aria_attrs:
                meta = attrs.get(name)
                if meta is None:
                    continue
                if name in spec["prohibited"] or not (meta["global"] or name in spec["allowed"] or name in spec["required"]):
                    report("a11y.aria-attr-not-allowed", node, f'{name} is not supported on role "{effective}".',
                           f"aria.attr:{effective}:{name}", fix="Remove it or use a role that supports it.")
        elif exact and node.tag in ("div", "span") and not role:
            for name in ("aria-label", "aria-labelledby"):
                if name in node.at and "..." not in node.at:
                    report("a11y.aria-attr-not-allowed", node, f"{name} on a plain <{node.tag}> is ignored by screen readers.",
                           f"aria.attr:generic:{name}", severity="info", fix="Give it a role that can be named, or use text.")
        if not role or not exact:
            continue
        spec = roles[role]
        native = node.tag == "input" and role in ("checkbox", "radio", "switch", "slider", "spinbutton")
        if not native and "..." not in node.at:
            for name in spec["required"]:
                if name not in node.at and not (role == "separator" and not focusable(node)):
                    report("a11y.aria-required-attr", node, f'role="{role}" requires {name}.', f"aria.required:{role}:{name}",
                           fix=f"Set {name} to the current state.")
        if spec["context"]:
            _required_context(ctx, node, role, spec["context"], report)
        if spec["owned"] and "aria-owns" not in node.at:
            _required_owned(ctx, node, role, spec["owned"], report)
        if spec["nameRequired"] and ctx.names.name(node)[1] == "missing" and node.tag not in _FIELD_TAGS:
            out.append(ctx.finding("a11y.name-required", node, f'role="{role}" needs an accessible name.',
                                   evidence={"check": f"aria.name:{role}"}, fix="Add visible text or aria-label."))
    return out


def _required_context(ctx: Ctx, node: Node, role: str, context: List[str], report: Any) -> None:
    ancestors = [a for a in ctx.snap.ancestors(node.i) if a.tag not in ("body", "x-code")]
    if not ancestors or any(a.tag == "x-component" or "custom" in a.flags for a in ancestors):
        return
    seen = {r for a in ancestors for r in (_explicit_roles(a) or [_native_role(a)])}
    if seen.isdisjoint(context):
        report("a11y.aria-required-context", node, f'role="{role}" must be inside {" or ".join(context)}.',
               f"aria.context:{role}", fix=f"Wrap it in an element with role {context[0]}.")


def _required_owned(ctx: Ctx, node: Node, role: str, owned: List[str], report: Any) -> None:
    parts = [p for p in ctx.snap.descendants(node.i) if p.tag not in ("x-text",)]
    if not parts or any(p.tag == "x-component" or "custom" in p.flags or "dynamic" in p.flags or "..." in p.at
                        for p in parts):
        return
    if "dynamic" in node.flags:
        return
    seen = {r for p in parts for r in (_explicit_roles(p) or [_native_role(p)])}
    if seen.isdisjoint(owned):
        report("a11y.aria-required-owned", node, f'role="{role}" must contain {" or ".join(owned)}.',
               f"aria.owned:{role}", fix=f"Give the children role {owned[-1]}.")


# -- structure ---------------------------------------------------------------------------------------


def structure(ctx: Ctx) -> List[UxFinding]:
    model = behaviour()["content_model"]
    forbidden, only, parents = model["forbidden"], model["only"], model["parents"]
    out: List[UxFinding] = []
    ids: Dict[str, Node] = {}
    for node in ctx.snap.nodes:
        if node.tag.startswith("x-") or not is_exact(node):
            continue
        ident = _value(node, "id")
        if ident and not _dynamic(ident) and not {"hidden", "conditional", "repeated"} & set(node.flags):
            if ident in ids:
                out.append(ctx.finding("a11y.duplicate-id", node, f'id="{ident}" is used twice (also line {ids[ident].loc[0] if ids[ident].loc else "?"}).',
                                       evidence={"check": "html.duplicate-id"}, fix="Ids must be unique; use useId() for repeated parts."))
            else:
                ids[ident] = node
        bad = forbidden.get(node.tag)
        if bad:
            for child in ctx.snap.descendants(node.i):
                if child.tag in bad and is_exact(child) and not _unknown_between(ctx, node, child):
                    if node.tag in ("a", "button") and child.tag not in ("a", "button", "details", "label", "input", "select", "textarea"):
                        continue
                    if node.tag == "a" and child.tag in ("input",) and _value(child, "type") == "hidden":
                        continue
                    out.append(ctx.finding("html.content-model", child, f"<{child.tag}> inside <{node.tag}> is invalid: the browser re-parses or breaks it.",
                                           evidence={"check": f"html.content:{node.tag}:{child.tag}"},
                                           fix="Move it outside or change the outer element."))
                    break
        allowed = only.get(node.tag)
        if allowed:
            for child in ctx.snap.kids(node.i):
                if child.tag not in allowed and not child.tag.startswith("x-") and is_exact(child) and not child.role:
                    out.append(ctx.finding("html.content-model", child, f"<{node.tag}> may contain only {', '.join(allowed[:3])}, not <{child.tag}>.",
                                           evidence={"check": f"html.content:{node.tag}:{child.tag}"}, fix="Wrap it in the right child element."))
                    break
        needed = parents.get(node.tag)
        if needed:
            parent = ctx.snap.get(node.p)
            while parent is not None and parent.tag == "x-component":
                parent = None
            if parent is not None and parent.tag != "body" and parent.tag not in needed and is_exact(parent) and not parent.tag.startswith("x-"):
                out.append(ctx.finding("html.content-model", node, f"<{node.tag}> must be a child of <{needed[0]}>.",
                                       evidence={"check": f"html.parent:{node.tag}"}, fix=f"Wrap it in <{needed[0]}>."))
    return out


def nesting_and_hidden(ctx: Ctx) -> List[UxFinding]:
    out: List[UxFinding] = []
    reported: Set[int] = set()
    for node in ctx.snap.nodes:
        if node.tag.startswith("x-") or "hidden" in node.flags:
            continue
        presentational = node.role and node.role in standards()["roles"] and standards()["roles"][node.role]["presentational"]
        if interactive(node) or presentational:
            if node.tag in ("a", "button"):
                pass  # covered by the content model
            else:
                for child in ctx.snap.descendants(node.i):
                    if child.i not in reported and interactive(child) and is_exact(child) and node.tag != "label" \
                            and not _unknown_between(ctx, node, child):
                        reported.add(child.i)
                        out.append(ctx.finding("a11y.nested-interactive", child,
                                               f"<{child.tag}> sits inside an interactive <{node.tag}>: assistive technology cannot reach it.",
                                               evidence={"check": f"aria.presentational:{node.role or node.tag}"},
                                               fix="Make them siblings."))
                        break
        if hidden_from_at(node) and is_exact(node):
            target = node if focusable(node) else next((d for d in ctx.snap.descendants(node.i) if focusable(d)), None)
            if target is not None:
                out.append(ctx.finding("a11y.aria-hidden-focusable", target,
                                       "A focusable element is inside aria-hidden content: keyboard focus lands on nothing.",
                                       evidence={"check": "aria.hidden-focusable"}, fix="Add tabindex=\"-1\"/inert or drop aria-hidden."))
    return out


# -- keyboard, states, fields ------------------------------------------------------------------------

_ANY_ARROW = r"startsWith\(\s*['\"]Arrow"
_KEY_NAMES = {" ": r"['\"] ['\"]|Space", "Enter": r"Enter", "Escape": r"Esc", "ArrowUp": rf"ArrowUp|['\"]Up['\"]|{_ANY_ARROW}",
              "ArrowDown": rf"ArrowDown|['\"]Down['\"]|{_ANY_ARROW}", "ArrowLeft": rf"ArrowLeft|['\"]Left['\"]|{_ANY_ARROW}",
              "ArrowRight": rf"ArrowRight|['\"]Right['\"]|{_ANY_ARROW}"}


def keyboard(ctx: Ctx) -> List[UxFinding]:
    table = behaviour()["keyboard"]
    out: List[UxFinding] = []
    for node in ctx.snap.nodes:
        role = node.role
        if role not in table or not is_custom_control(node) or "..." in node.at or "hidden" in node.flags:
            continue
        if "on:click" not in node.at and "tabindex" not in node.at:
            continue
        handler = _value(node, "on:keydown") or _value(node, "on:keyup") or _value(node, "on:keypress")
        if handler is None:
            if role in ("button", "link", "checkbox", "switch", "radio", "tab", "menuitem", "option", "slider"):
                keys = ", ".join("Space" if k == " " else k for k in table[role])
                out.append(ctx.finding("interaction.keyboard-pattern", node, f'role="{role}" has no keyboard handler ({keys}).',
                                       evidence={"check": f"keyboard:{role}:handler"}, fix="Use a native <button>, or handle the keys."))
            continue
        if not re.search(r"['\"](Enter| |Escape|Arrow\w+|Home|End|Spacebar)['\"]|\.key", handler):
            continue
        missing = [k for k in table[role] if not re.search(_KEY_NAMES.get(k, k), handler)]
        if missing:
            keys = ", ".join("Space" if k == " " else k for k in missing)
            out.append(ctx.finding("interaction.keyboard-pattern", node, f'role="{role}" does not handle {keys}.',
                                   evidence={"check": f"keyboard:{role}:{missing[0]}", "missing": missing},
                                   fix="Follow the WAI-ARIA APG keyboard pattern or use the native element."))
    return out


def _has_evidence(node: Node, evidence: Iterable[str]) -> bool:
    """A state variant naming the state: ``disabled:``, ``aria-[invalid=true]:``, ``data-[state=checked]:``,
    also inside a conditional class string (``cn(on ? 'bg-accent' : 'hover:bg-accent')``)."""
    variants = [*node.states, *(v for c in node.states.get("conditional", ()) for v in split_variants(c)[0])]
    return any(wanted in variant for variant in variants for wanted in evidence)


def states(ctx: Ctx) -> List[UxFinding]:
    if not ctx.from_source:
        return []
    out: List[UxFinding] = []
    for node in ctx.snap.nodes:
        if "hidden" in node.flags or node.tag.startswith("x-") or not is_exact(node) or "..." in node.at or node.comp[:1].isupper():
            continue
        role = kind(node)
        if is_custom_control(node) and "on:click" in node.at:
            role = role if role in ("tab", "checkbox", "switch") else "clickable"
        styled = any(c.startswith(("bg-", "border", "text-")) for c in node.cls.split())
        for row in behaviour()["states"]:
            if row["kind"] != role or (role == "button" and not (styled and node.tag == "button")):
                continue
            when = row.get("when", "")
            if when == "disabled" and "disabled" not in node.at:
                continue
            if when == "aria-selected" and "aria-selected" not in node.at:
                continue
            if when == "aria-invalid" and "aria-invalid" not in node.at:
                continue
            if when == "custom-check" and node.tag == "input":
                continue
            if when == "outline-none":
                continue
            if row["state"] == "hover" and role == "link" and not styled:
                continue
            if _has_evidence(node, row["evidence"]) or (when == "disabled" and any(c.startswith("opacity") for c in node.cls.split())):
                continue
            state = row["state"]
            out.append(ctx.finding("interaction.state-coverage", node,
                                   f"Custom {role if role != 'clickable' else 'clickable element'} has no {state} style.",
                                   severity=row.get("severity"), confidence=0.6,
                                   evidence={"check": f"state:{row['kind']}:{state}"}, fix=f"Add a {state} variant."))
    return out


def _field_words(ctx: Ctx, node: Node) -> str:
    parts = [str(node.at.get(k, "")) for k in ("name", "id", "placeholder", "aria-label")]
    for label in ctx.names.labels_of(node):
        if ctx.snap.get(label) is not None:
            parts.append(subtree_words(ctx.snap, label)[0])
    return " | ".join(p for p in parts if p and not p.startswith("{"))


def fields(ctx: Ctx) -> List[UxFinding]:
    table = behaviour()["input_fields"]
    out: List[UxFinding] = []
    for node in ctx.snap.nodes:
        if node.tag not in _FIELD_TAGS or not is_exact(node) or "..." in node.at or "hidden" in node.flags:
            continue
        current = str(node.at.get("type", "text")).lower()
        if current in ("hidden", "submit", "button", "checkbox", "radio", "file", "range", "color") or current.startswith("{"):
            continue
        words = _field_words(ctx, node)
        if not words:
            continue
        for row in table:
            if not any(re.search(row["match"], part.strip(), re.I) for part in words.split(" | ")):
                continue
            missing: List[str] = []
            if row.get("type") and current == "text" and node.tag == "input":
                missing.append(f'type="{row["type"]}"')
            if row.get("autocomplete") and "autocomplete" not in node.at:
                missing.append(f'autocomplete="{row["autocomplete"]}"')
            if row.get("inputmode") and "inputmode" not in node.at and current in ("text", "password"):
                missing.append(f'inputmode="{row["inputmode"]}"')
            if missing:
                out.append(ctx.finding("forms.input-type", node, f"A {row['field']} field lacks {', '.join(missing)}.",
                                       evidence={"check": f"field:{row['field']}", "missing": missing},
                                       fix="The browser then offers the right keyboard and autofill."))
            break
    return out


def run(ctx: Ctx) -> List[UxFinding]:
    out: List[UxFinding] = []
    for family in (attribute_rows, aria, structure, nesting_and_hidden, keyboard, states, fields):
        out += family(ctx)
    return out
