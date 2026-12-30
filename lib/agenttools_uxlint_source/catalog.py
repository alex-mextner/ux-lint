"""Enumerate every table check, each with a generated bad fixture and the matching good one.

WHAT THIS FILE IS
    One ``Check`` per requirement row expansion: (element rule), (ARIA role, attribute), (element,
    role), (content-model parent, child), (widget role, key), (field kind), (target kind, platform),
    (phrase, context), (token property). ``uxlint coverage`` counts these; ``uxlint eval prove``
    renders each pair as JSX and HTML and runs the engine on both. A pair proves the check is wired and
    discriminates; it does not prove the requirement is useful on real code.

HOW IT'S REACHED
    ``coverage`` and ``eval.prove``.

INVARIANTS
    * The bad and good fixtures differ only in the thing the check names.
    * Only concrete WAI-ARIA core roles are expanded (DPub ``doc-*`` and ``graphics-*`` are validated
      at run time but not counted, they almost never appear).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union

from .checks_elements import behaviour, element_rows, standards
from .checks_ux import phrases

VOID = frozenset(("area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track", "wbr"))
_JSX_NAMES = {"class": "className", "for": "htmlFor", "tabindex": "tabIndex", "autofocus": "autoFocus",
              "autocomplete": "autoComplete", "inputmode": "inputMode", "accesskey": "accessKey", "autoplay": "autoPlay",
              "http-equiv": "httpEquiv", "on:click": "onClick", "on:keydown": "onKeyDown", "on:paste": "onPaste",
              "on:contextmenu": "onContextMenu", "on:pointerdown": "onPointerDown"}


@dataclass
class N:
    tag: str
    attrs: Dict[str, Any] = field(default_factory=dict)
    children: List[Union["N", str]] = field(default_factory=list)


@dataclass
class Fixture:
    tree: Optional[N] = None
    code: str = ""  # extra module code (messages, handlers)


@dataclass
class Check:
    id: str
    table: str
    rule: str
    bad: Fixture
    good: Fixture
    profile: str = "default"
    html: bool = True  # the HTML rendering can express it


def el(tag: str, *children: Union[N, str], **attrs: Any) -> N:
    return N(tag, {k.replace("_", "-") if k.startswith(("aria_", "data_")) else k: v for k, v in attrs.items()},
             list(children))


def _render(node: Union[N, str], jsx: bool) -> str:
    if isinstance(node, str):
        return node
    parts = [node.tag]
    for name, value in node.attrs.items():
        key = _JSX_NAMES.get(name, name) if jsx else name.replace("on:", "on")
        if name.startswith("on:"):
            parts.append(f"{key}={{{value}}}" if jsx else f'{key}="{_escape(value)}"')
        elif name == "style":
            if jsx:
                decls = ", ".join(f"{k}: '{v}'" for k, v in value.items())
                parts.append(f"style={{{{ {decls} }}}}")
            else:
                css = "; ".join(f"{_dash(k)}: {v}" for k, v in value.items())
                parts.append(f'style="{css}"')
        elif value is True:
            parts.append(key)
        else:
            parts.append(f'{key}="{_escape(value)}"')
    head = " ".join(parts)
    if node.tag in VOID:
        return f"<{head} />"
    return f"<{head}>" + "".join(_render(c, jsx) for c in node.children) + f"</{node.tag}>"


def _escape(value: Any) -> str:
    return str(value).replace("&", "&amp;").replace('"', "&quot;")


def _dash(name: str) -> str:
    return "".join("-" + c.lower() if c.isupper() else c for c in name)


def render_jsx(fx: Fixture) -> str:
    body = f"<>{_render(fx.tree, True)}</>" if fx.tree is not None else "<div />"
    return f"const f = () => {{}};\n{fx.code}\nexport function Fixture() {{\n  return {body};\n}}\n"


def render_html(fx: Fixture) -> str:
    return _render(fx.tree, False) if fx.tree is not None else "<div></div>"


# -- enumeration ----------------------------------------------------------------------------------------


def core_roles() -> List[str]:
    roles = standards()["roles"]
    return sorted(r for r, s in roles.items() if not s["abstract"] and not r.startswith(("doc-", "graphics-")))


def _attr_value(name: str) -> str:
    spec = standards()["attrs"][name]
    if spec.get("values"):
        return spec["values"][0]
    return {"boolean": "true", "int": "1", "integer": "1", "decimal": "1.5"}.get(spec["type"], "x")


def _aria_checks() -> List[Check]:
    std = standards()
    roles, attrs, elements = std["roles"], std["attrs"], std["elements"]
    out: List[Check] = []
    local = [a for a, s in attrs.items() if not s["global"]]
    for role in core_roles():
        spec = roles[role]
        refused = [a for a in local if a not in spec["allowed"] and a not in spec["required"]] + list(spec["prohibited"])
        for attr in sorted(set(refused)):
            if attr not in attrs:
                continue
            base = {"role": role, "aria-label": "x"} if "aria-label" not in spec["prohibited"] else {"role": role}
            out.append(Check(f"aria.attr:{role}:{attr}", "aria-attribute", "a11y.aria-attr-not-allowed",
                             Fixture(N("div", {**base, attr: _attr_value(attr)}, ["x"])), Fixture(N("div", base, ["x"]))))
        for attr in spec["required"]:
            good = {"role": role, "tabindex": "0", "aria-label": "x", **{a: _attr_value(a) for a in spec["required"]}}
            bad = {k: v for k, v in good.items() if k != attr}
            out.append(Check(f"aria.required:{role}:{attr}", "aria-required", "a11y.aria-required-attr",
                             Fixture(N("div", bad, ["x"])), Fixture(N("div", good, ["x"]))))
        if spec["context"]:
            out.append(Check(f"aria.context:{role}", "aria-context", "a11y.aria-required-context",
                             Fixture(el("div", el("div", "x", role=role, aria_label="x"))),
                             Fixture(el("div", el("div", "x", role=role, aria_label="x"), role=spec["context"][0]))))
        if spec["owned"]:
            out.append(Check(f"aria.owned:{role}", "aria-owned", "a11y.aria-required-owned",
                             Fixture(el("div", el("div", "x"), role=role, aria_label="x")),
                             Fixture(el("div", el("div", "x", role=spec["owned"][-1]), role=role, aria_label="x"))))
        if spec["nameRequired"]:
            out.append(Check(f"aria.name:{role}", "aria-name", "a11y.name-required",
                             Fixture(N("div", {"role": role, "tabindex": "0"})),
                             Fixture(N("div", {"role": role, "tabindex": "0", "aria-label": "Named"}))))
        if spec["presentational"]:
            out.append(Check(f"aria.presentational:{role}", "aria-presentational", "a11y.nested-interactive",
                             Fixture(el("div", el("button", "x"), role=role, aria_label="x")),
                             Fixture(el("div", "x", role=role, aria_label="x"))))
    for name, spec in sorted(attrs.items()):
        if spec.get("values") or spec["type"] in ("boolean", "int", "integer", "decimal"):
            out.append(Check(f"aria.value:{name}", "aria-value", "a11y.aria-invalid-value",
                             Fixture(N("div", {name: "bogus"}, ["x"])), Fixture(N("div", {name: _attr_value(name)}, ["x"]))))
    skip = {"html", "head", "body", "title", "base", "script", "style", "template", "noscript", "frame", "frameset"}
    for tag, spec in sorted(elements.items()):
        allowed = spec["roles"]
        if allowed is True or tag in skip:
            continue
        attrs_: Dict[str, Any] = {}
        if tag == "a":
            attrs_ = {"href": "/x"}
            allowed = spec.get("variants", {}).get("href", {}).get("roles", allowed)
        elif tag == "input":
            attrs_ = {"type": "color"}
            allowed = spec.get("variants", {}).get("noRoles", {}).get("roles", False)
        elif tag == "img":
            attrs_ = {"alt": ""}
        for role in core_roles():
            if roles[role]["abstract"] or (allowed is not False and role in allowed):
                continue
            implicit = _implicit(tag, attrs_)
            if role == implicit:
                continue
            content = [] if tag in VOID else ["x"]
            out.append(Check(f"aria.element-role:{tag}:{role}", "element-role", "a11y.aria-role-not-allowed",
                             Fixture(N(tag, {**attrs_, "role": role}, list(content))),
                             Fixture(N("div", {"role": role}, ["x"])), html=tag not in ("meta", "link")))
    return out


def _implicit(tag: str, attrs: Mapping[str, Any]) -> str:
    from .meaning import kind
    from .snapshot import Node

    found = kind(Node(i=0, p=-1, tag=tag, at=dict(attrs)))
    return "img" if found == "image" else found


def _element_row_checks() -> List[Check]:
    examples: Dict[str, Tuple[Fixture, Fixture]] = {
        "img-alt": (Fixture(el("img", src="a.png")), Fixture(el("img", src="a.png", alt="Chart"))),
        "iframe-title": (Fixture(el("iframe", src="/x")), Fixture(el("iframe", src="/x", title="Preview"))),
        "html-lang": (Fixture(el("html", el("div", "x"))), Fixture(el("html", el("div", "x"), lang="en"))),
        "positive-tabindex": (Fixture(el("button", "x", tabindex="3")), Fixture(el("button", "x", tabindex="0"))),
        "autofocus": (Fixture(el("input", aria_label="q", autofocus=True)), Fixture(el("input", aria_label="q"))),
        "accesskey": (Fixture(el("button", "x", accesskey="s")), Fixture(el("button", "x"))),
        "zoom-disabled": (Fixture(el("meta", name="viewport", content="width=device-width, user-scalable=no")),
                          Fixture(el("meta", name="viewport", content="width=device-width"))),
        "meta-refresh": (Fixture(el("meta", content="5", **{"http-equiv": "refresh"})), Fixture(el("meta", content="5", name="x"))),
        "target-blank-rel": (Fixture(el("a", "Docs", href="/d", target="_blank")),
                             Fixture(el("a", "Docs", href="/d", target="_blank", rel="noopener noreferrer"))),
        "href-hash": (Fixture(el("a", "Open menu", href="#")), Fixture(el("a", "Open menu", href="/menu"))),
        "link-no-href": (Fixture(el("a", "Save draft", **{"on:click": "f"})), Fixture(el("button", "Save draft", **{"on:click": "f"}, type="button"))),
        "implicit-submit": (Fixture(el("form", el("button", "Add row", **{"on:click": "f"}))),
                            Fixture(el("form", el("button", "Add row", type="button", **{"on:click": "f"})))),
        "paste-blocked": (Fixture(el("input", aria_label="code", **{"on:paste": "(e) => e.preventDefault()"})),
                          Fixture(el("input", aria_label="code"))),
        "context-menu-blocked": (Fixture(el("div", "x", **{"on:contextmenu": "(e) => e.preventDefault()"})), Fixture(el("div", "x"))),
        "password-autocomplete-off": (Fixture(el("input", type="password", autocomplete="off", aria_label="Password")),
                                      Fixture(el("input", type="password", autocomplete="current-password", aria_label="Password"))),
        "svg-img-name": (Fixture(el("svg", role="img")), Fixture(el("svg", role="img", aria_label="Logo"))),
        "table-headers": (Fixture(el("table", el("tbody", el("tr", el("td", "1"))))),
                          Fixture(el("table", el("tbody", el("tr", el("th", "Name"), el("td", "1")))))),
        "fieldset-legend": (Fixture(el("fieldset", el("input", aria_label="a"))),
                            Fixture(el("fieldset", el("legend", "Address"), el("input", aria_label="a")))),
        "video-captions": (Fixture(el("video", el("source", src="a.mp4"), controls=True)),
                           Fixture(el("video", el("track", kind="captions"), controls=True))),
        "autoplay-sound": (Fixture(el("video", el("track", kind="captions"), autoplay=True)),
                           Fixture(el("video", el("track", kind="captions"), autoplay=True, muted=True))),
        "marquee": (Fixture(el("marquee", "News")), Fixture(el("p", "News"))),
        "heading-empty": (Fixture(el("h2")), Fixture(el("h2", "Billing"))),
        "autocomplete-off-personal": (Fixture(el("input", type="email", autocomplete="off", aria_label="Email")),
                                      Fixture(el("input", type="email", autocomplete="email", aria_label="Email"))),
    }
    out = []
    for row in element_rows():
        bad, good = examples[row["id"]]
        out.append(Check(f"element:{row['id']}", "element", row["rule"], bad, good))
    return out


def _content_checks() -> List[Check]:
    model = behaviour()["content_model"]
    out: List[Check] = []
    for parent, children in model["forbidden"].items():
        for child in children:
            if parent in ("a", "button") and child not in ("a", "button", "details", "label", "input", "select", "textarea"):
                continue
            node = N(child, {}, []) if child in VOID else N(child, {}, ["x"])
            out.append(Check(f"html.content:{parent}:{child}", "content-model", "html.content-model",
                             Fixture(N(parent, {}, [node])), Fixture(N("div", {}, [node]))))
    for parent, allowed in model["only"].items():
        good_child = allowed[0]
        out.append(Check(f"html.content:{parent}:div", "content-only", "html.content-model",
                         Fixture(el(parent, el("div", "x"))), Fixture(el(parent, el(good_child, "x")))))
    for child, parents in model["parents"].items():
        wrong = "section" if "div" in parents else "div"
        out.append(Check(f"html.parent:{child}", "content-parent", "html.content-model",
                         Fixture(el(wrong, el(child, "x"))), Fixture(el(parents[0], el(child, "x")))))
    out.append(Check("html.duplicate-id", "content-model", "a11y.duplicate-id",
                     Fixture(el("div", el("p", "a", id="x"), el("p", "b", id="x"))),
                     Fixture(el("div", el("p", "a", id="x"), el("p", "b", id="y")))))
    out.append(Check("aria.hidden-focusable", "content-model", "a11y.aria-hidden-focusable",
                     Fixture(el("div", el("button", "x"), aria_hidden="true")), Fixture(el("div", el("button", "x")))))
    return out


_KEY_LITERAL = {" ": "' '"}


def _keyboard_checks() -> List[Check]:
    out: List[Check] = []
    for role, keys in behaviour()["keyboard"].items():
        for key in keys:
            others = [k for k in keys if k != key]
            body = " || ".join(f"e.key === '{k}'" for k in others) or "e.key === 'F13'"
            full = " || ".join(f"e.key === '{k}'" for k in keys)
            attrs = {"role": role, "tabindex": "0", "aria-label": "x", "on:click": "f"}
            out.append(Check(f"keyboard:{role}:{key}", "keyboard", "interaction.keyboard-pattern",
                             Fixture(N("div", {**attrs, "on:keydown": f"(e) => {{ if ({body}) f(); }}"}, ["x"])),
                             Fixture(N("div", {**attrs, "on:keydown": f"(e) => {{ if ({full}) f(); }}"}, ["x"])), html=False))
    return out


def _state_checks() -> List[Check]:
    pairs: Dict[Tuple[str, str], Tuple[N, N]] = {
        ("button", "hover"): (el("button", "Save", **{"class": "bg-primary text-white"}), el("button", "Save", **{"class": "bg-primary text-white hover:bg-primary/90"})),
        ("button", "disabled"): (el("button", "Save", disabled=True, **{"class": "border hover:bg-muted"}),
                                 el("button", "Save", disabled=True, **{"class": "border hover:bg-muted disabled:opacity-50"})),
        ("link", "hover"): (el("a", "Docs", href="/d", **{"class": "text-primary"}), el("a", "Docs", href="/d", **{"class": "text-primary hover:underline"})),
        ("textbox", "disabled"): (el("input", disabled=True, aria_label="x", **{"class": "border"}),
                                  el("input", disabled=True, aria_label="x", **{"class": "border disabled:opacity-50"})),
        ("textbox", "invalid"): (el("input", aria_invalid="true", aria_label="x", **{"class": "border"}),
                                 el("input", aria_invalid="true", aria_label="x", **{"class": "border aria-[invalid=true]:border-destructive"})),
        ("tab", "selected"): (el("button", "A", role="tab", aria_selected="true", **{"class": "px-2 hover:bg-muted"}),
                              el("button", "A", role="tab", aria_selected="true", **{"class": "px-2 hover:bg-muted aria-selected:font-bold"})),
        ("checkbox", "checked"): (el("div", "x", role="checkbox", aria_checked="true", tabindex="0", aria_label="x"),
                                  el("div", "x", role="checkbox", aria_checked="true", tabindex="0", aria_label="x", **{"class": "aria-checked:bg-primary"})),
        ("switch", "checked"): (el("div", "x", role="switch", aria_checked="true", tabindex="0", aria_label="x"),
                                el("div", "x", role="switch", aria_checked="true", tabindex="0", aria_label="x", **{"class": "aria-checked:bg-primary"})),
        ("clickable", "hover"): (el("div", "Open", tabindex="0", **{"on:click": "f", "class": "border p-2"}),
                                 el("div", "Open", tabindex="0", **{"on:click": "f", "class": "border p-2 hover:bg-muted"})),
    }
    out = []
    for row in behaviour()["states"]:
        key = (row["kind"], row["state"])
        if key in pairs:
            bad, good = pairs[key]
            out.append(Check(f"state:{row['kind']}:{row['state']}", "states", "interaction.state-coverage", Fixture(bad), Fixture(good)))
    return out


def _field_checks() -> List[Check]:
    names = {"email": "email", "phone": "phone", "url": "url", "new-password": "newPassword", "current-password": "password",
             "one-time-code": "otp", "given-name": "firstName", "family-name": "lastName", "name": "fullName",
             "username": "username", "organization": "company", "street-address": "street", "postal-code": "zip",
             "country": "country", "cc-number": "cardNumber", "cc-exp": "expiry", "cc-csc": "cvc", "search": "search"}
    out = []
    for row in behaviour()["input_fields"]:
        props = [p for p in ("type", "autocomplete", "inputmode") if row.get(p)]
        good = {"name": names[row["field"]], "aria-label": names[row["field"]], **{p: row[p] for p in props}}
        for prop in props:
            bad = {k: v for k, v in good.items() if k != prop}
            out.append(Check(f"field:{row['field']}:{prop}", "input-field", "forms.input-type",
                             Fixture(N("input", bad)), Fixture(N("input", good))))
    return out


def _target_checks() -> List[Check]:
    sizes = {"wcag-aa": ("h-5 w-5", "h-6 w-6"), "wcag-aaa": ("h-10 w-10", "h-11 w-11"),
             "apple": ("h-10 w-10", "h-11 w-11"), "material": ("h-11 w-11", "h-12 w-12")}
    markup = {
        "button": lambda c: el("button", el("svg"), aria_label="x", **{"class": c}),
        "link": lambda c: el("a", el("svg"), href="/x", aria_label="x", **{"class": c}),
        "checkbox": lambda c: el("div", role="checkbox", aria_checked="false", tabindex="0", aria_label="x", **{"class": c}),
        "radio": lambda c: el("div", role="radio", aria_checked="false", tabindex="0", aria_label="x", **{"class": c}),
        "switch": lambda c: el("button", role="switch", aria_checked="false", aria_label="x", **{"class": c}),
        "tab": lambda c: el("button", role="tab", aria_label="x", **{"class": c}),
        "menuitem": lambda c: el("button", role="menuitem", aria_label="x", **{"class": c}),
        "menuitemcheckbox": lambda c: el("button", role="menuitemcheckbox", aria_checked="false", aria_label="x", **{"class": c}),
        "menuitemradio": lambda c: el("button", role="menuitemradio", aria_checked="false", aria_label="x", **{"class": c}),
        "option": lambda c: el("button", role="option", aria_selected="false", aria_label="x", **{"class": c}),
        "combobox": lambda c: el("button", role="combobox", aria_expanded="false", aria_controls="x", aria_label="x", **{"class": c}),
        "slider": lambda c: el("div", role="slider", aria_valuenow="1", tabindex="0", aria_label="x", **{"class": c}),
        "textbox": lambda c: el("input", aria_label="x", **{"class": c}),
        "searchbox": lambda c: el("input", type="search", aria_label="x", **{"class": c}),
        "spinbutton": lambda c: el("input", type="number", aria_label="x", **{"class": c}),
        "treeitem": lambda c: el("button", role="treeitem", aria_label="x", **{"class": c}),
        "separator": lambda c: el("div", role="separator", aria_valuenow="50", tabindex="0", aria_label="x", **{"class": c}),
        "drag-handle": lambda c: el("div", aria_label="Resize", **{"on:pointerdown": "f", "class": c}),
    }
    out = []
    for kind_ in behaviour()["target_kinds"]:
        for standard, (small, big) in sizes.items():
            bad_cls = "w-1" if kind_ == "drag-handle" else small
            out.append(Check(f"target:{kind_}:{standard}", "target-size", "a11y.target-size",
                             Fixture(markup[kind_](bad_cls)), Fixture(markup[kind_](big)), profile=f"target:{standard}"))
    return out


def _wording_checks() -> List[Check]:
    table = phrases()
    out: List[Check] = []
    for phrase in table["generic_link"]:
        out.append(Check(f"word:generic_link:{phrase}", "wording", "copy.generic-link",
                         Fixture(el("a", phrase, href="/x")), Fixture(el("a", "Invoice settings", href="/x"))))
    for phrase in table["vague_action"]:
        out.append(Check(f"word:vague_action:{phrase}", "wording", "copy.vague-action",
                         Fixture(el("button", phrase)), Fixture(el("button", "Delete project"))))
    for phrase in table["generic_error"]:
        out.append(Check(f"word:generic_error:{phrase}", "wording", "copy.generic-error",
                         Fixture(code=f"const g = () => toast.error('{phrase.capitalize()}');"),
                         Fixture(code="const g = () => toast.error('Could not save invoice.pdf: the disk is full');"),
                         html=False))
    for phrase in table["filler"]:
        out.append(Check(f"word:filler:{phrase}", "wording", "copy.filler",
                         Fixture(el("p", f"{phrase.upper() if phrase in ('todo', 'fixme', 'tbd', 'xxx') else phrase} here")),
                         Fixture(el("p", "Your invoices appear here"))))
    for name in table["platform_keys"]:
        if table["platform_keys"][name]:
            out.append(Check(f"word:platform-modifier:{name}", "wording", "copy.platform-modifier",
                             Fixture(el("span", f"{name}K")), Fixture(el("span", "Search"))))
    out.append(Check("word:ellipsis", "wording", "copy.ellipsis", Fixture(el("p", "Loading...")), Fixture(el("p", "Loading…"))))
    out.append(Check("word:all-caps", "wording", "copy.all-caps", Fixture(el("p", "DANGER ZONE HERE")), Fixture(el("p", "Danger zone here"))))
    for noun in ("items", "files", "results", "tokens", "errors", "changes", "comments", "users", "elements", "rows"):
        out.append(Check(f"word:plural:{noun}", "wording", "copy.plural",
                         Fixture(N("p", {}, ["{count} " + noun])), Fixture(N("p", {}, ["{countLabel(count)}"])), html=False))
    return out


def _token_checks() -> List[Check]:
    out: List[Check] = []
    spacing = ("p", "px", "py", "pt", "pr", "pb", "pl", "m", "mx", "my", "mt", "mr", "mb", "ml", "gap", "gap-x", "gap-y",
               "space-x", "space-y", "top", "right", "bottom", "left", "inset")
    for prop in spacing:
        out.append(Check(f"token:{prop}:arbitrary", "design-token", "ds.arbitrary-value",
                         Fixture(el("div", "x", **{"class": f"{prop}-[13px]"})), Fixture(el("div", "x", **{"class": f"{prop}-3"}))))
    colors = ("bg", "text", "border", "ring", "fill", "stroke", "from", "via", "to", "outline", "shadow", "decoration",
              "accent", "caret", "divide")
    for prefix in colors:
        out.append(Check(f"token:{prefix}:raw", "design-token", "ds.raw-color",
                         Fixture(el("div", "x", **{"class": f"{prefix}-[#1a2b3c]"})),
                         Fixture(el("div", "x", **{"class": f"{prefix}-primary"}))))
        out.append(Check(f"token:{prefix}:palette", "design-token", "ds.palette-color",
                         Fixture(el("div", "x", **{"class": f"{prefix}-red-500"})),
                         Fixture(el("div", "x", **{"class": f"{prefix}-destructive"})), profile="semantic"))
    for prop in ("color", "background", "backgroundColor", "borderColor", "fill", "stroke", "outlineColor", "boxShadow"):
        out.append(Check(f"token:{prop}:style", "design-token", "ds.raw-color",
                         Fixture(el("div", "x", style={prop: "#1a2b3c"})), Fixture(el("div", "x", style={prop: "var(--primary)"}))))
    out.append(Check("token:z:arbitrary", "design-token", "ds.z-index",
                     Fixture(el("div", "x", **{"class": "z-[999]"})), Fixture(el("div", "x", **{"class": "z-50"}))))
    out.append(Check("token:z:style", "design-token", "ds.z-index",
                     Fixture(el("div", "x", style={"zIndex": "9999"})), Fixture(el("div", "x", style={"zIndex": "10"}))))
    for tag, component in (("button", "Button"), ("input", "Input"), ("select", "Select"), ("textarea", "Textarea")):
        out.append(Check(f"reuse:{tag}", "component-reuse", "ds.component-reuse",
                         Fixture(el(tag, aria_label="x")), Fixture(el("div", "x")), profile="reuse"))
    return out


def checks() -> List[Check]:
    return (_element_row_checks() + _aria_checks() + _content_checks() + _keyboard_checks() + _state_checks()
            + _field_checks() + _target_checks() + _wording_checks() + _token_checks())
