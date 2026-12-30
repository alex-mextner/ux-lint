"""Project profiles: platform, density, design tokens, design-system components and balance choices.

WHAT THIS FILE IS
    ``load_profile(path, root)`` reads ``uxlint.profile.json`` (or returns the default WCAG 2.2 AA web
    profile), then resolves the project's design tokens from its CSS custom properties and Tailwind
    config, so source adapters can compute real colours and the token rules know what "a token" is.
    ``Profile.theme()`` is what the Tailwind resolver needs; ``Profile.digest`` is part of every cache key.

HOW IT'S REACHED
    ``check`` (``uxlint check --profile``), ``gates`` (catalog profile), the eval scorer.

INVARIANTS
    * Without project tokens the semantic names (``foreground``, ``muted-foreground`` …) get neutral
      stand-in colours for layout/prominence only; ``tokens_known`` is False and contrast on estimated
      screens is not judged.
    * The digest covers the resolved values (token file contents included), so editing ``global.css``
      invalidates cached results.
    * The loader only reads; it never writes into the project.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

from .tailwind import RGBA, Theme, css_color, hsl_rgba

SCHEMA = "agenttools.uxprofile/v1"
TARGET_PX = {"wcag-aa": 24.0, "wcag-aaa": 44.0, "apple": 44.0, "material": 48.0}
_DEFAULT_TARGET = {"web": "wcag-aa", "ios": "apple", "android": "material"}
_NEUTRAL: Dict[str, str] = {
    "background": "#ffffff", "foreground": "#0a0a0a", "card": "#ffffff", "card-foreground": "#0a0a0a",
    "popover": "#ffffff", "popover-foreground": "#0a0a0a", "muted": "#f4f4f5", "muted-foreground": "#71717a",
    "primary": "#18181b", "primary-foreground": "#fafafa", "secondary": "#f4f4f5", "secondary-foreground": "#18181b",
    "accent": "#f4f4f5", "accent-foreground": "#18181b", "destructive": "#dc2626", "destructive-foreground": "#fafafa",
    "border": "#e4e4e7", "input": "#e4e4e7", "ring": "#18181b",
}
_NEUTRAL_DARK = {**_NEUTRAL, "background": "#09090b", "foreground": "#fafafa", "card": "#09090b",
                 "card-foreground": "#fafafa", "popover": "#09090b", "popover-foreground": "#fafafa",
                 "muted": "#27272a", "muted-foreground": "#a1a1aa", "border": "#27272a", "input": "#27272a",
                 "primary": "#fafafa", "primary-foreground": "#18181b", "secondary": "#27272a",
                 "secondary-foreground": "#fafafa", "accent": "#27272a", "accent-foreground": "#fafafa"}


@dataclass(frozen=True)
class Component:
    """One design-system component: what it is and how big it renders."""

    kind: str
    height: Optional[float] = None
    sizes: Mapping[str, float] = field(default_factory=dict)  # size variant -> height
    wrapper: bool = False  # renders its children, adds no box (tooltip, provider)
    classes: str = ""  # base classes used for layout estimation
    named: bool = False  # provides its own accessible name (e.g. a dedicated CloseButton)


@dataclass(frozen=True)
class Profile:
    name: str = "default"
    platform: str = "web"
    density: str = "comfortable"
    viewport: Tuple[float, float] = (1280.0, 800.0)
    base_font: float = 16.0
    dark: bool = False
    colors_light: Mapping[str, RGBA] = field(default_factory=dict)
    colors_dark: Mapping[str, RGBA] = field(default_factory=dict)
    sizes: Mapping[str, float] = field(default_factory=dict)
    radii: Mapping[str, float] = field(default_factory=dict)
    tokens_known: bool = False
    semantic_tokens: bool = False  # palette/raw colours are violations when the project has tokens
    components: Mapping[str, Component] = field(default_factory=dict)
    replacements: Mapping[str, str] = field(default_factory=dict)  # native tag -> design-system component
    balance: Mapping[str, str] = field(default_factory=dict)
    disabled: Tuple[str, ...] = ()
    severity: Mapping[str, str] = field(default_factory=dict)
    skip: Tuple[str, ...] = ()
    token_files: Tuple[str, ...] = ()
    digest: str = "default"

    def theme(self, dark: Optional[bool] = None) -> Theme:
        is_dark = self.dark if dark is None else dark
        colors = self.colors_dark if is_dark and self.colors_dark else self.colors_light
        if not colors:
            colors = {k: css_color(v) for k, v in (_NEUTRAL_DARK if is_dark else _NEUTRAL).items()}  # type: ignore[misc]
        return Theme(colors=colors, sizes=self.sizes, radii=self.radii, width=self.viewport[0], dark=is_dark)

    def choice(self, key: str, default: str = "") -> str:
        return str(self.balance.get(key, default))

    @property
    def target_px(self) -> float:
        standard = self.choice("target_size", _DEFAULT_TARGET.get(self.platform, "wcag-aa"))
        return TARGET_PX.get(standard, 24.0)

    @property
    def target_standard(self) -> str:
        return self.choice("target_size", _DEFAULT_TARGET.get(self.platform, "wcag-aa"))


# -- token sources ----------------------------------------------------------------------------------


def _css_blocks(text: str) -> List[Tuple[str, str]]:
    """(selector, body) of every innermost rule block, comments removed."""
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    out: List[Tuple[str, str]] = []
    for m in re.finditer(r"([^{};]+)\{([^{}]*)\}", text):
        out.append((m.group(1).strip(), m.group(2)))
    return out


def css_variables(text: str) -> Tuple[Dict[str, str], Dict[str, str]]:
    """Custom properties of the light (:root) and dark (.dark) rules."""
    light: Dict[str, str] = {}
    dark: Dict[str, str] = {}
    for selector, body in _css_blocks(text):
        names = [s.strip() for s in selector.split(",")]
        is_dark = any(s in (".dark", "[data-theme='dark']", '[data-theme="dark"]', ".theme-dark") for s in names)
        is_light = any(s in (":root", ".light", ".theme-light", "html") for s in names)
        if not (is_dark or is_light):
            continue
        for decl in body.split(";"):
            name, sep, value = decl.partition(":")
            name = name.strip()
            if sep and name.startswith("--"):
                (dark if is_dark else light)[name[2:]] = value.strip()
    return light, dark


_HSL_CHANNELS = re.compile(r"^(-?\d*\.?\d+)\s+(\d*\.?\d+)%\s+(\d*\.?\d+)%(?:\s*/\s*(\d*\.?\d+%?))?$")


def _resolve_var(value: str, variables: Mapping[str, str], depth: int = 0) -> Optional[RGBA]:
    value = value.strip()
    if depth > 6 or not value:
        return None
    channels = _HSL_CHANNELS.match(value)
    if channels:
        alpha = channels.group(4)
        a = 1.0 if alpha is None else float(alpha.rstrip("%")) / (100.0 if alpha.endswith("%") else 1.0)
        return hsl_rgba(float(channels.group(1)), float(channels.group(2)) / 100, float(channels.group(3)) / 100, a)
    wrapped = re.match(r"^hsl\(\s*var\(--([\w-]+)\)\s*(?:/\s*([\d.]+%?))?\s*\)$", value)
    if wrapped:
        found = _resolve_var(variables.get(wrapped.group(1), ""), variables, depth + 1)
        if found and wrapped.group(2):
            a = float(wrapped.group(2).rstrip("%")) / (100.0 if wrapped.group(2).endswith("%") else 1.0)
            return (found[0], found[1], found[2], a)
        return found
    ref = re.match(r"^var\(--([\w-]+)(?:\s*,\s*(.*))?\)$", value)
    if ref:
        found = _resolve_var(variables.get(ref.group(1), ""), variables, depth + 1)
        return found if found else _resolve_var(ref.group(2) or "", variables, depth + 1)
    return css_color(value)


def js_object(text: str, start: int) -> Tuple[Dict[str, Any], int]:
    """Parse a JS object literal starting at ``{``: string/nested-object values, other values skipped."""
    out: Dict[str, Any] = {}
    i = start + 1
    n = len(text)
    key_re = re.compile(r"\s*(?://[^\n]*\n\s*|/\*.*?\*/\s*)*(?:(['\"])(.*?)\1|([A-Za-z_$][\w$-]*))\s*:", re.S)
    while i < n:
        m = key_re.match(text, i)
        if not m:
            end = i
            while end < n and text[end] not in "},":
                end += 1
            if end < n and text[end] == ",":
                i = end + 1
                continue
            return out, end + 1
        key = m.group(2) if m.group(1) else m.group(3)
        i = m.end()
        while i < n and text[i] in " \t\r\n":
            i += 1
        if i < n and text[i] == "{":
            out[key], i = js_object(text, i)
        elif i < n and text[i] in "'\"`":
            quote = text[i]
            j = text.find(quote, i + 1)
            out[key] = text[i + 1:j]
            i = j + 1
        else:  # expression: skip to the next top-level comma or closing brace
            depth = 0
            while i < n:
                c = text[i]
                if c in "([{":
                    depth += 1
                elif c in ")]}":
                    if depth == 0:
                        break
                    depth -= 1
                elif c == "," and depth == 0:
                    break
                i += 1
        while i < n and text[i] in " \t\r\n":
            i += 1
        if i < n and text[i] == ",":
            i += 1
        elif i < n and text[i] == "}":
            return out, i + 1
    return out, n


def _config_section(text: str, name: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for m in re.finditer(rf"(?<![\w-]){name}\s*:\s*\{{", text):
        section, _ = js_object(text, m.end() - 1)
        out.update(section)
    return out


def _flatten(colors: Mapping[str, Any], prefix: str = "") -> Dict[str, str]:
    out: Dict[str, str] = {}
    for key, value in colors.items():
        name = prefix if key == "DEFAULT" else f"{prefix}-{key}" if prefix else key
        if isinstance(value, dict):
            out.update(_flatten(value, name))
        elif isinstance(value, str):
            out[name] = value
    return out


def _px_value(value: str, variables: Mapping[str, str]) -> Optional[float]:
    value = value.strip()
    calc = re.match(r"^calc\(var\(--([\w-]+)\)\s*([+-])\s*(\d*\.?\d+)px\)$", value)
    if calc:
        base = _px_value(variables.get(calc.group(1), ""), variables)
        return None if base is None else base + (1 if calc.group(2) == "+" else -1) * float(calc.group(3))
    ref = re.match(r"^var\(--([\w-]+)\)$", value)
    if ref:
        return _px_value(variables.get(ref.group(1), ""), variables)
    m = re.match(r"^(\d*\.?\d+)(px|rem)$", value)
    return None if not m else float(m.group(1)) * (16.0 if m.group(2) == "rem" else 1.0)


def load_tokens(root: Path, css_files: List[str], tailwind_config: Optional[str]) -> Dict[str, Any]:
    light_vars: Dict[str, str] = {}
    dark_vars: Dict[str, str] = {}
    blobs: List[bytes] = []
    for rel in css_files:
        path = root / rel
        if path.is_file():
            data = path.read_bytes()
            blobs.append(data)
            light, dark = css_variables(data.decode("utf-8", "replace"))
            light_vars.update(light)
            dark_vars.update(dark)
    merged_dark = {**light_vars, **dark_vars}
    names: Dict[str, str] = {name: f"var(--{name})" for name in light_vars}
    sizes: Dict[str, float] = {}
    radii: Dict[str, float] = {}
    if tailwind_config and (root / tailwind_config).is_file():
        data = (root / tailwind_config).read_bytes()
        blobs.append(data)
        text = data.decode("utf-8", "replace")
        names.update(_flatten(_config_section(text, "colors")))
        for section in ("width", "maxWidth", "minWidth", "height", "spacing"):
            for key, value in _config_section(text, section).items():
                px = _px_value(value, light_vars) if isinstance(value, str) else None
                if px is not None:
                    sizes[key] = px
        for key, value in _config_section(text, "borderRadius").items():
            px = _px_value(value, light_vars) if isinstance(value, str) else None
            if px is not None:
                radii["" if key == "DEFAULT" else key] = px
    colors_light = {n: c for n, c in ((n, _resolve_var(v, light_vars)) for n, v in names.items()) if c}
    colors_dark = {n: c for n, c in ((n, _resolve_var(v, merged_dark)) for n, v in names.items()) if c} if dark_vars else {}
    return {"light": colors_light, "dark": colors_dark, "sizes": sizes, "radii": radii,
            "digest": hashlib.sha256(b"\0".join(blobs)).hexdigest()[:16], "found": bool(blobs)}


def profile_from_dict(raw: Mapping[str, Any], root: Optional[Path]) -> Profile:
    if raw.get("schema", SCHEMA) != SCHEMA:
        raise ValueError(f"not a {SCHEMA} profile: {raw.get('schema')!r}")
    tokens = raw.get("tokens") or {}
    css_files = list(tokens.get("css") or ())
    config = tokens.get("tailwind_config")
    loaded = load_tokens(root, css_files, config) if root is not None and (css_files or config) else None
    components = {name: Component(**{k: v for k, v in spec.items()}) for name, spec in (raw.get("components") or {}).items()}
    viewport = raw.get("viewport") or {}
    rules = raw.get("rules") or {}
    blob = json.dumps(raw, sort_keys=True) + (loaded["digest"] if loaded else "")
    return Profile(
        name=str(raw.get("name", "custom")), platform=str(raw.get("platform", "web")),
        density=str(raw.get("density", "comfortable")),
        viewport=(float(viewport.get("w", 1280)), float(viewport.get("h", 800))),
        base_font=float(raw.get("base_font_px", 16)), dark=str(raw.get("theme", "light")) == "dark",
        colors_light=loaded["light"] if loaded else {}, colors_dark=loaded["dark"] if loaded else {},
        sizes={**(loaded["sizes"] if loaded else {}), **{k: float(v) for k, v in (tokens.get("sizes") or {}).items()}},
        radii=loaded["radii"] if loaded else {},
        tokens_known=bool(loaded and loaded["light"]), semantic_tokens=bool(raw.get("semantic_tokens", False)),
        components=components, replacements=dict(raw.get("replacements") or {}),
        balance=dict(raw.get("balance") or {}), disabled=tuple(rules.get("disable") or ()),
        severity=dict(rules.get("severity") or {}), skip=tuple(raw.get("skip") or ()),
        token_files=tuple(css_files + ([config] if config else [])),
        digest=hashlib.sha256(blob.encode()).hexdigest()[:16],
    )


def load_profile(path: Optional[Path] = None, root: Optional[Path] = None) -> Profile:
    if path is None and root is not None and (root / "uxlint.profile.json").is_file():
        path = root / "uxlint.profile.json"
    if path is None:
        return Profile()
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return profile_from_dict(raw, root if root is not None else Path(path).parent)
