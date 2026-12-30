"""Tailwind utility classes -> computed-style properties, without running Tailwind.

WHAT THIS FILE IS
    ``resolve(classes, theme)`` turns a class string into the style keys the UI graph uses (``fs``,
    ``col``, ``bg``, padding, sizes, flex/grid, borders …) plus the classes of each state variant
    (``hover``, ``focus-visible``, ``disabled`` …). It covers the utilities that decide layout,
    typography, colour and state; an unknown utility is ignored, never guessed. ``split_variants`` and
    ``color_of`` are also used by the design-token and state rules.

HOW IT'S REACHED
    ``adapters.jsx`` and ``adapters.html`` (estimated styles), ``checks_tokens`` (class analysis).

INVARIANTS
    * Lengths are CSS px; percentages are ``("pct", x)``; ``"auto"``/``"fit"`` stay strings.
    * Colours come from the theme (project tokens first, then the default palette); an unresolvable
      colour (``var(--x)`` with no token) produces no colour, so no contrast verdict is invented.
    * Responsive variants apply when the theme viewport is at least the breakpoint; ``dark:`` applies
      only in the dark theme; state variants never change the base style.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

RGBA = Tuple[float, float, float, float]

FONT_SIZES = {"xs": (12, 16), "sm": (14, 20), "base": (16, 24), "lg": (18, 28), "xl": (20, 28), "2xl": (24, 32),
              "3xl": (30, 36), "4xl": (36, 40), "5xl": (48, 48), "6xl": (60, 60), "7xl": (72, 72), "8xl": (96, 96),
              "9xl": (128, 128)}
WEIGHTS = {"thin": 100, "extralight": 200, "light": 300, "normal": 400, "medium": 500, "semibold": 600,
           "bold": 700, "extrabold": 800, "black": 900}
LEADING = {"none": 1.0, "tight": 1.25, "snug": 1.375, "normal": 1.5, "relaxed": 1.625, "loose": 2.0}
TRACKING = {"tighter": -0.05, "tight": -0.025, "normal": 0.0, "wide": 0.025, "wider": 0.05, "widest": 0.1}
BREAKPOINTS = {"sm": 640, "md": 768, "lg": 1024, "xl": 1280, "2xl": 1536}
RADII = {"none": 0.0, "sm": 2.0, "": 4.0, "md": 6.0, "lg": 8.0, "xl": 12.0, "2xl": 16.0, "3xl": 24.0, "full": 9999.0}
STATE_VARIANTS = ("hover", "focus", "focus-visible", "focus-within", "active", "disabled", "checked",
                  "group-hover", "group-focus", "group-focus-within", "group-focus-visible", "peer-focus",
                  "peer-focus-visible", "peer-checked", "peer-disabled", "open", "placeholder", "selected",
                  "first", "last", "odd", "even", "before", "after", "visited", "enabled", "empty", "indeterminate",
                  "invalid", "required", "read-only")
_DISPLAY = {"flex": "flex", "inline-flex": "inline-flex", "grid": "grid", "inline-grid": "grid", "block": "block",
            "inline-block": "inline-block", "inline": "inline", "hidden": "none", "contents": "contents",
            "table": "table", "flow-root": "block"}
_SIDES = {"": ("t", "r", "b", "l"), "x": ("l", "r"), "y": ("t", "b"), "t": ("t",), "r": ("r",), "b": ("b",),
          "l": ("l",), "s": ("l",), "e": ("r",)}
_SPACE_RE = re.compile(r"^(p|m)([xytrblse]?)-(.+)$")
_PALETTE_FILE = Path(__file__).resolve().parent / "data" / "tailwind_palette.json"


@lru_cache(maxsize=1)
def default_palette() -> Dict[str, RGBA]:
    raw = json.loads(_PALETTE_FILE.read_text(encoding="utf-8"))["colors"]
    out: Dict[str, RGBA] = {"white": (255.0, 255.0, 255.0, 1.0), "black": (0.0, 0.0, 0.0, 1.0),
                            "transparent": (0.0, 0.0, 0.0, 0.0)}
    for name, shades in raw.items():
        for shade, value in shades.items():
            out[f"{name}-{shade}"] = hex_rgba(value)  # type: ignore[assignment]
    return out


def hex_rgba(value: str) -> Optional[RGBA]:
    v = value.strip().lstrip("#")
    if len(v) in (3, 4):
        v = "".join(ch * 2 for ch in v)
    if len(v) not in (6, 8):
        return None
    try:
        r, g, b = int(v[0:2], 16), int(v[2:4], 16), int(v[4:6], 16)
        a = int(v[6:8], 16) / 255.0 if len(v) == 8 else 1.0
    except ValueError:
        return None
    return (float(r), float(g), float(b), a)


def css_color(value: str) -> Optional[RGBA]:
    """``#hex``, ``rgb()/rgba()`` and ``hsl()/hsla()`` (comma or space syntax); None otherwise."""
    v = value.strip().lower().replace("_", " ")
    if v.startswith("#"):
        return hex_rgba(v)
    m = re.match(r"(rgba?|hsla?)\((.*)\)$", v)
    if not m:
        return {"white": (255.0, 255.0, 255.0, 1.0), "black": (0.0, 0.0, 0.0, 1.0),
                "transparent": (0.0, 0.0, 0.0, 0.0)}.get(v)
    nums = re.findall(r"-?\d*\.?\d+%?", m.group(2))
    if len(nums) < 3:
        return None
    alpha = 1.0
    if len(nums) > 3:
        alpha = float(nums[3].rstrip("%")) / (100.0 if nums[3].endswith("%") else 1.0)
    if m.group(1).startswith("rgb"):
        r, g, b = (float(n.rstrip("%")) * (2.55 if n.endswith("%") else 1.0) for n in nums[:3])
        return (r, g, b, alpha)
    h, s, lum = float(nums[0].rstrip("%")), float(nums[1].rstrip("%")) / 100.0, float(nums[2].rstrip("%")) / 100.0
    return hsl_rgba(h, s, lum, alpha)


def hsl_rgba(h: float, s: float, lum: float, a: float = 1.0) -> RGBA:
    c = (1 - abs(2 * lum - 1)) * s
    x = c * (1 - abs((h / 60.0) % 2 - 1))
    m = lum - c / 2
    r, g, b = ((c, x, 0), (x, c, 0), (0, c, x), (0, x, c), (x, 0, c), (c, 0, x))[int(h % 360 // 60)]
    return (round((r + m) * 255, 2), round((g + m) * 255, 2), round((b + m) * 255, 2), a)


def rgba_string(c: RGBA) -> str:
    return f"rgba({c[0]:g}, {c[1]:g}, {c[2]:g}, {c[3]:g})"


@dataclass(frozen=True)
class Theme:
    """What a class means in one project: colours, sizes and the viewport it is rendered at."""

    colors: Mapping[str, RGBA] = field(default_factory=dict)
    sizes: Mapping[str, float] = field(default_factory=dict)  # custom width/height tokens
    radii: Mapping[str, float] = field(default_factory=dict)
    width: float = 1280.0
    dark: bool = False

    def color(self, name: str) -> Optional[RGBA]:
        found = self.colors.get(name)
        return found if found is not None else default_palette().get(name)


def split_variants(cls: str) -> Tuple[List[str], str]:
    """``md:hover:bg-x`` -> (["md", "hover"], "bg-x"); colons inside ``[…]`` or ``(…)`` do not split."""
    if ":" not in cls:
        return [], cls
    parts: List[str] = []
    depth = 0
    last = 0
    for i, ch in enumerate(cls):
        if ch in "[(":
            depth += 1
        elif ch in "])":
            depth -= 1
        elif ch == ":" and depth == 0:
            parts.append(cls[last:i])
            last = i + 1
    return parts, cls[last:]


def _size(value: str, theme: Theme) -> Any:
    if value == "px":
        return 1.0
    if value == "full":
        return ("pct", 1.0)
    if value in ("auto", "fit", "min", "max"):
        return "auto" if value == "auto" else "fit"
    if value in ("screen", "dvh", "svh", "lvh"):
        return ("screen",)
    if value.startswith("[") and value.endswith("]"):
        inner = value[1:-1]
        m = re.match(r"^(-?\d*\.?\d+)(px|rem|em|%)?$", inner)
        if not m:
            return None
        num = float(m.group(1))
        unit = m.group(2) or "px"
        return ("pct", num / 100.0) if unit == "%" else num * (16.0 if unit in ("rem", "em") else 1.0)
    if "/" in value:
        a, _, b = value.partition("/")
        try:
            return ("pct", float(a) / float(b))
        except (ValueError, ZeroDivisionError):
            return None
    try:
        return float(value) * 4.0
    except ValueError:
        token = theme.sizes.get(value)
        return float(token) if token is not None else None


def color_of(value: str, theme: Theme) -> Optional[RGBA]:
    """Colour of a utility value: ``red-500``, ``muted-foreground/70``, ``[#fff]``, ``[hsl(…)]``."""
    alpha: Optional[float] = None
    if "/" in value and not value.endswith("]"):
        value, _, a = value.rpartition("/")
        try:
            alpha = float(a[1:-1]) if a.startswith("[") else float(a) / 100.0
        except ValueError:
            return None
    if value.startswith("[") and value.endswith("]"):
        inner = value[1:-1]
        if inner.startswith("color:"):
            inner = inner[6:]
        var = re.match(r"(?:hsl\()?var\(--([\w-]+)\)\)?$", inner)
        found = theme.color(var.group(1)) if var else css_color(inner)
    else:
        found = theme.color(value)
    if found is None or alpha is None:
        return found
    return (found[0], found[1], found[2], found[3] * alpha)


def _apply(util: str, st: Dict[str, Any], theme: Theme) -> None:
    negative = util.startswith("-")
    if negative:
        util = util[1:]
    if util in _DISPLAY:
        st["display"] = _DISPLAY[util]
        return
    head, _, value = util.partition("-")
    m = _SPACE_RE.match(util)
    if m:
        prop, side, raw = m.groups()
        size = "auto" if raw == "auto" else _size(raw, theme)
        if size is None or isinstance(size, tuple):
            return
        if negative and not isinstance(size, str):
            size = -size
        for s in _SIDES[side]:
            st[f"{prop}{s}"] = size
        return
    if head == "text" and value:
        _text(value, st, theme)
    elif head == "bg" and value:
        c = color_of(value, theme)
        if c is not None:
            st["bg"] = rgba_string(c)
    elif head == "font" and value:
        if value in WEIGHTS:
            st["fw"] = WEIGHTS[value]
        elif value in ("mono", "sans", "serif"):
            st["ff"] = value
    elif head == "w" or head == "h":
        size = _size(value, theme)
        if size is not None:
            st[head] = size
    elif head == "size":
        size = _size(value, theme)
        if size is not None:
            st["w"] = st["h"] = size
    elif head in ("min", "max") and value[:2] in ("w-", "h-"):
        size = _size(value[2:], theme)
        if value[2:] == "none":
            size = None
        if size is not None:
            st[head + value[0]] = size
    elif head == "flex":
        if value in ("row", "row-reverse"):
            st["dir"] = "row"
        elif value in ("col", "col-reverse"):
            st["dir"] = "column"
        elif value == "wrap":
            st["wrap"] = True
        elif value in ("1", "auto", "initial") or value.startswith("["):
            st["grow"] = 0.0 if value == "initial" else 1.0
        elif value == "none":
            st["grow"] = 0.0
            st["shrink0"] = True
    elif util == "grow" or util == "flex-grow":
        st["grow"] = 1.0
    elif util in ("shrink-0", "flex-shrink-0"):
        st["shrink0"] = True
    elif head in ("items", "justify"):
        st[head] = value
    elif head == "gap":
        axis, _, raw = value.partition("-")
        if axis in ("x", "y"):
            size = _size(raw, theme)
            if isinstance(size, float):
                st["g" + axis] = size
        else:
            size = _size(value, theme)
            if isinstance(size, float):
                st["gx"] = st["gy"] = size
    elif head == "space" and value[:2] in ("x-", "y-"):
        size = _size(value[2:], theme)
        if isinstance(size, float):
            st["s" + value[0]] = -size if negative else size
    elif head == "grid" and value.startswith("cols-"):
        try:
            st["cols"] = int(value[5:])
        except ValueError:
            st["cols"] = value[6:-1].count("_") + 1 if value[5:6] == "[" else 1
    elif head == "col" and value.startswith("span-"):
        st["span"] = value[5:]
    elif util == "border":
        for s in "trbl":
            st[f"b{s}w"] = 1.0
    elif head == "border":
        _border(value, st, theme)
    elif head == "divide" and value[:1] in ("x", "y"):
        st["dv" + value[0]] = 0.0 if value.endswith("-0") else 1.0
    elif head == "rounded":
        parts = value.split("-") if value else [""]
        key = parts[-1] if parts[-1] in RADII or parts[-1] in theme.radii else (parts[0] if parts[0] in ("t", "b", "l", "r") else parts[-1])
        if key in ("t", "b", "l", "r", "tl", "tr", "bl", "br"):
            key = ""
        radius = theme.radii.get(key, RADII.get(key))
        if radius is None:
            size = _size(value, theme)
            radius = size if isinstance(size, float) else None
        if radius is not None:
            st["br"] = radius
    elif util == "rounded":
        st["br"] = theme.radii.get("", RADII[""])
    elif head == "shadow" or util == "shadow":
        st["bsh"] = value != "none"
    elif head == "opacity":
        try:
            st["op"] = float(value) / 100.0
        except ValueError:
            pass
    elif head == "leading":
        if value in LEADING:
            st["lh"] = ("ratio", LEADING[value])
        else:
            size = _size(value, theme)
            if isinstance(size, float):
                st["lh"] = size
    elif head == "tracking":
        st["tr"] = TRACKING.get(value, 0.0)
    elif util == "uppercase":
        st["tt"] = "uppercase"
    elif util == "truncate":
        st.update(to="ellipsis", ws="nowrap", ov=["hidden", "hidden"])
    elif util == "text-ellipsis":
        st["to"] = "ellipsis"
    elif util in ("whitespace-nowrap", "whitespace-pre"):
        st["ws"] = util.split("-", 1)[1]
    elif head == "overflow":
        axis, _, mode = value.partition("-")
        ov = list(st.get("ov", ["visible", "visible"]))
        if axis in ("x", "y") and mode:
            ov[0 if axis == "x" else 1] = mode
        else:
            ov = [value, value]
        st["ov"] = ov
    elif head == "line" and value.startswith("clamp-"):
        st["lc"] = value[6:]
        st["ov"] = ["hidden", "hidden"]
    elif util in ("break-words", "break-all", "wrap-anywhere"):
        st["wb"] = util
    elif util in ("absolute", "fixed", "sticky", "relative", "static"):
        st["pos"] = util
    elif util == "sr-only":
        st["sr"] = True
    elif util == "invisible":
        st["vis"] = "hidden"
    elif head == "pointer" and value == "events-none":
        st["pe"] = "none"
    elif head == "cursor":
        st["cur"] = value
    elif head == "z":
        st["z"] = value
    elif util == "outline-none" or util == "outline-hidden":
        st["outline_none"] = True
    elif head == "outline" or head == "ring":
        st["ring"] = value or "1"
    elif util == "ring":
        st["ring"] = "3"


def _text(value: str, st: Dict[str, Any], theme: Theme) -> None:
    name, _, leading = value.partition("/")
    if name in FONT_SIZES:
        fs, lh = FONT_SIZES[name]
        st["fs"], st["lh"] = float(fs), float(lh)
        if leading:
            size = _size(leading, theme)
            if isinstance(size, float):
                st["lh"] = size
        return
    if value.startswith("[") and re.match(r"^\[-?\d*\.?\d+(px|rem|em)?\]$", value.split("/")[0]):
        size = _size(value.split("/")[0], theme)
        if isinstance(size, float):
            st["fs"] = size
        return
    if value in ("left", "center", "right", "justify", "start", "end"):
        st["ta"] = value
        return
    if value in ("ellipsis", "clip"):
        st["to"] = value
        return
    if value in ("wrap", "nowrap", "balance", "pretty"):
        if value == "nowrap":
            st["ws"] = "nowrap"
        return
    c = color_of(value, theme)
    if c is not None:
        st["col"] = rgba_string(c)


def _border(value: str, st: Dict[str, Any], theme: Theme) -> None:
    side, _, rest = value.partition("-")
    if side in _SIDES and side:
        width = rest or "1"
        if width.isdigit():
            for s in _SIDES[side]:
                st[f"b{s}w"] = float(width)
            return
        c = color_of(rest, theme)
        if c is not None:
            st["bcol"] = rgba_string(c)
        return
    if value.isdigit():
        for s in "trbl":
            st[f"b{s}w"] = float(value)
        return
    if value in ("dashed", "dotted", "solid", "double", "none"):
        st["bst"] = value
        return
    if value in ("collapse", "separate"):
        return
    c = color_of(value, theme)
    if c is not None:
        st["bcol"] = rgba_string(c)


@dataclass
class Resolved:
    style: Dict[str, Any]
    states: Dict[str, List[str]]  # variant -> utilities (state and data/aria variants)
    base: List[str]  # utilities that apply to the resting state


def resolve(classes: str, theme: Theme) -> Resolved:
    st: Dict[str, Any] = {}
    states: Dict[str, List[str]] = {}
    base: List[str] = []
    deferred: List[Tuple[int, str]] = []
    for cls in classes.split():
        variants, util = split_variants(cls)
        util = util.lstrip("!")
        if not variants:
            base.append(util)
            _apply(util, st, theme)
            continue
        applies, order, state = True, 0, None
        for v in variants:
            if v in BREAKPOINTS:
                applies &= theme.width >= BREAKPOINTS[v]
                order = max(order, BREAKPOINTS[v])
            elif v.startswith("max-") and v[4:] in BREAKPOINTS:
                applies &= theme.width < BREAKPOINTS[v[4:]]
            elif v == "dark":
                applies &= theme.dark
                order += 1
            elif v in STATE_VARIANTS or v.startswith(("data-", "aria-", "group-", "peer-", "[&", "has-", "not-", "supports-")):
                state = v
            elif v in ("motion-safe", "motion-reduce", "print", "portrait", "landscape", "contrast-more", "forced-colors", "rtl", "ltr"):
                state = v
        if state is not None:
            states.setdefault(state, []).append(util)
        elif applies:
            base.append(util)
            deferred.append((order, util))
    for _, util in sorted(deferred, key=lambda d: d[0]):
        _apply(util, st, theme)
    return Resolved(st, states, base)
