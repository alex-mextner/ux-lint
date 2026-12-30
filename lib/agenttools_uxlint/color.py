"""CSS colour parsing and WCAG contrast for computed styles (``rgb()``, ``rgba()``, ``color(srgb ...)``).

WHAT THIS FILE IS
    Small, dependency-free helpers for the effective background and the contrast of what a page draws. Chromium serialises every computed colour as ``rgb(...)``,
    ``rgba(...)`` or, for ``color-mix`` results, ``color(srgb r g b / a)``; nothing else is accepted
    (``None`` means "could not parse", never "black").

INVARIANTS
    * Alpha is kept; ``composite`` blends a foreground over an opaque background in sRGB (the same
      approximation browsers use for text), so a 30%-opaque text is judged by what the eye sees.
    * Contrast is the WCAG 2.x ratio (L1+0.05)/(L2+0.05) on relative luminance, always >= 1.
"""

from __future__ import annotations

import re
from typing import Optional, Tuple

RGBA = Tuple[float, float, float, float]  # 0-255, 0-255, 0-255, 0-1

_FUNC = re.compile(r"^(rgba?|color)\((.*)\)$", re.I)
_NUM = re.compile(r"[-+]?\d*\.?\d+(?:e[-+]?\d+)?%?", re.I)


def parse(value: Optional[str]) -> Optional[RGBA]:
    if not value:
        return None
    text = value.strip().lower()
    if text == "transparent":
        return (0.0, 0.0, 0.0, 0.0)
    match = _FUNC.match(text)
    if not match:
        return None
    kind, body = match.group(1), match.group(2)
    return _srgb(body) if kind == "color" else _rgb(body)


def _srgb(body: str) -> Optional[RGBA]:
    """``color(srgb r g b / a)``, channels 0-1."""
    if not body.startswith("srgb"):
        return None
    nums = [_scalar(n) for n in _NUM.findall(body[4:])]
    if len(nums) < 3:
        return None
    return (nums[0] * 255.0, nums[1] * 255.0, nums[2] * 255.0, nums[3] if len(nums) > 3 else 1.0)


def _rgb(body: str) -> Optional[RGBA]:
    nums = [_scalar(n, pct_base=255.0) for n in _NUM.findall(body)]
    if len(nums) < 3:
        return None
    alpha = nums[3] if len(nums) > 3 else 1.0
    if len(nums) > 3 and "%" in body.split("/")[-1]:
        alpha = nums[3] / 255.0
    return (nums[0], nums[1], nums[2], min(1.0, max(0.0, alpha)))


def _scalar(token: str, pct_base: float = 1.0) -> float:
    if token.endswith("%"):
        return float(token[:-1]) / 100.0 * pct_base
    return float(token)


def composite(fg: RGBA, bg: RGBA) -> RGBA:
    """``fg`` over an (assumed opaque) ``bg``."""
    a = fg[3]
    return (
        fg[0] * a + bg[0] * (1 - a),
        fg[1] * a + bg[1] * (1 - a),
        fg[2] * a + bg[2] * (1 - a),
        1.0,
    )


def luminance(c: RGBA) -> float:
    def lin(v: float) -> float:
        v = max(0.0, min(255.0, v)) / 255.0
        return v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4

    return 0.2126 * lin(c[0]) + 0.7152 * lin(c[1]) + 0.0722 * lin(c[2])


def contrast(fg: RGBA, bg: RGBA) -> float:
    shown = composite(fg, bg) if fg[3] < 1.0 else fg
    l1, l2 = luminance(shown), luminance(bg)
    hi, lo = (l1, l2) if l1 >= l2 else (l2, l1)
    return (hi + 0.05) / (lo + 0.05)
