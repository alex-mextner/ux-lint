"""Words that stand out too little from their ground: the contrast is measured on the picture itself.

WHAT THIS FILE IS
    ``faint`` measures the lines of text of a picture: the ink in the core of the strokes against the ground right
    behind them. ``on_page`` measures the lines of a page: the page tells the ink, a picture of the page the
    ground, so whatever lies behind the words counts, a gradient or a photo too. The limits are those of WCAG 2.2
    (1.4.3): 4.5 to 1, for large text 3 to 1.

HOW IT'S REACHED
    ``text_fit.check`` for pictures, ``check.pages`` for pages.

INVARIANTS
    * A line is as readable as its worst third: a ground may change along the words.
    * In small letters of a picture the soft edge covers the whole stroke, so the ink measures paler than it was
      drawn. There the limit is lower and the finding only warns.
    * On a page a pair of colours is told once, with the number of texts that have it.

WHAT IT CANNOT SEE
    In a picture: words that differ from their ground by less than 18 of 255; for the picture they are not there.
    On a page: words in the colour of their ground, words whose ink is a gradient.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

from .finding import Finding
from .lines import Line, strokes
from .picture import Picture

NORMAL, LARGE = 4.5, 3.0
LARGE_CAPITAL = 17  # CSS px: the height of a capital in a text of 24 px
FULL_INK = 10  # px: from this height of a capital on the core of the strokes shows the ink nearly as it was drawn
CORE, SOFT = 0.93, 0.8  # share of the limit that such letters must reach, and smaller ones
SHOT = 2400  # CSS px: a long page is pictured in parts of about this height

Measured = Tuple[float, Any, Any]  # the ratio, the ink, the ground


def luminance(colour: Any) -> Any:
    """The relative luminance of WCAG; the last axis is blue, green, red."""
    c = np.asarray(colour, float) / 255
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4) @ np.array((0.0722, 0.7152, 0.2126))


def ratio(ink: Any, ground: Any) -> float:
    a, b = float(luminance(ink)), float(luminance(ground))
    return (max(a, b) + 0.05) / (min(a, b) + 0.05)


def faint(p: Picture, lines: Sequence[Line], px: float) -> List[Finding]:
    """The lines that are hard to read; ``px`` is the size of one px of this picture in CSS px."""
    out = []
    for line in lines:
        worst = _worst_third(p, line) if _letters(p, line) else None
        need = LARGE if line.height * px >= LARGE_CAPITAL else NORMAL
        small = line.height < FULL_INK
        if worst and worst[0] < need * (SOFT if small else CORE):
            out.append(Finding("contrast", line.rect, "", 0, says(worst, need), unsure=small))
    return out


def says(measured: Measured, need: float) -> str:
    got, ink, ground = measured
    return f"{int(got * 10) / 10:.1f}:1 instead of {need:g}:1, {_hex(ink)} on {_hex(ground)}"


def _letters(p: Picture, line: Line) -> bool:
    """Three dots, an icon or an empty box may stand where words could; they are drawn pale on purpose."""
    body = line.pieces
    if len(body) < 3:
        return all(strokes(p, piece) >= 2.4 for piece in body)
    return bool(np.ptp(p.wide[body]) > 2 or np.ptp(p.tall[body]) > 2)


def _worst_third(p: Picture, line: Line) -> Optional[Measured]:
    parts = 3 if line.wide >= 9 * line.height else 1
    edges = np.linspace(line.left, line.right + 1, parts + 1).astype(int)
    measured = [m for m in (_measured(p, line, a, b) for a, b in zip(edges, edges[1:])) if m]
    return min(measured, key=lambda m: m[0]) if measured else None


def _measured(p: Picture, line: Line, left: int, right: int) -> Optional[Measured]:
    frame = (slice(line.top, line.bottom + 1), slice(left, right))
    own = np.isin(p.piece[frame], line.pieces)
    depth = p.diff[frame][own]
    if len(depth) < 12:
        return None
    core = depth >= 0.9 * np.percentile(depth, 97)
    ink, ground = (np.median(of[frame][own][core], 0) for of in (p.img, p.ground))
    return ratio(ink, ground), ink, ground


def _hex(colour: Any) -> str:
    blue, green, red = (int(round(float(v))) for v in colour)
    return f"#{red:02x}{green:02x}{blue:02x}"


# -- pages --------------------------------------------------------------------------------------------------

def on_page(page: Any, lines: Sequence[Dict[str, Any]], where: str) -> List[Finding]:
    """The lines of a page (``measure.lines``) that are hard to read, one finding for every pair of colours."""
    told: Dict[Any, Finding] = {}
    count: Counter = Counter()
    numbers = []
    for line, crop in _cut_out(page, lines):
        need = LARGE if line["size"] >= 24 or (line["bold"] and line["size"] >= 18.66) else NORMAL
        worst = _worst_on_page(line, crop)
        if worst and worst[0] < need:
            pair = tuple(line["ink"]), tuple((worst[2] // 24).tolist())
            if pair not in told:
                told[pair] = Finding("contrast", tuple(line["rect"]), "", 0, says(worst, need), line["text"], where)
                numbers.append(line["n"])
            count[pair] += 1
    elements = page.evaluate("(numbers) => numbers.map((n) => window.__uxlint_path(window.__uxlint_lines[n]))", numbers)
    for (pair, finding), finding.element in zip(told.items(), elements):
        if count[pair] > 1:
            finding.why += f", with {count[pair] - 1} more like it"
    return list(told.values())


def _cut_out(page: Any, lines: Sequence[Dict[str, Any]]) -> Iterator[Tuple[Dict[str, Any], Any]]:
    """Every line with the pixels around it."""
    for top, img, part in _pictured(page, lines):
        for line in part:
            x0, y0, x1, y1 = line["rect"]
            crop = img[max(0, int(y0) - 2 - top):int(y1) + 3 - top, max(0, int(x0) - 2):int(x1) + 3]
            if crop.size:
                yield line, crop


def _pictured(page: Any, lines: Sequence[Dict[str, Any]]) -> Iterator[Tuple[int, Any, Sequence[Dict[str, Any]]]]:
    """The page in parts: (top, its picture, the lines that begin in it). One px for each CSS px is enough for the
    ground, and quick."""
    import cv2

    width, height = page.evaluate("() => [document.documentElement.scrollWidth, document.documentElement.scrollHeight]")
    rest = sorted((line for line in lines if 0 <= line["rect"][1] < height - 1), key=lambda line: line["rect"][1])
    while rest:
        top = max(0, int(rest[0]["rect"][1]) - 2)
        part = [line for line in rest if line["rect"][1] < top + SHOT]
        rest = rest[len(part):]
        clip = {"x": 0, "y": top, "width": width, "height": min(height, max(line["rect"][3] for line in part) + 3) - top}
        png = page.screenshot(full_page=True, animations="disabled", scale="css", clip=clip)
        yield top, cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR), part


def _worst_on_page(line: Dict[str, Any], crop: Any) -> Optional[Measured]:
    parts = 3 if crop.shape[1] >= 9 * crop.shape[0] else 1
    measured = [m for m in (_on_ground(line, part) for part in np.array_split(crop, parts, axis=1)) if m]
    return min(measured, key=lambda m: m[0]) if measured else None


def _on_ground(line: Dict[str, Any], crop: Any) -> Optional[Measured]:
    """None where the words are not to be seen, because something lies over them."""
    pixels = crop.reshape(-1, 3).astype(float)
    ground = np.median(pixels, 0)
    way = line["alpha"] * (np.array(line["ink"][::-1], float) - ground)
    shown = np.count_nonzero((pixels - ground) @ way >= 0.35 * float(way @ way)) >= 3
    return (ratio(ground + way, ground), ground + way, ground) if shown and np.abs(way).max() >= 4 else None
