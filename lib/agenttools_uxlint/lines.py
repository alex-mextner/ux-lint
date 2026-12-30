"""Lines of text in a picture, read from its pieces of ink; no letter is recognised, only that these are letters.

WHAT THIS FILE IS
    ``read_lines`` joins pieces of ink that stand beside each other into lines of text and says of each whether
    it is good enough to be judged: letters of one height on one base line, with calm ground around them. Icons,
    arrow heads, charts and photos fall out here, with the reason in ``note``.

HOW IT'S REACHED
    ``text_fit.check`` (and every other rule that needs the text of a picture).

INVARIANTS
    * ``height`` is the height of a capital or of a letter with a stem, never of the line; all distances of the
      rules are shares of it, so they hold at every size of picture and of letter.
    * One piece may be several letters, or a whole word: small letters melt together.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .picture import LETTER, Picture

COLOUR = 60  # two inks within this distance (of 255) may be one text: small letters are blurred to their ground


@dataclass
class Line:
    """One line of text; all numbers are px of the picture, the last column and row included."""

    left: int
    top: int
    right: int
    bottom: int
    height: float  # of a capital letter
    base: float  # the row the letters stand on
    pieces: Any
    colour: Any
    good: bool = True
    note: str = ""  # why it is not to be judged

    @property
    def rect(self) -> Tuple[float, float, float, float]:
        return self.left, self.top, self.right + 1, self.bottom + 1

    @property
    def tall(self) -> int:
        return self.bottom - self.top + 1

    @property
    def wide(self) -> int:
        return self.right - self.left + 1


def read_lines(p: Picture) -> List[Line]:
    letter, dash = _letters(p)
    ids = np.flatnonzero(letter | dash)
    if not len(ids):
        return []
    lines = [line for line in (_line(p, group, letter) for group in _beside(p, ids, letter)) if line]
    return _joined(p, lines, letter)


def _letters(p: Picture) -> Tuple[Any, Any]:
    """Which pieces may be letters, and which a hyphen or the dot of an i."""
    w, h, size, thick = p.wide, p.tall, p.size, 2 * p.radius + 1
    small = np.minimum(w, h)
    blob = (small >= 0.36 * h) & (small >= 5) & (thick >= 0.65 * small)  # a bullet, an arrow head
    curve = (w >= 3 * h) & (size < 0.3 * w * h)
    stroke = (thick <= np.maximum(3, 0.42 * h)) | ((h <= 12) & (thick <= 5) & (w >= 1.2 * h) & (size <= 0.75 * w * h))
    letter = (h >= 4) & (h <= LETTER) & (w <= 14 * h) & (size >= 5) & stroke & ~blob & ~curve & ~p.dash
    dash = (h < 4) & (w >= 2) & (w <= LETTER) & (size >= 2) & ~p.dash
    letter[0] = dash[0] = False
    return letter, dash


def _beside(p: Picture, ids: Any, letter: Any) -> Sequence[Any]:
    """The pieces in groups that stand beside each other: each reaches half its height to both sides."""
    canvas = np.zeros((p.height, p.width), np.uint8)
    reach = np.where(letter[ids], 0.46 * p.tall[ids], np.minimum(0.35 * p.wide[ids], 4)).astype(int) + 1
    middle = (p.top[ids] + p.bottom[ids]) // 2
    half = np.maximum(1, (0.24 * p.tall[ids]).astype(int))
    for x0, x1, y0, y1 in zip((p.left[ids] - reach).tolist(), (p.right[ids] + reach).tolist(),
                              (middle - half).tolist(), (middle + half).tolist()):
        canvas[max(0, y0):y1 + 1, max(0, x0):x1 + 1] = 1
    _, label = cv2.connectedComponents(canvas, connectivity=4)
    own = label[middle, (p.left[ids] + p.right[ids]) // 2]
    order = np.argsort(own, kind="stable")
    return np.split(ids[order], np.flatnonzero(np.diff(own[order])) + 1)


def _line(p: Picture, group: Any, letter: Any) -> Optional[Line]:
    body = group[letter[group]]
    if not len(body):
        return None
    body = body[np.argsort(p.left[body])]
    group, body = _without_bars(p, group, body)
    tall = p.tall[body]
    tallest = np.sort(tall)[::-1]  # one odd tall piece does not count
    height = float(tallest[1] if len(tallest) > 2 and tallest[0] > 1.35 * tallest[1] else tallest[0])
    line = Line(int(p.left[group].min()), int(p.top[body].min()), int(p.right[group].max()), int(p.bottom[body].max()),
                height, float(np.median(p.bottom[body][tall >= 0.42 * height])), body, np.median(p.colour[body], 0))
    line.note = _doubt(p, line)
    line.good = not line.note
    return line


def _without_bars(p: Picture, group: Any, body: Any) -> Tuple[Any, Any]:
    """A caret, an accent bar, a divider or the round end of a pill beside the words is taller than any letter."""
    while len(body) >= 3:
        for end in (0, -1):
            bar, rest = body[end], np.delete(body, end)
            if p.left[bar] <= 0 or p.right[bar] >= p.width - 1:
                continue  # half a letter at the edge of the picture
            if p.wide[bar] <= 0.6 * p.tall[bar] and p.tall[bar] >= 1.45 * np.percentile(p.tall[rest], 80):
                group, body = group[group != bar], rest
                break
        else:
            break
    return group, body


def _joined(p: Picture, lines: List[Line], letter: Any) -> List[Line]:
    """Parts of one sentence that a wide space or a border set apart, put together again."""
    parts = sorted((line for line in lines if line.height >= 5), key=lambda line: line.left)
    starts = np.array([line.left for line in parts])
    used = np.zeros(len(parts), bool)
    whole = [line for line in lines if line.height < 5]
    for i, line in enumerate(parts):
        if used[i]:
            continue
        follow = _next_part(line, parts, starts, used, i)
        while follow is not None:
            used[follow] = True
            line = _line(p, np.union1d(line.pieces, parts[follow].pieces), letter) or line
            follow = _next_part(line, parts, starts, used, i)
        whole.append(line)
    return whole


def _next_part(line: Line, parts: Sequence[Line], starts: Any, used: Any, own: int) -> Optional[int]:
    lo, hi = np.searchsorted(starts, line.right - 0.3 * line.height), np.searchsorted(starts, line.right + 1.15 * line.height, "right")
    return next((k for k in range(lo, hi) if k != own and not used[k] and _goes_on(line, parts[k])), None)


def _goes_on(line: Line, other: Line) -> bool:
    if other.right <= line.right or not 0.6 <= other.height / line.height <= 1.65 or np.abs(other.colour - line.colour).max() > COLOUR:
        return False
    height, apart = max(line.height, other.height), abs(line.base - other.base)
    if apart <= 0.22 * height:
        return True
    shared = min(line.bottom, other.bottom) - max(line.top, other.top) + 1  # few letters may all hang below the base
    return min(len(line.pieces), len(other.pieces)) <= 3 and shared >= 0.75 * min(line.tall, other.tall) and apart <= 0.4 * height


# -- is it text at all ------------------------------------------------------------------------------------

def _doubt(p: Picture, line: Line) -> str:
    body = line.pieces
    if line.height < 5:
        return "too small"
    w, h = p.wide[body].astype(float), p.tall[body]
    alike = np.abs(p.colour[body] - line.colour).max(1) <= COLOUR
    if len(body) < 8 and w[alike].sum() < 0.6 * w.sum():  # code in many colours is long
        return "many colours"
    if len(body) <= 4 and np.median(w / h) > 1.9 and p.size[body].sum() >= 0.72 * (w * h).sum():
        return "bars"
    full = h >= 0.42 * line.height
    if np.count_nonzero(full) < 2 and line.wide < 1.3 * line.height:
        return "one letter"
    if np.count_nonzero(full) >= 3 and np.mean(np.abs(p.bottom[body][full] - line.base) <= max(1.0, 0.14 * line.height)) < 0.5:
        return "no base line"
    if not 0.08 <= p.size[body].sum() / (line.wide * line.tall) <= 0.72:
        return "ink too thin or too thick"
    if not _wordlike(p, line, full):
        return "a drawing"
    return _unrest(p, line)


def _wordlike(p: Picture, line: Line, full: Any) -> bool:
    """A few pieces may as well be an icon, an arrow head or a part of a drawing."""
    body, count = line.pieces, len(line.pieces)
    if count >= 3 and full.mean() < 0.5:
        return False
    if count > 6:
        return True
    w, h, size = p.wide[body], p.tall[body], p.size[body]
    limit = min(COLOUR, max(14.0, 0.4 * float(np.median(p.contrast[body]))))
    alike = np.abs(p.colour[body] - p.colour[body[int(size.argmax())]]).max(1) <= limit
    if size[alike].sum() < (0.85 if count <= 4 else 0.7) * size.sum() or (count <= 4 and np.all(w <= 0.36 * h)):
        return False
    if count == 1:  # a word melted into one piece
        return bool(w[0] >= 1.5 * h[0] and size[0] <= 0.72 * w[0] * h[0] and strokes(p, body[0]) >= 2.4)
    left, right, top, bottom = p.left[body], p.right[body], p.top[body], p.bottom[body]
    framed = ((left[:, None] >= left) & (right[:, None] <= right) & (top[:, None] >= top) & (bottom[:, None] <= bottom)
              & (size[:, None] < size))
    if framed.any():
        return False
    if count == 2:
        twins = abs(w[0] - w[1]) <= 1 and abs(h[0] - h[1]) <= 1 and abs(int(size[0]) - int(size[1])) <= 0.25 * size[0]
        return bool(line.height >= 6 and line.wide >= 1.1 * line.height and h.max() <= 1.55 * h.min() and not (twins and line.height < 9))
    return True


def strokes(p: Picture, piece: int) -> float:
    """Strokes in a row of a piece, on average over its middle rows."""
    shape = p.shape_of(piece)
    from_, to = int(0.25 * len(shape)), int(0.85 * len(shape))
    return float(starts_of(shape[from_:max(from_ + 1, to)]).sum(1).mean())


def starts_of(rows: Any) -> Any:
    """True where a run of ink begins in its row."""
    return np.diff(np.pad(rows, ((0, 0), (1, 0))).astype(np.int8), axis=1) == 1


def _unrest(p: Picture, line: Line) -> str:
    """Words have calm ground around them; what looks like words in a photo has not."""
    m = max(3, int(0.4 * line.height))
    y0, x0 = max(0, line.top - m), max(0, line.left - m)
    frame = (slice(y0, line.bottom + 1 + m), slice(x0, line.right + 1 + m))
    diff = p.diff[frame]
    ring = np.ones(diff.shape, bool)
    ring[line.top - y0:line.bottom + 1 - y0, line.left - x0:line.right + 1 - x0] = False
    if not ring.any():
        return ""
    around = diff[ring]
    if (np.percentile(around, 75) > 0.4 * np.median(p.contrast[line.pieces]) or p.ink[frame][ring].mean() > 0.3
            or np.mean(around <= p.tol + 14) < 0.45):
        return "restless ground"
    if len(np.unique(p.area[frame][::2, ::2])) > 6 + diff.shape[1] / (8 * line.height):
        return "a photo"
    return ""
