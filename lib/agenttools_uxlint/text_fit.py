"""Words that leave their box, are cut, lie on other words or on a line, or touch their border: from the
picture alone, with plain image operations.

WHAT THIS FILE IS
    ``check`` reads a picture (``picture``, ``lines``) and asks of every line of text: does the area behind the
    words change under them (``crosses``), does a line run through them (``on-line``), do they end at a border or
    at the edge of the picture (``cut``, ``touches``), do letters stand on letters (``on-text``). The area behind
    the words is compared above and below them, so any shape of box works, not only upright rectangles.

HOW IT'S REACHED
    ``check.pictures``, and ``check.pages`` for pictures inside a page.

INVARIANTS
    * No text is recognised and no model is asked: the same picture always gives the same findings.
    * All limits are shares of the letter height. Where they had to be chosen, the choice is the one that raised
      no false alarm on good pictures; a fault that cannot be told from good work is left out.

WHAT IT CANNOT SEE
    Letters under about 7 px, a box whose border has no contrast, words cut exactly between two letters, two words
    drawn over each other in small type, and whether a cut was meant (a list that scrolls).
"""

from __future__ import annotations

from itertools import product
from typing import Any, Dict, Iterator, List, NamedTuple, Optional, Sequence, Tuple

import cv2
import numpy as np

from .contrast import faint
from .finding import Finding, meet
from .lines import Line, read_lines, starts_of
from .picture import LETTER, Chain, Picture
from .prose import in_picture

FULL = 26  # px: taller letters are read on the half-size picture
SLICE, SHARED = 2400, 240  # px: a long page is read in slices that share this much


class Seen(NamedTuple):
    """A finding and the place that caused it, so that one cause is not told twice."""

    finding: Finding
    at: Optional[Tuple[str, float]] = None  # ("x" or "y", where the border or the line runs)


def check(img: Any, density: float = 1) -> List[Finding]:
    """Every fault of the words in a picture (BGR, as OpenCV reads it), from top to bottom."""
    height, found = img.shape[0], []  # type: int, List[Finding]
    for top, bottom, own_top, own_bottom in _slices(height):
        for f in _slice(img[top:bottom], top == 0, bottom == height, density):
            f.rect = (f.rect[0], f.rect[1] + top, f.rect[2], f.rect[3] + top)
            if own_top <= (f.rect[1] + f.rect[3]) / 2 < own_bottom:
                found.append(f)
    return sorted(found, key=lambda f: (f.rect[1], f.rect[0]))


def _slices(height: int) -> Iterator[Tuple[int, int, int, int]]:
    """(top, bottom) of every slice and the part of it whose findings count."""
    top = 0
    while True:
        bottom = height if height - top <= SLICE + SHARED else top + SLICE
        yield top, bottom, top + SHARED // 2 if top else 0, bottom - SHARED // 2 if bottom < height else height
        if bottom == height:
            return
        top = bottom - SHARED


def _slice(img: Any, first: bool, last: bool, density: float) -> List[Finding]:
    p = Picture(img)
    lines = read_lines(p)
    read = _sized(lines, 0, FULL)
    found, scale = _judge(p, read, first, last) + faint(p, read, 1 / density) + in_picture(read), 1
    while min(img.shape[:2]) >= 160 and scale < 4:
        scale *= 2
        img = cv2.resize(img, (img.shape[1] // 2, img.shape[0] // 2), interpolation=cv2.INTER_AREA)
        finer, p = lines, Picture(img)
        lines = _without_small_lines(p, read_lines(p), finer)
        largest = scale == 4 or max(img.shape[:2]) <= 700
        read = _sized(lines, 0.42 * FULL, LETTER if largest else FULL)
        found += _news(_judge(p, read, first, last) + faint(p, read, scale / density) + in_picture(read), scale, found)
        if largest or not any(line.height > FULL for line in lines):
            break
    return found


def _news(more: Sequence[Finding], scale: int, known: Sequence[Finding]) -> List[Finding]:
    """Findings of a smaller copy in px of the picture, without those the larger one has shown already."""
    for f in more:
        f.rect, f.px = tuple(v * scale for v in f.rect), f.px * scale  # type: ignore[assignment]
    return [f for f in more if not any(meet(f.rect, o.rect) for o in known)]


def _sized(lines: Sequence[Line], low: float, high: float) -> List[Line]:
    return [line for line in lines if line.good and low < line.height <= high]


def _without_small_lines(p: Picture, lines: Sequence[Line], finer: Sequence[Line]) -> List[Line]:
    """On the smaller picture several lines of small text look like one line of letters."""
    out = []
    for line in lines:
        x, y = p.left[line.pieces] + p.right[line.pieces], p.top[line.pieces] + p.bottom[line.pieces]  # px of the finer picture
        read = np.zeros(len(line.pieces), bool)
        for o in finer:
            if len(o.pieces) >= 2 and 4 <= o.height <= 1.3 * line.height:
                read |= (x >= o.left - 2) & (x <= o.right + 4) & (y >= o.top - 2) & (y <= o.bottom + 4)
        if read.mean() < 0.4:
            out.append(line)
    return out


def _judge(p: Picture, lines: Sequence[Line], first: bool, last: bool) -> List[Finding]:
    found = [f for line in lines for f in _judge_line(p, line, first, last)]
    found += _on_curves(p, lines) + _cut_feet(p, lines)
    return found + [f for f in _on_lines_melted(p) if not any(meet(f.rect, o.rect) for o in found)]


def _judge_line(p: Picture, line: Line, first: bool, last: bool) -> List[Finding]:
    seen = _over_borders(p, line) + _over_level_border(p, line)
    seen += _on_lines(p, line, [s.at for s in seen if s.at])
    if not any(s.at and s.at[0] == "x" for s in seen):
        seen += _at_borders(p, line)
    return [s.finding for s in seen] + _on_text(p, line) + _at_picture_edge(p, line, first, last)


# -- borders under the words --------------------------------------------------------------------------------

def _changes(areas: Any, start: int) -> List[Tuple[int, int, int]]:
    """(where, area before, area after) of every change along a row or a column."""
    at = np.flatnonzero(areas[1:] != areas[:-1])
    return [(start + int(i), int(areas[i]), int(areas[i + 1])) for i in at]


def _upright_borders(p: Picture, line: Line) -> Iterator[Tuple[float, int, int]]:
    """(x, area on the left, area on the right) of borders that pass above and below the words alike."""
    above, below = line.top - 2, line.bottom + 2
    if above < 0 or below >= p.height:
        return
    x0, x1 = max(0, line.left - 2), line.right + 3
    under = _changes(p.area[below, x0:x1], x0)
    for x, left, right in _changes(p.area[above, x0:x1], x0):
        for x2, left2, right2 in under:
            if abs(x - x2) <= max(3.0, line.height) and p.alike(left, left2) and p.alike(right, right2):
                yield (x + x2) / 2 + 0.5, left, right
                break


def _over_borders(p: Picture, line: Line) -> List[Seen]:
    out = []
    for x, left, right in _upright_borders(p, line):
        if not _run_over(p, line, x, left, right):
            continue
        box_right = (p.boxes[right, 3], p.boxes[right, 2]) < (p.boxes[left, 3], p.boxes[left, 2])
        box, side, out_by = (right, "left", x - line.left) if box_right else (left, "right", line.right + 1 - x)
        if out_by >= 1.5 and (p.thickness(left, right) >= 1 or not _highlight(p, line, box)):
            out.append(_out_of(p, line, box, "x", x, side, out_by, p.same_ground(left, right)))
    return out


def _out_of(p: Picture, line: Line, box: int, axis: str, at: float, side: str, out_by: float, same: bool) -> Seen:
    """Words that go on over the border of an area; one that is no box of its own is a divider or a lifeline."""
    if same and not p.closed(box):
        finding = Finding("on-line", line.rect, "across" if axis == "x" else "along", out_by, f"a line at {axis}={at:.0f}")
    else:
        finding = Finding("crosses", line.rect, side, out_by, f"the border at {axis}={at:.0f}")
    return Seen(finding, (axis, at))


def _run_over(p: Picture, line: Line, x: float, left: int, right: int) -> bool:
    """Do these words go on over a border that can be seen."""
    before, after = line.pieces[p.left[line.pieces] < x - 1], line.pieces[p.right[line.pieces] > x + 1]
    if not len(before) or not len(after) or min(p.tall[before].max(), p.tall[after].max()) < 0.42 * line.height:
        return False
    divider = p.same_ground(left, right) and not p.closed(left) and not p.closed(right)
    if not p.shows(left, right) or _knob(p, before, after, x) or _padded(p, line, before, after, x, divider):
        return False
    first, second = p.colour[before[np.argsort(-p.right[before])[:3]]], p.colour[after[np.argsort(p.left[after])[:3]]]
    return bool(np.abs(first[:, None] - second[None]).max(2).min() <= 70)  # two colours are a label and its value


def _highlight(p: Picture, line: Line, area: int) -> bool:
    """A ground as tall as the words is a mark of a pen or a piece of code within a sentence."""
    return bool(p.boxes[area, 3] < 1.6 * max(line.tall, 1.35 * line.height))


def _padded(p: Picture, line: Line, before: Any, after: Any, x: float, divider: bool) -> bool:
    """Do the words keep clear of the border: another label begins behind it."""
    gaps = max(0.0, x - p.right[before].max()), max(0.0, p.left[after].min() - x)
    if sum(gaps) > 0.62 * line.height and min(gaps) > max(1.5, 0.15 * line.height):
        return True
    return sum(gaps) > (0.95 if divider else 0.7) * line.height


def _knob(p: Picture, before: Any, after: Any, at: float) -> bool:
    """The two halves of a round knob, a handle or an arrow head on the line it sits on."""
    a, b = before[int(p.right[before].argmax())], after[int(p.left[after].argmin())]
    if a == b or at - p.right[a] > 4 or p.left[b] - at > 4:
        return False
    return bool(abs(p.wide[a] - p.wide[b]) <= 1 + 0.12 * p.wide[a] and abs(p.tall[a] - p.tall[b]) <= 1
                and abs(p.top[a] - p.top[b]) <= 1 and abs(int(p.size[a]) - int(p.size[b])) <= 0.25 * p.size[a])


def _over_level_border(p: Picture, line: Line) -> List[Seen]:
    for y, above, below in _level_borders(p, line):
        same = p.same_ground(above, below)
        if len(_through(p, line, y)) and (not same or _shows_between(p, line, int(y))):
            if p.boxes[below, 3] <= p.boxes[above, 3]:
                return [_out_of(p, line, below, "y", y, "top", y - line.top, same)]
            return [_out_of(p, line, above, "y", y, "bottom", line.bottom + 1 - y, same)]
    return []


def _level_borders(p: Picture, line: Line) -> Iterator[Tuple[float, int, int]]:
    """(y, area above, area below) of borders at the height of the letters, seen on both sides of the sentence."""
    m, top = max(3, int(0.4 * line.height)), max(0, line.top - 2)
    left, right = _reach(p, line)
    if line.height < 7 or left - m < 0 or right + m >= p.width:
        return
    before, after = (_changes(p.area[top:line.bottom + 3, x], top) for x in (left - m, right + m))
    for y, above, below in before:
        for y2, above2, below2 in after:
            middle = (y + y2) / 2 + 0.5
            if (abs(y - y2) <= 2 and line.top + 0.2 * line.tall < middle < line.bottom - 0.15 * line.tall
                    and p.alike(above, above2) and p.alike(below, below2)):
                yield middle, above, below


def _through(p: Picture, line: Line, y: float) -> Any:
    """The pieces of the words that stand on both sides of a row."""
    return line.pieces[(p.top[line.pieces] < y - 1) & (p.bottom[line.pieces] > y + 1)]


def _shows_between(p: Picture, line: Line, y: int) -> bool:
    """Is a level line to be seen between the letters, or does it stop for a label with its own ground."""
    x = slice(int(p.left[line.pieces].min()), int(p.right[line.pieces].max()) + 1)
    clean = ~(p.ink[max(0, y - 4):max(0, y - 2), x].any(0) | p.ink[y + 3:y + 5, x].any(0))
    return bool(np.count_nonzero(clean) >= 3 and p.ink[max(0, y - 1):y + 2, x].any(0)[clean].mean() >= 0.6)


# -- lines through the words --------------------------------------------------------------------------------

def _reach(p: Picture, line: Line) -> Tuple[int, int]:
    """Where the whole sentence begins and ends, whatever pieces it was read in."""
    c, middle = line.height, p.top + p.tall / 2
    near = (p.tall >= 2) & (p.tall <= 1.8 * c) & (middle > line.base - 1.2 * c) & (middle < line.base + 0.4 * c)
    near[0] = False
    lefts, rights = p.left[near], p.right[near]
    left, right = line.left, line.right
    while True:
        beside = (lefts <= right + 1.7 * c) & (rights >= left - 1.7 * c)
        wider = int(lefts[beside].min(initial=left)), int(rights[beside].max(initial=right))
        if wider == (left, right):
            return wider
        left, right = wider


def _on_lines(p: Picture, line: Line, known: Sequence[Tuple[str, float]]) -> List[Seen]:
    out = []
    for axis, at, px, what in _lines_through(p, line):
        if not any(a == axis and abs(at - v) < 5 for a, v in known):
            side = "along" if axis == "y" else "across"
            out.append(Seen(Finding("on-line", line.rect, side, px, f"{what} at {axis}={at:.0f}"), (axis, at)))
    return out


def _lines_through(p: Picture, line: Line) -> Iterator[Tuple[str, float, float, str]]:
    for x in _uprights_through(p, line):
        yield "x", x, float(line.tall), "an upright line"
    for y, over in _levels_through(p, line):
        yield "y", y, over, "a level line"
    for axis, px in (("y", line.wide), ("x", line.tall)):
        at = _dashes_through(p, line, axis == "y")
        if at is not None:
            yield axis, at, float(px), "a dashed line"


def _uprights_through(p: Picture, line: Line) -> Iterator[float]:
    c = line.height
    for x0, y0, x1, y1 in p.uprights.tolist():
        x = (x0 + x1) / 2
        if not (line.left + 0.15 * c < x < line.right - 0.15 * c and line.top - y0 >= 0.8 * c and y1 - line.bottom >= 0.8 * c):
            continue
        before, after = line.pieces[p.left[line.pieces] < x0 - 1], line.pieces[p.right[line.pieces] > x1 + 1]
        if len(before) and len(after) and not _knob(p, before, after, x) \
                and max(0, x0 - p.right[before].max()) + max(0, p.left[after].min() - x1) <= 0.95 * c:
            yield x


def _levels_through(p: Picture, line: Line) -> Iterator[Tuple[float, float]]:
    """(y, px under the words) of level lines; one that begins and ends with the words underlines them or strikes them through."""
    c = line.height
    for x0, y0, x1, y1 in p.levels.tolist():
        y, over = (y0 + y1) / 2, min(x1, line.right) - max(x0, line.left)
        if (not line.top + 0.1 * line.tall < y < line.bottom - 0.1 * line.tall or over < 0.7 * c
                or (x0 >= line.left - 0.5 * c and x1 <= line.right + 0.5 * c)):
            continue
        left, right = _reach(p, line)
        if x1 - right < 0.8 * c and left - x0 < (2.6 if _own_ink(p, line, x0, x1, int(round(y))) else 0.8) * c:
            continue
        m = max(3, int(0.35 * c))
        beside = p.ink[max(0, y0 - 1 - m):max(0, y0 - 1), x0:x1 + 1].any(0) | p.ink[y1 + 2:y1 + 2 + m, x0:x1 + 1].any(0)
        if np.count_nonzero(~beside) < max(1.2 * c, 10):
            continue  # no part of it runs free: a row of letters
        crossed = _through(p, line, y)
        if np.any((p.right[crossed] >= x0) & (p.left[crossed] <= x1)):
            yield y, float(over)


def _own_ink(p: Picture, line: Line, x0: int, x1: int, y: int) -> bool:
    """Has the line the colour of the words (on the same ground): it belongs to them."""
    ground = p.ground[y, max(0, line.left - 1)].astype(float)
    a, b = np.median(p.img[y, x0:x1 + 1], 0) - ground, line.colour - ground
    return bool(a @ b >= 0.94 * np.linalg.norm(a) * np.linalg.norm(b))


def _dashes_through(p: Picture, line: Line, level: bool) -> Optional[float]:
    """Where a dashed line runs that goes on behind the words; None when it stops for them. The marks on either
    side say where the hidden ones must be."""
    start, end = (line.left, line.right) if level else (line.top, line.bottom)
    halves = _dashed_halves(p, line, level, start, end)
    if not halves:
        return None
    a, b = halves
    ink = p.ink if level else p.ink.T
    columns = _hidden_marks(a, b, start, end)
    columns = columns[(columns >= 0) & (columns < ink.shape[1])]
    if not len(columns):
        return None
    inked = ink[int(a.near):int(a.far) + 1][:, columns].any(0)
    beside = ink[max(0, int(a.near) - 2), columns] | ink[min(len(ink) - 1, int(a.far) + 2), columns]
    alone = np.count_nonzero(inked & (beside == 0))  # a mark between the letters, not a part of one
    return (a.near + a.far) / 2 if inked.mean() >= 0.8 and alone >= 2 else None


def _hidden_marks(a: Chain, b: Chain, start: int, end: int) -> Any:
    """The px where the marks of a dashed line stand behind the words, counted on from both sides."""
    middle, k = (start + end) / 2, np.arange(1, 60)
    before, after = a.last + k * a.period, b.start - k * b.period
    marks = np.r_[before[before <= middle], after[after > middle]]
    spans = [np.arange(round(max(m, start - 2)), round(min(m + a.mark - 1, end + 2)) + 1) for m in marks.tolist()]
    return np.concatenate(spans or [np.zeros(0)]).astype(int)


def _dashed_halves(p: Picture, line: Line, level: bool, start: int, end: int) -> Optional[Tuple[Chain, Chain]]:
    """The marks before and behind the words that belong to one dashed line."""
    c = line.height
    near, far = (line.top, line.bottom) if level else (line.left, line.right)
    chains = [q for q in p.chains if q.level == level and near + 0.1 * c < (q.near + q.far) / 2 < far - 0.1 * c]
    before = [q for q in chains if -1.5 * c <= start - q.last <= 2 * q.period]
    after = [q for q in chains if -1.5 * c <= q.start - end <= 2 * q.period]
    return next(((a, b) for a, b in product(before, after) if _one_line(a, b)), None)


def _one_line(a: Chain, b: Chain) -> bool:
    return a is not b and abs(a.near - b.near) <= 1 and abs(a.period - b.period) <= 1


def _on_curves(p: Picture, lines: Sequence[Line]) -> List[Finding]:
    """A curve or a slanted line through words: a thin piece much taller than letters, with letters on both sides."""
    out: Dict[Tuple[int, int], Finding] = {}
    seam = cv2.dilate(p.seam, np.ones((7, 7), np.uint8))
    thin = (np.maximum(p.wide, p.tall) >= 24) & (p.size < 0.4 * p.wide * p.tall) & (p.radius <= 4) & (p.size >= 20)
    thin[0] = False
    for k in np.flatnonzero(thin).tolist():
        frame = (slice(p.top[k], p.bottom[k] + 1), slice(p.left[k], p.right[k] + 1))
        if np.count_nonzero(p.shape_of(k) & (seam[frame] > 0)) > 0.4 * p.size[k]:
            continue  # what is left of a border
        for line in lines:
            rect = _curve_in(p, k, line, lines) if _reaches(p, k, line) else None
            if rect:
                out.setdefault((int(rect[0]), int(rect[1]) // 8), Finding("on-line", rect, "across", float(p.tall[k]), "a curve or a slanted line"))
    return list(out.values())


def _reaches(p: Picture, k: int, line: Line) -> bool:
    """Does a thin piece come near the words and go on well above or below them."""
    c = line.height
    if line.top > p.bottom[k] or line.bottom < p.top[k] or line.left - 0.7 * c > p.right[k] or line.right + 0.7 * c < p.left[k]:
        return False
    own = k in line.pieces and p.tall[k] >= 1.9 * c and line.tall >= 1.9 * c
    if max(line.top - p.top[k], p.bottom[k] - line.bottom) < 0.6 * c and not own:
        return False
    return max(p.wide[k], p.tall[k]) > 2.6 * c or p.holes(k) < 1  # else a round icon beside the words


def _curve_in(p: Picture, k: int, line: Line, lines: Sequence[Line]) -> Optional[Tuple[float, float, float, float]]:
    """The words a thin piece passes between, or None when it only comes near them."""
    c, top = line.height, max(0, int(line.base - line.height))
    x0 = max(0, int(line.left - 5 * c))
    band = p.piece[top:int(line.base) + 1, x0:int(line.right + 5 * c)] == k
    columns = np.flatnonzero(band.any(0)) + x0
    others = [o for o in lines if o is not line and abs(o.base - line.base) <= 0.25 * c and 0.65 <= o.height / c <= 1.5]
    lefts, rights = _letter_ends(p, k, line, others)
    for part in np.split(columns, np.flatnonzero(np.diff(columns) > 0.7 * c) + 1):
        if not len(part) or part[0] > line.right + 0.7 * c or part[-1] < line.left - 0.7 * c:
            continue
        a, b = int(part[0]), int(part[-1])
        rows = starts_of(band[:, a - x0:b + 1 - x0]).sum(1)
        rows = rows[rows > 0]
        if len(rows) >= 0.6 * c and rows.mean() >= 2.6 and b - a >= 2.6 * c:  # the words are in one piece with it
            return _whole(line, others, min(line.left, a), max(line.right, b))
        if np.any((rights < a + 0.3 * c) & (a - rights < 0.8 * c)) and np.any((lefts > b - 0.3 * c) & (lefts - b < 0.8 * c)):
            return _whole(line, others, line.left, line.right)
    return None


def _letter_ends(p: Picture, k: int, line: Line, others: Sequence[Line]) -> Tuple[Any, Any]:
    """Left and right ends of the letters of these words (without piece ``k``) and of the words beside them."""
    own = line.pieces
    own = own[(own != k) & (p.tall[own] >= 0.42 * line.height) & (np.abs(p.colour[own] - line.colour).max(1) <= 60)]
    return np.r_[p.left[own], [o.left for o in others]], np.r_[p.right[own], [o.right for o in others]]


def _whole(line: Line, others: Sequence[Line], left: int, right: int) -> Tuple[float, float, float, float]:
    """The frame of the words and of the other words of their sentence."""
    for o in others:
        if o.right > left - 0.8 * line.height and o.left < right + 0.8 * line.height:
            left, right = min(left, o.left), max(right, o.right)
    return left, line.top, right + 1, line.bottom + 1


def _on_lines_melted(p: Picture) -> List[Finding]:
    """Small words that melted into one piece with the line drawn through them."""
    tall = (p.tall > LETTER) & (p.wide >= 14) & (p.size < 0.4 * p.wide * p.tall)
    tall[0] = False
    out = []
    for k in np.flatnonzero(tall).tolist():
        for left, top, right, bottom in _bands(p.shape_of(k)):
            x, y = int(p.left[k]), int(p.top[k])
            out.append(Finding("on-line", (x + left, y + top, x + right, y + bottom), "across", float(p.tall[k]), "a line through small words"))
    return out


def _bands(shape: Any) -> Iterator[Tuple[int, int, int, int]]:
    """Rows of many strokes between rows of one stroke: letters on a line."""
    strokes, inked = starts_of(shape).sum(1), shape.sum(1)

    def single(rows: slice, n: int) -> bool:
        return bool(len(strokes[rows]) >= 0.5 * n and np.mean(strokes[rows] <= 1) >= 0.7 and np.median(inked[rows]) <= max(6, 0.6 * n))

    many = np.flatnonzero(strokes >= 3)
    for band in np.split(many, np.flatnonzero(np.diff(many) > 1) + 1):
        n = len(band)
        if not 5 <= n <= LETTER or strokes[band].max() < 4:
            continue
        top, bottom = int(band[0]), int(band[-1]) + 1
        columns = np.flatnonzero(shape[top:bottom].any(0))
        left, right = int(columns[0]), int(columns[-1]) + 1
        if (right - left >= 2.2 * n and single(slice(max(0, top - n), top), n) and single(slice(bottom, bottom + n), n)
                and 0.2 <= shape[top:bottom, left:right].mean() <= 0.75):
            yield left, top, right, bottom


# -- the end of the words -----------------------------------------------------------------------------------

def _at_borders(p: Picture, line: Line) -> List[Seen]:
    """Words that end at a border: cut by it (no clean px between them) or nearly touching it."""
    out = []
    usual = float(np.median(p.tall[line.pieces]))
    for side in ("left", "right"):
        lefts, rights = p.left[line.pieces], p.right[line.pieces]
        end = line.pieces[lefts <= lefts.min() + 2] if side == "left" else line.pieces[rights >= rights.max() - 2]
        if np.any(np.abs(p.colour[end] - line.colour).max(1) > 60) or p.tall[end].max() > max(1.8 * usual, 1.3 * line.height):
            continue  # an icon beside the words
        gap = _gap(p, line, side)
        if gap is None or gap > max(1.5, 0.32 * line.height):
            continue
        if gap < 1:
            out.append(Seen(Finding("cut", line.rect, side, 0.0, "nothing is left between the words and the border")))
        elif len(line.pieces) >= 4 or line.wide >= 2.6 * line.height:
            out.append(Seen(Finding("touches", line.rect, side, gap, f"{gap:.0f} px between the words and the border")))
    return out


def _gap(p: Picture, line: Line, side: str) -> Optional[float]:
    """Clean px between the words and the border of their area on this side, 0 when they run into it; None when
    no border stands within one letter."""
    c = line.height
    reach, pad = int(c) + 6, max(3, int(0.35 * c))
    if side == "right":
        columns = np.arange(line.right - 1, min(p.width, line.right - 1 + reach))
    else:
        columns = np.arange(line.left + 1, max(-1, line.left + 1 - reach), -1)
    if len(columns) < 5:
        return None
    under = slice(max(0, int(line.right - 1.5 * c)), line.right - 1) if side == "right" else slice(line.left + 2, int(line.left + 1.5 * c) + 1)
    home = int(np.bincount(p.area[[max(0, line.top - 2), min(p.height - 1, line.bottom + 2)], under].ravel()).argmax())
    rows = np.arange(max(0, line.top - pad), min(p.height, line.bottom + 1 + pad))
    own = (rows >= line.top) & (rows <= line.bottom)
    keep = own | (p.area[rows, (line.left + line.right) // 2] == home)
    beyond = p.area[np.ix_(rows, columns)] != home
    ends = beyond.any(1)
    if np.count_nonzero(keep & ends) < 0.85 * np.count_nonzero(keep):
        return None
    rows, own, beyond = rows[keep & ends], own[keep & ends], beyond[keep & ends]
    first = beyond.argmax(1)  # per row: where the area ends, counted from the words
    other = int(np.bincount(p.area[rows, columns[first]]).argmax())
    if p.within(other, home) or not p.shows(home, other):
        return None  # a box beside the words, not the one around them
    if p.thickness(home, other) < 1 and _highlight(p, line, home):
        return None
    box = np.ix_(rows, columns)
    return _clean(p.diff[box].astype(np.int32), p.ink[box] > 0, np.isin(p.piece[box], line.pieces), own, first,
                  max(p.ink_level, 0.3 * float(np.median(p.contrast[line.pieces]))), p.tol, c)


def _clean(diff: Any, ink: Any, letters: Any, own: Any, first: Any, pale: float, tol: int, c: float) -> Optional[float]:
    """The clean px of ``_gap`` from what stands beside the end of the words: a row per row of the picture, columns
    counted from the words outwards. ``own`` are the rows of the words, the others show the border alone."""
    free = ~own if np.count_nonzero(~own) >= 2 else np.ones(len(own), bool)
    edge = _inner_edge(diff[free], first[free], tol)
    if np.mean(np.abs(edge - np.median(edge)) <= 1) >= 0.75:  # a straight border: one column for all rows
        at, full = int(np.median(edge)), ink[free].mean(0) >= 0.6
        while at > 0 and full[at - 1]:
            at -= 1  # the soft inner side of the line
        sliver = diff[:, max(0, at - 1)] > pale  # of a cut letter
        if at >= 1 and np.count_nonzero(sliver & own) >= max(3, 0.3 * c) and not np.any(sliver & ~own):
            return 0.0
        edge = np.full(len(own), at)
    elif np.abs(np.diff(first)).max(initial=0) > 6:
        return None
    else:
        edge = _round_edge(ink, first)
    grown = _inwards(ink, edge - 1)
    if _cut_letter(grown >= 2, own, max(2, 0.14 * c)):
        return 0.0
    inked = (letters | ink) & (np.arange(diff.shape[1]) < (edge - grown)[:, None])  # half a letter may not have been read as one
    rows = own & inked.any(1)
    if np.count_nonzero(rows) < (2 if np.count_nonzero(own) >= 9 else 1):
        return None
    gaps = np.sort(edge[rows] - (inked.shape[1] - inked[rows][:, ::-1].argmax(1)))
    return float(max(0, gaps[min(1, len(gaps) - 1)]))


def _cut_letter(grown: Any, own: Any, least: float) -> bool:
    """Ink that grows out of the border in rows of the words only; near a round corner it goes on above or below."""
    runs = np.flatnonzero(np.diff(np.r_[False, grown, False].astype(np.int8))).reshape(-1, 2)
    return any(own[s:e].all() and e - s >= least for s, e in runs)


def _round_edge(ink: Any, first: Any) -> Any:
    """Per row: the inner side of a round or a slanted border."""
    near = ink & (np.abs(np.arange(ink.shape[1]) - first[:, None]) <= 3)
    outer = np.where(near.any(1), near.shape[1] - 1 - near[:, ::-1].argmax(1), first)
    edge = outer - _inwards(ink, outer)
    return np.maximum(edge, first - int(np.percentile(first - edge, 40)) - 1)


def _inwards(ink: Any, at: Any) -> Any:
    """Per row: how many px of ink stand in one run from column ``at`` towards the words."""
    k = np.arange(ink.shape[1])
    gap = ~ink & (k <= at[:, None])
    return np.maximum(0, at - np.where(gap.any(1), ink.shape[1] - 1 - gap[:, ::-1].argmax(1), -1))


def _inner_edge(diff: Any, first: Any, tol: int) -> Any:
    """Per row: where the drawn border begins, seen from the words."""
    zone = np.abs(np.arange(diff.shape[1]) - first[:, None]) <= 3
    level = max(tol + 3, 0.45 * float(np.median(np.where(zone, diff, 0).max(1))))
    drawn = zone & (diff > level)
    return np.where(drawn.any(1), drawn.argmax(1), first)


def _cut_feet(p: Picture, lines: Sequence[Line]) -> List[Finding]:
    """The last line of a paragraph ends above the row its letters should stand on; the two lines above it say
    where that is."""
    order = sorted((line for line in lines if line.wide >= 3 * line.height), key=lambda line: line.base)
    out = []
    for i, line in enumerate(order):
        c = line.height
        above = next((o for o in reversed(order[max(0, i - 40):i]) if 1.15 * c <= line.base - o.base <= 3 * c and _same_paragraph(o, line)), None)
        cut = _cut_row(p, line, line.base - above.base) if above else None
        if cut:
            out.append(cut)
    return out


def _same_paragraph(a: Line, b: Line) -> bool:
    return bool(abs(a.left - b.left) <= 0.5 * b.height and abs(a.height - b.height) <= 0.3 * b.height and np.abs(a.colour - b.colour).max() <= 40)


def _cut_row(p: Picture, line: Line, step: float) -> Optional[Finding]:
    """What stands where the next line of a paragraph belongs, when its feet are missing."""
    c, stand = line.height, line.base + step
    row = ((p.top >= line.top + step - max(1, 0.08 * c)) & (p.bottom <= stand + 0.45 * c) & (p.left >= line.left - 0.5 * c)
           & (p.right <= line.right + 4 * c) & (p.tall >= 2) & (p.tall <= 1.3 * c))
    row[0] = False
    parts = np.flatnonzero(row)
    parts = parts[np.abs(p.colour[parts] - line.colour).max(1) <= 70]
    if len(parts) < 3 or p.wide[parts].sum() < 2 * c:
        return None
    end = int(p.bottom[parts].max())
    level = p.wide[parts[p.bottom[parts] >= end - int(p.soft)]].sum() >= 0.55 * p.wide[parts].sum()
    if not level or not max(1.6, 0.13 * c) <= stand - end <= 0.85 * c or end + 3 >= p.height:
        return None
    x0, y0, x1 = int(p.left[parts].min()), int(p.top[parts].min()), int(p.right[parts].max())
    if np.mean(p.area[end + 3, x0:x1 + 1:3] == p.area[max(0, y0 - 2), x0:x1 + 1:3]) < 0.7:
        return None  # it ends at a border: a list that scrolls
    return Finding("cut", (x0, y0, x1 + 1, end + 1), "bottom", 0.0, f"the line ends {stand - end:.0f} px above its base line")


def _at_picture_edge(p: Picture, line: Line, first: bool, last: bool) -> List[Finding]:
    strong, out = 0.55 * np.median(p.contrast[line.pieces]), []
    rows, columns = slice(line.top, line.bottom + 1), slice(line.left, line.right + 1)
    if line.left <= 0 and np.any(p.diff[rows, 0] > strong) and not _cropped(p, line, True):
        out.append("left")
    if line.right >= p.width - 1 and np.any(p.diff[rows, -1] > strong) and not _cropped(p, line, False):
        out.append("right")
    if first and line.top <= 0 and np.count_nonzero(p.diff[0, columns] > strong) >= 0.12 * line.wide:
        out.append("top")
    if last and line.bottom >= p.height - 1 and np.count_nonzero(p.diff[-1, columns] > strong) >= 0.12 * line.wide:
        out.append("bottom")
    return [Finding("cut", line.rect, side, 0.0, "the edge of the picture") for side in out]


def _cropped(p: Picture, line: Line, left: bool) -> bool:
    """Other things end at this edge too: the picture was cropped to its content, the words are whole."""
    if left:
        ends = (p.diff[:, 0] > p.ink_level) | (p.diff[:, 1] > p.ink_level) | (p.area[:, 0] != p.area[:, min(p.width - 1, 3)])
    else:
        ends = p.area[:, -1] != p.area[:, max(0, p.width - 4)]
    m = int(0.8 * line.height)
    ends[max(0, line.top - m):line.bottom + 1 + m] = False
    return bool(np.count_nonzero(ends) >= (4 if left else 10))


# -- words over words ---------------------------------------------------------------------------------------

def _on_text(p: Picture, line: Line) -> List[Finding]:
    """Letters over letters melt into pieces with many small holes, or set twice the strokes on the same width, or
    stand on two base lines closer than a line."""
    c, own = line.height, line.pieces
    if c < 7 or line.wide < 1.5 * c:
        return []

    def found(x0: float, x1: float, why: str) -> List[Finding]:
        return [Finding("on-text", (int(x0), line.top, int(x1) + 1, line.bottom + 1), "over", float(x1 - x0), why)]

    for k in own[(p.wide[own] >= 1.15 * c) & (p.tall[own] >= 0.55 * c) & (p.size[own] <= 0.72 * p.wide[own] * p.tall[own])].tolist():
        holes = p.holes(k)
        if holes >= 6 and holes * c >= 2.3 * p.wide[k] and not _struck(p.shape_of(k)) and not _framed(p.shape_of(k)):
            return found(p.left[k], p.right[k], f"{holes} holes in one piece of ink")
    blot = _blot_beside(p, line)
    if blot is not None:
        return found(p.left[blot], p.right[blot], "letters that melted into no letter")
    dense = _dense(p, line)
    if dense:
        return found(*dense)
    tall = own[p.tall[own] >= 0.55 * c]
    if len(tall) >= 6 and line.tall >= 1.45 * c:
        feet = p.bottom[tall]
        low, high = np.percentile(feet, (20, 80))
        if 0.4 * c <= high - low <= 1.05 * c and np.mean(np.minimum(np.abs(feet - low), np.abs(feet - high)) <= 0.12 * c) >= 0.7:
            return found(line.left, line.right, f"two base lines {high - low:.0f} px apart")
    return []


def _blot_beside(p: Picture, line: Line) -> Optional[int]:
    """A piece right beside the letters, of their ink, too large for a letter and with holes: two words in one place."""
    c = line.height
    near = ((p.left <= line.right + 0.35 * c) & (p.right >= line.left - 0.35 * c) & (p.top < line.base - 0.3 * c) & (p.bottom > line.base - 0.6 * c)
            & (p.tall >= 0.7 * c) & (p.tall <= 2.4 * c) & (p.wide <= 8 * c) & ((p.tall >= 1.35 * c) | (p.wide >= 1.3 * c))
            & (p.size >= 0.28 * p.wide * p.tall) & (p.size <= 0.75 * p.wide * p.tall))
    near[0] = False
    near[line.pieces] = False
    for k in np.flatnonzero(near):
        if np.abs(p.colour[k] - line.colour).max() <= 60 and p.holes(k) >= 2 and not _struck(p.shape_of(k)) and not _framed(p.shape_of(k)):
            return int(k)
    return None


def _dense(p: Picture, line: Line) -> Optional[Tuple[float, float, str]]:
    """The part of a line with too many strokes on the width of a letter, where letters melted too."""
    c = line.height
    y0, y1, w = int(round(line.base - 0.62 * c)), int(round(line.base - 0.06 * c)), int(1.6 * c)
    if c < 10 or y1 - y0 < 4 or y0 < 0 or line.wide < w:
        return None
    rows = p.ink[y0:y1 + 1, line.left:line.right + 1]
    total = np.r_[0, np.cumsum(starts_of(rows).mean(0))]
    at = np.arange(0, rows.shape[1] - w + 1, max(1, int(0.4 * c)))
    strokes = (total[at + w] - total[at]) * c / w
    often = len(strokes) >= 3 and np.sort(strokes)[-3] >= 3.35
    many = np.flatnonzero(strokes >= (3.35 if often else 3.7))
    if not len(many) or _struck(rows):
        return None
    x0, x1 = line.left + int(at[many[0]]), line.left + int(at[many[-1]]) + w
    wide = line.pieces[(p.wide[line.pieces] >= 1.3 * c) & (p.right[line.pieces] >= x0) & (p.left[line.pieces] <= x1)]
    return (x0, x1, f"{strokes.max():.1f} strokes on the width of a letter") if any(p.holes(k) >= 2 for k in wide) else None


def _struck(rows: Any) -> bool:
    """Is a row inked over the whole width: struck through or underlined. (The top bars of letters make one at the top.)"""
    full = np.flatnonzero(rows.mean(1) >= 0.9)
    return bool(len(full) and full[0] > 0.25 * len(rows))


def _framed(shape: Any) -> bool:
    """Full straight sides: a box melted with its words."""
    top, bottom, left, right = (shape[:2].any(0).mean(), shape[-2:].any(0).mean(), shape[:, :2].any(1).mean(), shape[:, -2:].any(1).mean())
    return bool(min(top, bottom) >= 0.68 or sum(side >= 0.8 for side in (top, bottom, left, right)) >= 3)
