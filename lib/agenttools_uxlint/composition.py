"""How a picture is filled: a large empty place, little drawn on much ground, everything on one side.

WHAT THIS FILE IS
    ``measure`` lays a grid over a picture and asks of every cell whether anything is drawn in it; from this map
    come the numbers in ``Filled``. ``check`` compares them with limits. The limits come from real pictures: a
    ``drawing`` (a diagram made for a text) must be better filled than a ``screen`` (a tool with a canvas, a page).

HOW IT'S REACHED
    ``check.pictures`` with ``--composition drawing`` or ``--composition screen``.

INVARIANTS
    * Only warnings: whether an empty place is a fault or a pause is for a person to say.
    * A place is empty when it is of one colour, whatever the colour: a large box with nothing in it counts too.
    * The numbers are shares of the picture, so they hold at every size.

WHAT IT CANNOT SEE
    Whether the drawing is beautiful, whether its colours fit, whether edges nearly line up, whether the empty place
    is meant.
"""

from __future__ import annotations

from typing import Any, Dict, List, NamedTuple, Tuple

import cv2
import numpy as np

from .finding import Finding, Rect

CELLS = 48  # along the longer side
EDGE = 10  # of 255: a smaller step between neighbours is a soft gradient, not a drawing


class Limits(NamedTuple):
    empty: float  # largest empty rectangle
    used: float  # least share with something in it
    aside: float  # weight away from the middle


LIMITS: Dict[str, Limits] = {"drawing": Limits(0.2, 0.62, 0.3), "screen": Limits(0.4, 0.2, 0.45)}


class Filled(NamedTuple):
    empty: float  # the largest empty rectangle, as a share of the picture
    where: Rect
    used: float  # share of the cells with something in or beside them
    aside: float  # how far the weight lies from the middle, 1 is at the edge
    toward: str  # left, right, top, bottom


def check(img: Any, kind: str) -> List[Finding]:
    """What is wrong with the filling of a picture (BGR); ``kind`` is a key of ``LIMITS``."""
    filled, limits, whole = measure(img), LIMITS[kind], (0, 0, img.shape[1], img.shape[0])
    out = []
    if filled.empty > limits.empty:
        out.append(Finding("empty", filled.where, "", 0, f"{filled.empty:.0%} of the picture in one piece"))
    if filled.used < limits.used:
        out.append(Finding("thin", whole, "", 0, f"something is drawn on {filled.used:.0%} of it"))
    if filled.aside > limits.aside:
        out.append(Finding("one-sided", whole, filled.toward, 0, f"{filled.aside:.0%} of the way from the middle to the edge"))
    return out


def measure(img: Any) -> Filled:
    height, width = img.shape[:2]
    cell = max(4, round(max(height, width) / CELLS))
    busy = _busy(img, cell)
    rows, columns = busy.shape
    ys, xs = np.nonzero(busy)
    if not len(xs):
        return Filled(1.0, (0, 0, width, height), 0.0, 0.0, "")
    free, (left, top, right, bottom) = _largest_empty(busy)
    off_x, off_y = 2 * (xs.mean() + 0.5) / columns - 1, 2 * (ys.mean() + 0.5) / rows - 1
    toward = ("left" if off_x < 0 else "right") if abs(off_x) >= abs(off_y) else ("top" if off_y < 0 else "bottom")
    around = cv2.dilate(busy.astype(np.uint8), np.ones((3, 3), np.uint8))
    where = (left * cell, top * cell, min(width, right * cell), min(height, bottom * cell))
    return Filled(free / busy.size, where, float(around.mean()), float(max(abs(off_x), abs(off_y))), toward)


def _busy(img: Any, cell: int) -> Any:
    """Which cells of the grid have an edge in them."""
    soft = cv2.GaussianBlur(img, (3, 3), 0).astype(np.int16)
    step = np.zeros(img.shape[:2], bool)
    step[:, 1:] |= np.abs(np.diff(soft, axis=1)).max(2) >= EDGE
    step[1:] |= np.abs(np.diff(soft, axis=0)).max(2) >= EDGE
    rows, columns = -(-img.shape[0] // cell), -(-img.shape[1] // cell)
    padded = np.zeros((rows * cell, columns * cell), bool)
    padded[:step.shape[0], :step.shape[1]] = step
    return padded.reshape(rows, cell, columns, cell).sum((1, 3)) >= 2


def _largest_empty(busy: Any) -> Tuple[int, Tuple[int, int, int, int]]:
    """The largest rectangle without a busy cell: (cells, (left, top, right, bottom))."""
    best, where = 0, (0, 0, 0, 0)
    tall = np.zeros(busy.shape[1] + 1, int)  # free cells above every column; the last one ends every rectangle
    for row, cells in enumerate(busy):
        tall[:-1] = np.where(cells, 0, tall[:-1] + 1)
        growing: List[Tuple[int, int]] = []  # (first column, height) of the rectangles that may still grow
        for column, high in enumerate(tall.tolist()):
            start = column
            while growing and growing[-1][1] >= high:
                start, height = growing.pop()
                if height * (column - start) > best:
                    best, where = height * (column - start), (start, row + 1 - height, column, row + 1)
            growing.append((start, high))
    return best, where
