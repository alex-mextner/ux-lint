"""What is drawn in a picture: flat areas, the borders between them, long strokes and pieces of ink.

WHAT THIS FILE IS
    ``Picture`` takes a screenshot or a photo of a screen apart without knowing what drew it. Neighbouring
    pixels of one colour form flat areas; every other pixel belongs to the nearest area, so each pixel has a
    ground colour and everything that differs from it is ink. Ink along the seam of two areas is a border,
    long thin ink is a line, marks at equal distance are a dashed line, and the rest falls into pieces: letters
    and drawings. ``lines`` reads the pieces as lines of text.

HOW IT'S REACHED
    ``text_fit.check`` (and every other rule that looks at a picture alone).

INVARIANTS
    * Pixels are BGR ``uint8``, as OpenCV reads them; nothing here changes the picture it was given.
    * Arrays that describe pieces share one index, the label in ``piece``; index 0 is "no piece".
    * A JPEG (or any resampled picture) is told by its many tiny steps between pixels and read with wider limits.
"""

from __future__ import annotations

from typing import Any, Dict, List, NamedTuple, Tuple

import cv2
import numpy as np

LINE = 36  # px: ink in one row or column this long is a line, no letter
LETTER = 34  # px: taller pieces are no letters (larger ones are read on a smaller copy of the picture)
CORE = 11  # px: an area that holds no square of this size is narrow: a stroke, or free space between words


class Chain(NamedTuple):
    """A dashed or dotted line."""

    level: bool  # runs from left to right, not from top to bottom
    start: float  # where the first and the last mark begin, along the line
    last: float
    near: float  # its two sides, across the line
    far: float
    period: float
    mark: float  # length of one mark


def spread(channels: Any) -> Any:
    """The largest of the three channels of a difference."""
    blue, green, red = cv2.split(channels)
    return cv2.max(cv2.max(blue, green), red)


def _square(size: int) -> Any:
    return np.ones((size, size), np.uint8)


class Picture:
    def __init__(self, img: Any) -> None:
        self.img = img
        self.height, self.width = img.shape[:2]
        self._colours: Dict[int, Any] = {}
        flat = self._flat()
        self._areas(flat)
        kept, seams = self._borders()
        self._ink(kept, seams)
        self._pieces()
        self._chains()

    # -- flat areas ------------------------------------------------------------------------------------
    def _flat(self) -> Any:
        """Pixels whose four neighbours have their colour."""
        img = self.img
        right, down = spread(cv2.absdiff(img[:, 1:], img[:, :-1])), spread(cv2.absdiff(img[1:], img[:-1]))
        self.soft = np.count_nonzero((right > 0) & (right <= 4)) >= 0.02 * right.size  # JPEG, or resampled
        self.tol = 6 if self.soft else 2
        self.ink_level = 28 if self.soft else 18  # from here on a difference to the ground is ink
        flat = np.ones((self.height, self.width), np.uint8)
        same_x, same_y = (right <= self.tol).view(np.uint8), (down <= self.tol).view(np.uint8)
        flat[:, :-1] &= same_x
        flat[:, 1:] &= same_x
        flat[:-1] &= same_y
        flat[1:] &= same_y
        return flat

    def _areas(self, flat: Any) -> None:
        count, label, boxes, _ = cv2.connectedComponentsWithStats(flat, connectivity=4)
        w, h, size = boxes[:, 2], boxes[:, 3], boxes[:, 4]
        small, large = np.minimum(w, h), np.maximum(w, h)
        solid = (large >= 28) & (((size >= 90) & (small >= 4)) | ((size >= 60) & (small >= 2) & (large >= 8 * small)))
        solid[0] = False
        self._drop_strokes(flat, solid, label, boxes)
        inside = solid[label]
        if not inside.any():  # nothing flat at all: one ground for the whole picture
            inside[:] = True
        pixels, names = self.img.reshape(-1, 3), label.ravel()
        home = np.flatnonzero(inside)
        home = home[::max(1, len(home) // 500_000)]
        weight = np.bincount(names[home], minlength=count) + 1e-6
        self.mean = np.stack([np.bincount(names[home], pixels[home, c], count) / weight for c in range(3)], 1).astype(np.float32)
        near, far = _nearest(inside)
        colour = pixels[near]
        if self.soft:
            area = self._grown(label, inside)
            moved = np.flatnonzero(area.ravel()[far] != names[near])
            colour[moved] = np.round(self.mean[area.ravel()[far[moved]]]).astype(np.uint8)
        else:
            area = label.copy()
            area.ravel()[far] = names[near]
        ground = self.img.copy()
        ground.reshape(-1, 3)[far] = colour
        self.area, self.boxes, self.ground = area, boxes.copy(), ground
        self.diff = spread(cv2.absdiff(self.img, ground))

    def _grown(self, label: Any, inside: Any) -> Any:
        """JPEG noise eats into the areas: they grow up to the strongest edge and take what has their colour."""
        start = np.where(inside, label, 0).astype(np.int32)
        grown = start.copy()
        cv2.watershed(self.img, grown)
        far = np.flatnonzero(~inside)
        mine = np.maximum(0, grown.ravel()[far])
        like = (np.abs(self.img.reshape(-1, 3)[far].astype(np.float32) - self.mean[mine]).max(1) <= 14) & (mine > 0)
        start.ravel()[far[like]] = mine[like]
        near, far = _nearest(start > 0)
        start.ravel()[far] = start.ravel()[near]
        return start

    def _drop_strokes(self, flat: Any, solid: Any, label: Any, boxes: Any) -> None:
        """Thick lines and large letters are flat inside too. A narrow area that stands on the colour of the
        wide area around it is a stroke, not an area."""
        count, names, pixels = len(solid), label.ravel(), self.img.reshape(-1, 3)
        core = cv2.erode(flat, _square(CORE), borderType=cv2.BORDER_REPLICATE)
        wide = np.zeros(count, bool)
        wide[names[np.flatnonzero(core)]] = True
        wide &= solid
        narrow = solid & ~wide
        if not narrow.any() or not wide.any():
            return
        near, far = _nearest(wide[label])
        ground = self.img.copy()
        ground.reshape(-1, 3)[far] = pixels[near]
        step = spread(cv2.absdiff(self.img, ground))
        mine = names[far]
        pick = narrow[mine]
        apart = np.bincount(mine[pick], step.ravel()[far[pick]] > self.tol + 4, count)
        strokes = narrow & (apart >= 0.9 * np.maximum(1, np.bincount(mine[pick], minlength=count)))
        calm = step <= self.tol + 3
        for i in np.flatnonzero(strokes):
            x, y, w, h = boxes[i, :4]
            if min(w, h) <= 9:
                solid[i] = not self._between_likes(x, y, w, h)
            elif np.count_nonzero(calm[y:y + h, x:x + w]) >= 0.33 * w * h:  # much ground within its frame: a letter
                solid[i] = False

    def _between_likes(self, x: int, y: int, w: int, h: int) -> bool:
        """Has a narrow strip the same colour on both long sides (a line), or two (free space beside words)."""
        at = (np.arange(9) + 0.5) / 9
        if h <= w:
            along, sides, limit = (x + w * at).astype(int), (y - 4, y + h // 2, y + h + 3), self.height
        else:
            along, sides, limit = (y + h * at).astype(int), (x - 4, x + w // 2, x + w + 3), self.width
        before, own, after = ((self.img[v, along] if h <= w else self.img[along, v]).astype(np.int16)
                              for v in (min(max(0, s), limit - 1) for s in sides))
        alike = np.abs(before - after).max(1) <= self.tol + 8
        apart = np.minimum(np.abs(before - own).max(1), np.abs(after - own).max(1)) > self.tol + 4
        return bool((alike & apart).mean() >= 0.6)

    # -- borders: where two areas meet -----------------------------------------------------------------
    def _seams(self) -> Tuple[Any, Any, Any, Any]:
        """Every pixel where the area changes to the right or downwards, sorted by the pair of areas."""
        area, count = self.area, len(self.boxes)
        y1, x1 = np.nonzero(area[:, :-1] != area[:, 1:])
        y2, x2 = np.nonzero(area[:-1] != area[1:])
        first = np.r_[area[y1, x1], area[y2, x2]].astype(np.int64)
        second = np.r_[area[y1, x1 + 1], area[y2 + 1, x2]].astype(np.int64)
        key = np.minimum(first, second) * count + np.maximum(first, second)
        order = np.argsort(key, kind="stable")
        down = np.r_[np.zeros(len(y1), bool), np.ones(len(y2), bool)]
        return key[order], np.r_[y1, y2][order], np.r_[x1, x2][order], down[order]

    def _borders(self) -> Tuple[List[Tuple[Any, int]], Any]:
        """Join areas that only letters set apart; find how thick a line stands between the others."""
        key, ys, xs, down = self._seams()
        count = len(self.boxes)
        cuts = np.flatnonzero(key[1:] != key[:-1]) + 1
        starts, ends = np.r_[0, cuts][:len(key)], np.r_[cuts, len(key)][:len(key)]
        root = np.arange(count)
        kept = []
        for s, e in zip(starts.tolist(), ends.tolist()):
            a, b = divmod(int(key[s]), count)
            pick = np.arange(s, e) if e - s <= 160 else np.linspace(s, e - 1, 160).astype(int)
            same, open_ = self._meets(ys[pick], xs[pick], down[pick], a, b)
            if open_:
                one, two = _root(root, a), _root(root, b)
                root[max(one, two)] = min(one, two)
            else:
                kept.append((s, e, a, b, same, self._line_between(ys[pick], xs[pick], down[pick], a, b, same)))
        self._merge(root)
        return self._neighbours(kept, root), (ys, xs)

    def _meets(self, y: Any, x: Any, down: Any, a: int, b: int) -> Tuple[bool, bool]:
        """(have two areas one colour where they meet, is nothing but letters between them)."""
        y2, x2 = np.minimum(y + down, self.height - 1), np.minimum(x + ~down, self.width - 1)
        step = np.abs(self.ground[y, x].astype(np.int32) - self.ground[y2, x2]).max(1)
        if min(np.median(step), np.abs(self.mean[a] - self.mean[b]).max()) > max(3, self.tol - 2):
            return False, False
        between = np.maximum(self.diff[y, x], self.diff[y2, x2])
        strong = np.percentile(between, 75)
        return True, bool(strong <= (22 if self.soft else 8) or np.mean(between > 0.4 * strong) < 0.85)

    def _neighbours(self, kept: List[Tuple[int, int, int, int, bool, float]], root: Any) -> List[Tuple[Any, int]]:
        """Fill ``pairs`` and ``around``; returns every seam with half the thickness of its line."""
        self.pairs: Dict[Tuple[int, int], Tuple[bool, float]] = {}  # (same colour on both sides, thickness of the line)
        self.around: Dict[int, Dict[int, int]] = {}  # area -> neighbour -> px of their seam
        longest: Dict[Tuple[int, int], int] = {}
        borders = []
        for s, e, a, b, same, thick in kept:
            pair = (min(int(root[a]), int(root[b])), max(int(root[a]), int(root[b])))
            if pair[0] == pair[1]:
                continue
            for p, q in (pair, pair[::-1]):
                beside = self.around.setdefault(p, {})
                beside[q] = beside.get(q, 0) + e - s
            if e - s > longest.get(pair, 0):  # the longest stretch tells
                longest[pair], self.pairs[pair] = e - s, (same, thick)
            borders.append((slice(s, e), int(min(4, max(1, (thick + 1) // 2)))))
        return borders

    def _merge(self, root: Any) -> None:
        for i in range(len(root)):
            root[i] = _root(root, i)
        joined = np.flatnonzero(root != np.arange(len(root)))
        for i in joined.tolist():
            a, b = self.boxes[root[i]], self.boxes[i]
            x, y = min(a[0], b[0]), min(a[1], b[1])
            a[:] = (x, y, max(a[0] + a[2], b[0] + b[2]) - x, max(a[1] + a[3], b[1] + b[3]) - y, a[4] + b[4])
        if len(joined):
            self.area = root[self.area]

    def _line_between(self, y: Any, x: Any, down: Any, a: int, b: int, same: bool) -> float:
        """Thickness of the line drawn between two areas; 0 where only their colours change."""
        reach = np.arange(-6, 7)
        ys = np.where(down[:, None], np.clip(y[:, None] + reach, 0, self.height - 1), y[:, None])
        xs = np.where(down[:, None], x[:, None], np.clip(x[:, None] + reach, 0, self.width - 1))
        across = self.diff[ys, xs].astype(np.int32)
        at, n = 4 + across[:, 4:9].argmax(1), np.arange(len(y))
        peak = across[n, at]
        low, middle, high = np.percentile(peak, (25, 50, 75))
        if middle < (22 if self.soft else 10) or low < 0.45 * high:
            return 0.0
        if not same:  # a pixel between two colours is their blend, a line has a colour of its own
            colour, first, second = self.img[ys[n, at], xs[n, at]].astype(np.float32), self.mean[a], self.mean[b]
            way = second - first
            share = np.clip((colour - first) @ way / max(1.0, float(way @ way)), 0, 1)[:, None]
            if np.median(np.abs(colour - (first + share * way)).max(1)) < (13 if self.soft else 9):
                return 0.0
        inked = across >= 0.5 * peak[:, None]
        length = [int(np.argmin(np.r_[row[i:], False])) + int(np.argmin(np.r_[row[i::-1], False])) - 1 for row, i in zip(inked, at)]
        return float(max(1.0, np.percentile(length, 40)))

    def same_ground(self, a: int, b: int) -> bool:
        return self.pairs.get((min(a, b), max(a, b)), (False, 0.0))[0]

    def thickness(self, a: int, b: int) -> float:
        """Of the line drawn between two areas."""
        return self.pairs.get((min(a, b), max(a, b)), (False, 0.0))[1]

    def colour_of(self, area: int) -> Any:
        if area not in self._colours:
            x, y, w, h = self.boxes[area, :4]
            step = (slice(y, y + h, max(1, h // 30)), slice(x, x + w, max(1, w // 30)))
            own = self.ground[step][self.area[step] == area]
            self._colours[area] = np.median(own, 0) if len(own) else self.ground[y, x].astype(float)
        return self._colours[area]

    def alike(self, a: int, b: int, limit: float = 10) -> bool:
        return a == b or float(np.abs(self.colour_of(a) - self.colour_of(b)).max()) <= limit

    def shows(self, a: int, b: int) -> bool:
        """Can the border of two areas be seen: a line of its own, or two colours well apart."""
        return self.thickness(a, b) >= 1 or not self.alike(a, b, 9)

    def within(self, a: int, b: int) -> bool:
        """Is area ``a`` framed by area ``b``."""
        p, q = self.boxes[a], self.boxes[b]
        return bool(p[0] >= q[0] - 3 and p[1] >= q[1] - 3 and p[0] + p[2] <= q[0] + q[2] + 3 and p[1] + p[3] <= q[1] + q[3] + 3)

    def closed(self, area: int) -> bool:
        """Is it a box: one other area all around it, and not cut by the edge of the picture."""
        outside = [q for q, px in self.around.get(area, {}).items() if px >= 6 and not self.within(q, area)]
        x, y, w, h = self.boxes[area, :4]
        return len(outside) == 1 and x > 0 and y > 0 and x + w < self.width and y + h < self.height

    # -- ink -------------------------------------------------------------------------------------------
    def _ink(self, borders: List[Tuple[Any, int]], seams: Any) -> None:
        shape = (self.height, self.width)
        ys, xs = seams
        self.seam = np.zeros(shape, np.uint8)
        along = np.zeros(shape, np.uint8)
        for reach in range(1, 5):
            marks = np.zeros(shape, np.uint8)
            for part, r in borders:
                if r == reach:
                    marks[ys[part], xs[part]] = 1
            if marks.any():
                self.seam |= marks
                along |= cv2.dilate(marks, _square(2 * reach + 1))
        level = np.full_like(self.diff, self.ink_level)
        loudest = cv2.convertScaleAbs(cv2.dilate(self.diff, _square(11)), alpha=0.42)
        self.ink = (self.diff > cv2.max(level, loudest)).view(np.uint8)  # without the soft edge of the strokes
        faint = (self.diff > (13 if self.soft else 8)).view(np.uint8)
        self.levels, on_level = self._long(cv2.morphologyEx(faint, cv2.MORPH_OPEN, np.ones((1, LINE), np.uint8)), True)
        self.uprights, on_upright = self._long(cv2.morphologyEx(faint, cv2.MORPH_OPEN, np.ones((LINE, 1), np.uint8)), False)
        lines = (along & (self.diff > self.ink_level)) | on_level | on_upright
        self._clean = self.ink & ~lines  # letters without the lines that touch them
        closed = [cv2.morphologyEx(self._clean, cv2.MORPH_CLOSE, np.ones(k, np.uint8)) for k in ((7, 1), (1, 7))]
        self.letters = self._clean | ((closed[0] | closed[1]) & lines)  # and what the lines took out of them

    def _long(self, mask: Any, level: bool) -> Tuple[Any, Any]:
        """Long thin strokes ([x0, y0, x1, y1] each, and their mask) that run free for a part of their length and
        are as strong there at one end as at the other: rows of small letters and noise melt into strokes too."""
        _, label, boxes, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        ok = boxes[:, 3 if level else 2] <= 7
        ok[0] = False
        for i in np.flatnonzero(ok):
            x, y, w, h = boxes[i, :4]
            if level:
                beside = self.ink[max(0, y - 5):max(0, y - 1), x:x + w].any(0) | self.ink[y + h + 1:y + h + 5, x:x + w].any(0)
            else:
                beside = self.ink[y:y + h, max(0, x - 5):max(0, x - 1)].any(1) | self.ink[y:y + h, x + w + 1:x + w + 5].any(1)
            free = np.count_nonzero(~beside)
            ok[i] = free >= max(10, 0.12 * len(beside))
            if ok[i]:
                weak, strong = np.percentile(self.diff[y:y + h, x:x + w].max(0 if level else 1)[~beside], (20, 80))
                ok[i] = weak >= 0.55 * strong
        found = boxes[ok]
        return np.stack([found[:, 0], found[:, 1], found[:, 0] + found[:, 2] - 1, found[:, 1] + found[:, 3] - 1], 1), ok[label].view(np.uint8)

    # -- pieces ----------------------------------------------------------------------------------------
    def _pieces(self) -> None:
        count, self.piece, boxes, _ = cv2.connectedComponentsWithStats(self.letters, connectivity=8)
        x, y, w, h, size = boxes.T
        self.left, self.top, self.right, self.bottom = x, y, x + w - 1, y + h - 1
        self.wide, self.tall, self.size = w, h, size
        inked = np.flatnonzero(self.letters)
        mine, depth = self.piece.ravel()[inked], self.diff.ravel()[inked].astype(np.float32)
        weight = depth * depth  # the core of a stroke counts, its soft edge does not
        total = np.bincount(mine, weight, count) + 1e-6
        pixels = self.img.reshape(-1, 3)[inked]
        self.colour = np.stack([np.bincount(mine, weight * pixels[:, c], count) / total for c in range(3)], 1)
        self.contrast = np.bincount(mine, weight * depth, count) / total
        self.radius = np.zeros(count, np.int32)  # half the thickness of its thickest stroke
        left = self._clean
        for k in range(1, 12):
            if not left.any():
                break
            left = cv2.erode(left, _square(3), borderType=cv2.BORDER_CONSTANT, borderValue=0)
            self.radius[np.unique(self.piece.ravel()[np.flatnonzero(left)])] = k
        self.radius[0] = 0

    def shape_of(self, piece: int) -> Any:
        """The mask of a piece within its own frame."""
        frame = (slice(self.top[piece], self.bottom[piece] + 1), slice(self.left[piece], self.right[piece] + 1))
        return self.piece[frame] == piece

    def holes(self, piece: int) -> int:
        """Closed spots of ground within one piece."""
        ground = 1 - np.pad(self.shape_of(piece).astype(np.uint8), 1)
        _, _, spots, _ = cv2.connectedComponentsWithStats(ground, connectivity=4)
        return int(np.count_nonzero(spots[1:, 4] >= 2)) - 1  # the ground around it is one of them

    def _chains(self) -> None:
        """Dashed and dotted lines: small full marks of one size at one distance."""
        self.chains: List[Chain] = []
        self.dash = np.zeros(len(self.size), bool)
        full = self.size >= 0.72 * self.wide * self.tall
        for level in (True, False):
            along, across = (self.left, self.top) if level else (self.top, self.left)
            length, thick = (self.wide, self.tall) if level else (self.tall, self.wide)
            marks = np.flatnonzero(full & (thick <= 9) & (length >= 2) & (length <= 40))
            marks = marks[marks != 0]
            row = 2 * across[marks] + thick[marks]
            order = np.lexsort((along[marks], row))
            marks, row = marks[order], row[order]
            for part in np.split(marks, np.flatnonzero(np.diff(row) > 1) + 1):
                if len(part) >= 3:
                    self._chain(part[np.argsort(along[part])], level, along, across, length, thick)

    def _chain(self, marks: Any, level: bool, along: Any, across: Any, length: Any, thick: Any) -> None:
        at, size = along[marks].astype(float), length[marks].astype(float)
        step = np.diff(at)
        i = 0
        while i < len(step) - 1:
            j = i
            while j < len(step) and 3 <= step[j] <= 48 and abs(step[j] - step[i]) <= 1.01 and abs(size[j + 1] - size[i]) <= 1.01:
                j += 1
            if j - i >= 2:
                period, mark, own = float(at[j] - at[i]) / (j - i), float(np.median(size[i:j + 1])), marks[i:j + 1]
                if 0.24 * period <= mark <= 0.86 * period:  # dots far apart are the grid of a canvas
                    near = float(np.median(across[own]))
                    self.chains.append(Chain(level, float(at[i]), float(at[j]), near, near + float(np.median(thick[own])) - 1, period, mark))
                    self.dash[own] |= j - i >= 3
            i = max(j, i + 1)


def _root(root: Any, a: int) -> int:
    while root[a] != a:
        root[a] = root[root[a]]
        a = int(root[a])
    return a


def _nearest(inside: Any) -> Tuple[Any, Any]:
    """(flat index of the nearest pixel inside, flat index of the pixel) for every pixel outside."""
    outside = (~inside).view(np.uint8)
    _, index = cv2.distanceTransformWithLabels(outside, cv2.DIST_L1, 3, labelType=cv2.DIST_LABEL_PIXEL)
    home, far = np.flatnonzero(inside), np.flatnonzero(outside)
    return home[index.ravel()[far] - 1], far
