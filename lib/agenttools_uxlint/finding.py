"""What a check found, and how it is shown: one line of text, one JSON entry, one frame in the picture.

WHAT THIS FILE IS
    ``Finding`` is the value every rule returns. ``RULES`` names the rules with their level (L1 technical ...
    L5 interaction, as in the levels of UX Lint) and whether they only warn. ``mark`` draws the findings into a
    copy of the picture.

HOW IT'S REACHED
    ``text_fit``, ``measure`` make findings; ``check`` shows them.

INVARIANTS
    * ``rect`` is left, top, right, bottom in px of the picture (or CSS px of the page) the finding is about.
    * Rule ids are stable: a report of last month names the same rule.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, NamedTuple, Sequence, Tuple

Rect = Tuple[float, float, float, float]


class Rule(NamedTuple):
    id: str
    level: str
    warning: bool
    says: str  # with {side}, {px}, {why}


RULES: Dict[str, Rule] = {
    "crosses": Rule("text.crosses-border", "L1", False, "the text sticks out of its box {side} by {px:.0f} px"),
    "cut": Rule("text.cut", "L1", False, "the text is cut {side}"),
    "on-line": Rule("text.on-line", "L1", False, "the text lies on a line"),
    "on-text": Rule("text.on-text", "L1", False, "the text lies on other text"),
    "touches": Rule("text.touches-border", "L1", True, "the text stands {px:.0f} px from its border {side}"),
    "contrast": Rule("text.contrast", "L1", False, "the text stands out too little from its ground, {why}"),
    "wall": Rule("prose.wall-of-text", "L3", True, "a wall of text, {why}"),
    "empty": Rule("composition.empty-place", "L4", True, "a large place is empty, {why}"),
    "thin": Rule("composition.thin", "L4", True, "little is drawn on much ground, {why}"),
    "one-sided": Rule("composition.one-sided", "L4", True, "the weight lies {side}, {why}"),
    "popup-outside": Rule("interaction.popup-outside", "L5", False, "a press outside does not close what this opens"),
    "popup-frame": Rule("interaction.popup-frame", "L5", False, "a press inside a frame of the page does not close what this opens"),
    "popup-esc": Rule("interaction.popup-esc", "L5", False, "Esc does not close what this opens"),
    "popup-again": Rule("interaction.popup-again", "L5", True, "a second press does not close what this opens"),
    "popup-away": Rule("interaction.popup-away", "L5", True, "what this opens stays when the focus goes elsewhere"),
    "popup-focus": Rule("interaction.popup-focus", "L5", True, "Esc closes what this opens and leaves the focus nowhere"),
}
SIDES = {"left": "on the left", "right": "on the right", "top": "at the top", "bottom": "at the bottom"}


@dataclass
class Finding:
    kind: str  # a key of RULES
    rect: Rect  # the words
    side: str  # left, right, top, bottom; across, along (a line); over (other words)
    px: float  # how far it sticks out, or how little is left to the border
    why: str = ""  # what was seen or measured, for whoever doubts it
    text: str = ""  # the words, where a page tells them
    where: str = ""  # the picture, or the page and its width
    unsure: bool = False  # only a warning, although its rule names faults
    element: str = ""  # the element of the page, as a CSS selector

    @property
    def rule(self) -> Rule:
        return RULES[self.kind]

    @property
    def warning(self) -> bool:
        return self.unsure or self.rule.warning

    def sentence(self) -> str:
        said = self.rule.says.format(side=SIDES.get(self.side, ""), px=self.px, why=self.why).rstrip()
        return f'{said}: "{self.text}"' if self.text else said

    def entry(self) -> Dict[str, Any]:
        rule = self.rule
        entry = asdict(self)
        del entry["unsure"]
        return {**entry, "rect": [round(float(v), 1) for v in self.rect], "px": round(float(self.px), 1), "rule": rule.id,
                "level": rule.level, "warning": self.warning, "says": self.sentence()}


def meet(a: Sequence[float], b: Sequence[float]) -> bool:
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def mark(img: Any, found: Sequence[Finding], scale: float = 1.0) -> Any:
    """A copy of the picture with a numbered frame around every finding."""
    import cv2

    out = img.copy()
    thick = max(2, round(min(img.shape[:2]) / 400))
    for number, finding in enumerate(found, 1):
        x0, y0, x1, y1 = (int(round(v * scale)) for v in finding.rect)
        color = (0, 160, 255) if finding.warning else (40, 40, 230)
        cv2.rectangle(out, (x0 - 2 * thick, y0 - 2 * thick), (x1 + 2 * thick, y1 + 2 * thick), color, thick)
        size = 0.25 * thick + 0.15
        (w, h), _ = cv2.getTextSize(str(number), cv2.FONT_HERSHEY_SIMPLEX, size, thick)
        left, top = max(0, x0 - 2 * thick), max(0, y0 - 2 * thick - h - 6)
        cv2.rectangle(out, (left, top), (left + w + 6, top + h + 6), color, -1)
        cv2.putText(out, str(number), (left + 3, top + h + 2), cv2.FONT_HERSHEY_SIMPLEX, size, (255, 255, 255), thick, cv2.LINE_AA)
    return out
