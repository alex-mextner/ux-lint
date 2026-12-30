"""Behavioural tests for ``check-pictures --composition`` of ``agenttools_uxlint``: large empty places, little drawn
on much ground, everything on one side.

Run: ``uv run --with pytest --with numpy --with opencv-python-headless pytest
tests/test_agenttools_uxlint_composition.py -q``. The pictures are drawn here.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, List, Sequence, Tuple

import pytest

_LIB = Path(__file__).resolve().parent.parent / "lib"
if str(_LIB) not in sys.path:
    sys.path.insert(0, str(_LIB))

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")

from agenttools_uxlint import check  # noqa: E402


def _board(boxes: Sequence[Tuple[int, int, int, int]], ground: int = 24) -> Any:
    """A picture of 1200 x 800 with boxes (left, top, right, bottom) that have lines of text in them."""
    img = np.full((800, 1200, 3), ground, np.uint8)
    for left, top, right, bottom in boxes:
        cv2.rectangle(img, (left, top), (right, bottom), (150, 130, 90), 2)
        for y in range(top + 30, bottom - 8, 30):
            cv2.putText(img, "some words in a box of the drawing", (left + 12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (230, 230, 230), 1, cv2.LINE_AA)
            img[top + 3:bottom - 2, right + 1:] = img[top + 3:bottom - 2, right + 1:] if right >= 1199 else ground
    return img


FULL = [(x, y, x + 360, y + 230) for x in (30, 420, 810) for y in (20, 280, 540)]


def _found(tmp_path: Path, capsys: pytest.CaptureFixture, img: Any, kind: str) -> Tuple[int, List[dict]]:
    cv2.imwrite(str(tmp_path / "board.png"), img)
    code = check.pictures([str(tmp_path / "board.png"), "--composition", kind, "--out", str(tmp_path / "out")])
    capsys.readouterr()
    listed = json.loads((tmp_path / "out" / "findings.json").read_text(encoding="utf-8"))
    return code, [f for f in listed["findings"] if f["level"] == "L4"]


@pytest.mark.parametrize("kind", ["drawing", "screen"])
def test_a_well_filled_picture_is_fine(tmp_path: Path, capsys: pytest.CaptureFixture, kind: str) -> None:
    assert _found(tmp_path, capsys, _board(FULL), kind) == (0, [])


def test_a_screen_with_a_huge_empty_place_is_a_warning_that_shows_the_place(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    code, found = _found(tmp_path, capsys, _board([(820, 20, 1180, 780)], 250), "screen")
    empty = next(f for f in found if f["kind"] == "empty")
    left, top, right, bottom = empty["rect"]
    assert code == 0 and empty["warning"] and left <= 30 and top <= 30 and 700 <= right <= 830 and bottom >= 770
    assert [f["side"] for f in found if f["kind"] == "one-sided"] == ["right"]


def test_a_narrow_chain_of_boxes_on_a_wide_ground_is_thin_for_a_drawing_but_not_for_a_screen(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    chain = _board([(420, y, 780, y + 90) for y in (30, 230, 430, 630)])
    assert "thin" in [f["kind"] for f in _found(tmp_path, capsys, chain, "drawing")[1]]
    assert _found(tmp_path, capsys, chain, "screen") == (0, [])


def test_without_being_asked_nothing_is_said_about_the_filling(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    cv2.imwrite(str(tmp_path / "board.png"), _board([(820, 20, 1180, 780)], 250))
    assert check.pictures([str(tmp_path / "board.png"), "--out", str(tmp_path / "out")]) == 0
    capsys.readouterr()
    assert not [f for f in json.loads((tmp_path / "out" / "findings.json").read_text(encoding="utf-8"))["findings"] if f["level"] == "L4"]
