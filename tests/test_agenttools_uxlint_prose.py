"""Behavioural tests for the ``prose.wall-of-text`` rule of ``agenttools_uxlint``: paragraphs that nobody reads to the
end, on a page and in a picture.

Run: ``uv run --with pytest --with pillow --with numpy --with opencv-python-headless --with playwright pytest
tests/test_agenttools_uxlint_prose.py -q``. The tests of pages drive a real browser and are skipped where none starts.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Callable, List, Tuple

import pytest

_LIB = Path(__file__).resolve().parent.parent / "lib"
if str(_LIB) not in sys.path:
    sys.path.insert(0, str(_LIB))

np = pytest.importorskip("numpy")
pytest.importorskip("cv2")
Image = pytest.importorskip("PIL.Image")
from PIL import ImageDraw, ImageFont  # noqa: E402

from agenttools_uxlint import check, text_fit  # noqa: E402
from agenttools_uxlint.config import chrome  # noqa: E402

SHORT = "The panel shows the value that wins. A click opens the file. Nothing is written until you say so. "
WINDING = ("The panel shows the value that wins in the place where it was written and also every other value that would win if the first one "
           "were taken away and a click on any of them opens the file at the line that holds it without writing anything. ")

Walls = Callable[[str], Tuple[int, List[dict]]]


@pytest.fixture
def walls(tmp_path: Path, capsys: pytest.CaptureFixture) -> Walls:
    """Checks one page; returns the exit code and the walls of text that were told."""
    try:
        from playwright.sync_api import sync_playwright

        with sync_playwright() as playwright:
            playwright.chromium.launch(executable_path=chrome()).close()
    except Exception:  # noqa: BLE001 - no playwright or no browser: the test is skipped
        pytest.skip("no browser starts here")

    def run(body: str) -> Tuple[int, List[dict]]:
        (tmp_path / "site").mkdir()
        html = f"<!doctype html><meta charset=utf-8><body style='background:#fff;color:#111;font:16px/1.5 sans-serif;width:700px'>{body}"
        (tmp_path / "site" / "index.html").write_text(html, encoding="utf-8")
        code = check.pages(["--site", str(tmp_path / "site"), "--widths", "900", "--out", str(tmp_path / "out")])
        capsys.readouterr()
        listed = json.loads((tmp_path / "out" / "findings.json").read_text(encoding="utf-8"))
        assert not listed["failed"]
        return code, [f for f in listed["findings"] if f["kind"] == "wall"]

    return run


def test_a_long_paragraph_of_winding_sentences_is_a_warning_with_size_reason_and_hint(walls: Walls) -> None:
    code, found = walls(f"<h2>Values</h2><p>{WINDING * 3}</p>")
    assert code == 0 and len(found) == 1 and found[0]["warning"] and found[0]["level"] == "L3"
    assert "characters" in found[0]["says"] and "one thought, one sentence" in found[0]["says"] and found[0]["text"].startswith("The panel")


def test_a_page_of_short_paragraphs_with_headings_and_lists_is_fine(walls: Walls) -> None:
    part = f"<h2>Values</h2><p>{SHORT * 3}</p><ul><li>{SHORT}</li><li>{SHORT}</li></ul>"
    assert walls(part * 6) == (0, [])


def test_a_long_paragraph_of_short_sentences_under_a_heading_is_fine_until_it_is_huge(walls: Walls) -> None:
    code, found = walls(f"<h2>Values</h2><p>{SHORT * 7}</p><h2>More</h2><p>{SHORT * 12}</p>")
    assert len(found) == 1 and found[0]["rect"][3] - found[0]["rect"][1] > 200


def test_marked_words_and_many_numbers_are_named_as_the_trouble(walls: Walls) -> None:
    marked = "<b>The panel</b> shows <code>the value</code> that <a href='#x'>wins here</a>. " * 16
    numbers = "It took 12 ms on 3 pages with 48 rows, 7 of 9 passed and 2 of 5 failed. " + SHORT * 7
    code, found = walls(f"<h2>One</h2><p>{marked}</p><h2>Two</h2><p>{numbers}</p>")
    said = " ".join(f["says"] for f in found)
    assert len(found) == 2 and "bold, code or a link" in said and "numbers in one sentence" in said


def _page_of_text(paragraphs: List[int]) -> Any:
    """A picture with paragraphs of so many lines each."""
    img, y = Image.new("RGB", (1000, 700), (255, 255, 255)), 40
    pen, font = ImageDraw.Draw(img), ImageFont.load_default(20)
    for lines in paragraphs:
        for _ in range(lines):
            pen.text((40, y), "the panel shows the value that wins and a click opens the file at that line of the code", (20, 24, 32), font, "ls")
            y += 30
        y += 30
    return np.asarray(img)[:, :, ::-1].copy()


def test_a_picture_with_one_block_of_many_lines_is_a_wall_and_with_short_paragraphs_is_not() -> None:
    assert [f.kind for f in text_fit.check(_page_of_text([12]))] == ["wall"]
    assert text_fit.check(_page_of_text([4, 4, 4])) == []


def test_a_card_that_links_to_another_text_is_not_ours_to_split(walls: Walls) -> None:
    assert walls(f"<h2>Said elsewhere</h2><div><a href='#x'>{WINDING * 5}</a></div>") == (0, [])


def test_closed_disclosure_does_not_count_hidden_text_as_prose(walls: Walls) -> None:
    assert walls(f"<details><summary>Guide</summary>{WINDING * 5}</details>") == (0, [])
