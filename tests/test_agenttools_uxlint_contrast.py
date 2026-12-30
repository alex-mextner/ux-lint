"""Behavioural tests for the ``text.contrast`` rule of ``agenttools_uxlint``: words that stand out too little from
their ground, measured in a picture and on a page.

Run: ``uv run --with pytest --with pillow --with numpy --with opencv-python-headless --with playwright pytest
tests/test_agenttools_uxlint_contrast.py -q``. The pictures are drawn here with known colours; the tests of pages
drive a real browser and are skipped where none starts.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, List, Tuple

import pytest

_LIB = Path(__file__).resolve().parent.parent / "lib"
if str(_LIB) not in sys.path:
    sys.path.insert(0, str(_LIB))

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")
Image = pytest.importorskip("PIL.Image")
from PIL import ImageDraw, ImageFont  # noqa: E402

from agenttools_uxlint import check, text_fit  # noqa: E402
from agenttools_uxlint.config import chrome  # noqa: E402
from agenttools_uxlint.finding import Finding  # noqa: E402

NAVY, BLACK, WHITE = (23, 32, 56), (0, 0, 0), (255, 255, 255)
WORDS = "a document card with a fixed header"


def _drawn(ink: Tuple[int, int, int], ground: Tuple[int, int, int], size: int = 15, scale: int = 2) -> Any:
    """One line of text, as OpenCV reads it; sizes are CSS px."""
    img = Image.new("RGB", (700 * scale, 120 * scale), ground)
    ImageDraw.Draw(img).text((30 * scale, 70 * scale), WORDS, ink, ImageFont.load_default(size * scale), "ls")
    return np.asarray(img)[:, :, ::-1].copy()


def _faint(img: Any, scale: float = 2) -> List[Finding]:
    return [f for f in text_fit.check(img, scale) if f.kind == "contrast"]


def _grey(ratio: float, ground: Tuple[int, int, int]) -> Tuple[int, int, int]:
    """The grey whose nominal contrast to the ground is just above ``ratio``."""
    def light(v: float) -> float:
        v /= 255
        return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4

    behind = sum(k * light(v) for k, v in zip((0.2126, 0.7152, 0.0722), ground))
    greys = [v for v in range(256) if (max(light(v), behind) + 0.05) / (min(light(v), behind) + 0.05) >= ratio]
    grey = max(greys) if behind > 0.2 else min(greys)
    return grey, grey, grey


def test_black_words_on_dark_navy_are_a_fault_with_the_measured_ratio() -> None:
    found = _faint(_drawn(BLACK, NAVY))
    assert len(found) == 1 and not found[0].warning
    assert "1.3:1" in found[0].sentence() and found[0].rule.level == "L1"


@pytest.mark.parametrize("ground", [WHITE, NAVY])
@pytest.mark.parametrize("size", [12, 15, 20])
def test_the_limit_of_normal_text_is_four_and_a_half_to_one(ground: Tuple[int, int, int], size: int) -> None:
    assert not _faint(_drawn(_grey(4.6, ground), ground, size))
    assert _faint(_drawn(_grey(3.8, ground), ground, size))


def test_large_text_may_have_three_to_one() -> None:
    grey = _grey(3.4, WHITE)
    assert not _faint(_drawn(grey, WHITE, 30))
    assert _faint(_drawn(grey, WHITE, 15))
    assert _faint(_drawn(_grey(2.4, WHITE), WHITE, 30))


def test_small_letters_whose_ink_never_shows_in_full_only_warn() -> None:
    found = _faint(_drawn(_grey(3.0, WHITE), WHITE, 10, scale=1), scale=1)
    assert found and all(f.warning for f in found)
    assert not _faint(_drawn(_grey(5.5, WHITE), WHITE, 10, scale=1), scale=1)


def test_words_that_run_from_a_dark_ground_onto_a_light_one_are_found() -> None:
    img = np.zeros((240, 1400, 3), np.uint8)
    img[:] = np.linspace(20, 245, 1400).astype(np.uint8)[None, :, None]  # a gradient
    board = Image.fromarray(img)
    ImageDraw.Draw(board).text((60, 140), WORDS + " and some more words on it", (240, 240, 240), ImageFont.load_default(40), "ls")
    assert _faint(np.asarray(board)[:, :, ::-1].copy())


def _checked(tmp_path: Path, capsys: pytest.CaptureFixture, body: str) -> Tuple[int, List[dict]]:
    try:
        from playwright.sync_api import sync_playwright

        with sync_playwright() as playwright:
            playwright.chromium.launch(executable_path=chrome()).close()
    except Exception:  # noqa: BLE001 - no playwright or no browser: the test is skipped
        pytest.skip("no browser starts here")
    (tmp_path / "site").mkdir()
    (tmp_path / "site" / "index.html").write_text(f"<!doctype html><meta charset=utf-8><body style='background:#fff;color:#111;font:16px sans-serif'>{body}", encoding="utf-8")
    code = check.pages(["--site", str(tmp_path / "site"), "--widths", "900", "--out", str(tmp_path / "out")])
    capsys.readouterr()
    listed = json.loads((tmp_path / "out" / "findings.json").read_text(encoding="utf-8"))
    assert not listed["failed"]
    return code, [f for f in listed["findings"] if f["kind"] == "contrast"]


def test_a_page_is_measured_against_the_ground_the_reader_sees(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    code, found = _checked(tmp_path, capsys, """<p>Readable words</p>
<div style="position:relative;height:60px"><div style="position:absolute;inset:0;background:linear-gradient(#222,#2a2a2a)"></div>
<p style="position:relative;color:#444">Dark words on a dark picture</p></div>
<p style="color:#999">Pale words</p><p style="color:#111;opacity:.4">Half gone words</p>""")
    assert code == 1
    assert sorted(f["text"] for f in found) == ["Dark words on a dark picture", "Half gone words", "Pale words"]


def test_the_same_pair_of_colours_is_told_once_with_the_number_of_texts(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    code, found = _checked(tmp_path, capsys, "".join(f"<p style='color:#aaa'>Pale words number {n}</p>" for n in range(14)))
    assert code == 1 and len(found) == 1 and "13 more" in found[0]["says"]


def test_a_control_that_is_switched_off_may_be_pale(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    code, found = _checked(tmp_path, capsys, "<button disabled style='color:#bbb;background:#fff'>Save</button>"
                           "<a aria-disabled=true style='color:#bbb'>Send</a>")
    assert (code, found) == (0, [])


def test_a_sign_alone_and_words_that_are_just_fading_are_left_out(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    code, found = _checked(tmp_path, capsys, "<style>@keyframes fade{from{opacity:.2}to{opacity:.3}}</style><h2>Title <a style='color:#ddd'>#</a></h2>"
                           "<p style='animation:fade 1s infinite alternate'>Fading words</p>")
    assert (code, found) == (0, [])
