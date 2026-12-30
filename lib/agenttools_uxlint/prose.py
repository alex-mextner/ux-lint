"""Walls of text: paragraphs that nobody reads to the end.

WHAT THIS FILE IS
    ``on_page`` measures every paragraph of a page as it is shown: characters and lines, how many words are marked
    (bold, code, link), how long the sentences are, how many numbers stand in one sentence, how far away the last
    heading, list or picture is. A long paragraph with one of these troubles is a wall. ``in_picture`` finds blocks
    of lines without a gap in a picture, where the words are not known.

HOW IT'S REACHED
    ``check.pages`` for pages, ``text_fit.check`` for pictures.

INVARIANTS
    * Only warnings. Every one says how large the wall is, what the trouble is and how to split it.
    * A page tells at most ``MOST`` walls, the largest first, and how many more there are.

WHAT IT CANNOT SEE
    Whether the text is good, and statuses written as words. In a picture: what is wrong with the block.
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Set

from .finding import Finding, Rect
from .lines import Line

LONG, HUGE = 600, 1000  # characters: a wall with one trouble, and without any
MARKED, SENTENCE, NUMBERS = 1 / 3, 32, 5
LINES = 5  # a block in a picture has more lines than this
MOST = 10

BLOCKS_JS = r"""(LONG) => {
  const shown = (el) => el.checkVisibility({ checkOpacity: true, checkVisibilityCSS: true, contentVisibilityAuto: true });
  const count = (text) => (text.match(/[\p{L}\p{N}]\S*/gu) || []).length;
  const HOME = 'p,li,dd,dt,blockquote,td,th,figcaption,h1,h2,h3,h4,h5,h6,summary,label,div,section,article,aside,main,header,footer,body';
  const blocks = new Map(), walk = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  for (let node = walk.nextNode(); node; node = walk.nextNode()) {
    const el = node.parentElement;
    // Text directly under a closed disclosure has a visible parent but no painted lines.
    if (el && el.closest("details:not([open])") && !el.closest("summary")) continue;
    if (!node.nodeValue.trim() || !el || el.closest('pre,svg,script,style,noscript,template,textarea,button,nav') || !shown(el)) continue;
    const card = el.closest('a'); if (card && card.textContent.length > 200) continue; // a link around a whole text shows another page
    const home = el.closest(HOME), mark = el.closest('b,strong,code,a,kbd');
    if (!blocks.has(home)) blocks.set(home, { home, text: '', marked: 0, first: node });
    const block = blocks.get(home); block.text += node.nodeValue; block.last = node;
    if (mark && home.contains(mark)) block.marked += count(node.nodeValue);
  }
  const breaks = [...document.querySelectorAll('h1,h2,h3,h4,h5,h6,ul,ol,dl,table,figure,img,svg,pre,details,video,canvas')].filter(shown).map((el) => el.getBoundingClientRect()).filter((r) => r.width > 40 && r.height > 12);
  const out = [], range = document.createRange();
  for (const block of blocks.values()) {
    const text = block.text.replace(/\s+/g, ' ').trim(); if (text.length < LONG) continue;
    range.setStartBefore(block.first); range.setEndAfter(block.last);
    const r = range.getBoundingClientRect(), middles = [...range.getClientRects()].filter((q) => q.width > 1).map((q) => (q.top + q.bottom) / 2).sort((a, b) => a - b);
    let lines = 0, last = -Infinity; for (const y of middles) if (y - last > 8) { lines++; last = y; }
    const sentences = text.split(/[.!?…]+(?=\s|$)/).map((s) => s.trim()).filter(Boolean);
    const since = Math.max(-scrollY, ...breaks.map((q) => (q.bottom <= r.top + 2 ? q.bottom : q.top <= r.top ? q.top : -Infinity)));
    out.push({ element: window.__uxlint_path(block.home), text: text.slice(0, 60), chars: text.length, lines, marked: block.marked / Math.max(1, count(text)), sentence: count(text) / sentences.length,
      numbers: Math.max(...sentences.map((s) => (s.match(/\S*\d\S*/g) || []).length)), run: (r.bottom - since) / innerHeight, rect: [r.left + scrollX, r.top + scrollY, r.right + scrollX, r.bottom + scrollY] });
  }
  return out;
}"""


def on_page(page: Any, where: str) -> List[Finding]:
    walls = [(block, trouble(block)) for block in page.evaluate(BLOCKS_JS, LONG)]
    walls = sorted((wall for wall in walls if wall[1]), key=lambda wall: -wall[0]["chars"])
    found = [Finding("wall", tuple(block["rect"]), "", 0, "; ".join(why), block["text"], where, element=block["element"]) for block, why in walls[:MOST]]
    if len(walls) > MOST:
        found[-1].why += f"; {len(walls) - MOST} more on this page"
    return found


def trouble(block: Dict[str, Any]) -> List[str]:
    """Its size and why nobody reads it, with a hint how to split it; empty when it is fine."""
    chars, more = block["chars"], []
    if chars < LONG:
        return []
    if block["marked"] > MARKED:
        more.append(f"{block['marked']:.0%} of the words are bold, code or a link: mark one word, not all")
    if block["sentence"] > SENTENCE:
        more.append(f"{block['sentence']:.0f} words in a sentence on average: one thought, one sentence")
    if block["numbers"] >= NUMBERS:
        more.append(f"{block['numbers']} numbers in one sentence: put them into a table")
    if block["run"] > 1:
        more.append(f"no heading, list or picture for {block['run']:.1f} screens: add one")
    if chars >= HUGE and not more:
        more.append("make it a list or several paragraphs")
    return [f"{chars} characters in {block['lines']} lines", *more] if more else []


# -- pictures -----------------------------------------------------------------------------------------------

def in_picture(lines: Sequence[Line]) -> List[Finding]:
    """Blocks of lines under each other without a gap."""
    rows, used, out = sorted(lines, key=lambda line: line.base), set(), []  # type: List[Line], Set[int], List[Finding]
    for start in range(len(rows)):
        block = [] if start in used else _block(rows, start, used)
        if _is_wall(block):
            out.append(Finding("wall", _frame(block), "", 0, f"about {round(_letters(block), -1):.0f} characters in {len(block)} lines without a gap"))
    return out


def _frame(block: Sequence[Line]) -> Rect:
    return min(o.left for o in block), min(o.top for o in block), max(o.right for o in block) + 1, max(o.bottom for o in block) + 1


def _letters(block: Sequence[Line]) -> float:
    """About how many; one is half as wide as its type size."""
    return sum(line.wide / (0.69 * line.height) for line in block)


def _is_wall(block: Sequence[Line]) -> bool:
    """Long, and nearly all of its lines are full: rows of a list are not."""
    wide = sorted(line.wide for line in block)
    return len(block) > LINES and _letters(block) >= LONG and wide[len(wide) // 2] >= 0.8 * wide[-1]


def _block(rows: Sequence[Line], start: int, used: Set[int]) -> List[Line]:
    """The lines that go on below this one at the same left edge, in the same size and at the same distance."""
    first, step = rows[start], 0.0
    block = [first]
    for index in range(start + 1, len(rows)):
        line, down = rows[index], rows[index].base - block[-1].base
        if down > (1.25 * step if step else 3.4 * first.height):
            break
        if index in used or down < 1.3 * line.height or not _alike(first, line):
            continue
        if step and down < 0.8 * step:  # what came before was a heading
            block = block[-1:]
        step = down
        block.append(line)
        used.add(index)
    return block


def _alike(a: Line, b: Line) -> bool:
    return abs(a.left - b.left) <= a.height and 0.6 <= b.height / a.height <= 1.67  # code in a line is lower
