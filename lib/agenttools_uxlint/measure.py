"""Words that leave their box, are cut, lie on other words or on a line, or touch their border: measured in the
page itself.

WHAT THIS FILE IS
    ``measure`` asks the browser for the box of every line of text, trims it to the letters, and compares it with
    what is drawn around it: the HTML boxes it stands in and what clips them, and in a drawing (SVG) the shape
    around it, the lines through it and the other words. One script, one pass, some milliseconds per page.

HOW IT'S REACHED
    ``check.pages``, on a page that holds still.

INVARIANTS
    * The page is read, never changed.
    * What scrolls, is shortened with an ellipsis or is folded away is meant, and so is a label that stands
      free of its box because it is placed there (``position: absolute``).
    * A ground counts as a box only when it can be told from what is behind it.

WHAT IT CANNOT SEE
    Pictures, canvas and video (``text_fit`` reads those), text of ``::before`` and ``::after``, frames of other
    sites, closed shadow roots, and lines drawn with gradients or background pictures.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

from .finding import Finding

TOUCH = 4  # CSS px: words closer than this to the border of their box touch it

MEASURE_JS = r"""([TOUCH, LINES]) => {
  const began = performance.now(), found = [], styles = new Map();
  const css = (el) => { let s = styles.get(el); if (!s) { s = getComputedStyle(el); styles.set(el, s); } return s; };
  const colour = (c) => { const m = /rgba?\(([^)]+)\)/.exec(c || ''); if (!m) return null; const p = m[1].split(/[,/ ]+/).map(Number); return p.length > 3 ? p : [...p, 1]; };
  const clear = (c) => !c || c === 'none' || c === 'transparent' || (colour(c) || [0, 0, 0, 1])[3] === 0;
  const shown = (el) => el.checkVisibility({ checkOpacity: true, checkVisibilityCSS: true, contentVisibilityAuto: true });
  const before = (a, b) => !!(a.compareDocumentPosition(b) & Node.DOCUMENT_POSITION_FOLLOWING); // painted before it
  const behind = (el) => { // the colour behind an element
    const mix = [0, 0, 0]; let left = 1;
    for (let e = el.parentElement; e && left > 0.02; e = e.parentElement) {
      const p = colour(css(e).backgroundColor);
      if (p && p[3] > 0) { for (let i = 0; i < 3; i++) mix[i] += left * p[3] * p[i]; left *= 1 - p[3]; }
    }
    return mix.map((v) => v + left * 255);
  };
  const painted = (el, s) => { // has it a ground of its own that shows
    if (s.backgroundImage !== 'none') return true;
    const p = colour(s.backgroundColor); if (!p) return !clear(s.backgroundColor);
    return p[3] > 0 && Math.max(...behind(el).map((v, i) => Math.abs(v - p[i]) * p[3])) > 5;
  };

  // -- every line of text, trimmed to its letters
  const pen = document.createElement('canvas').getContext('2d'), fonts = new Map();
  const trim = (el, words) => { // the free share of a line box above and below these letters
    const s = css(el), font = `${s.fontStyle} ${s.fontWeight} ${s.fontSize} ${s.fontFamily}`, key = font + words;
    let share = fonts.get(key);
    if (!share) {
      pen.font = font; const m = pen.measureText(words), all = m.fontBoundingBoxAscent + m.fontBoundingBoxDescent;
      share = [(m.fontBoundingBoxAscent - m.actualBoundingBoxAscent) / all, (m.fontBoundingBoxDescent - m.actualBoundingBoxDescent) / all];
      fonts.set(key, share);
    }
    return share;
  };
  const texts = [], range = document.createRange(), walk = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  for (let node = walk.nextNode(); node; node = walk.nextNode()) {
    const el = node.parentElement, words = node.nodeValue.trim();
    if (!words || !el || /^(script|style|noscript|textarea|title|template)$/i.test(el.tagName) || !shown(el)) continue;
    const start = node.nodeValue.length - node.nodeValue.trimStart().length;
    range.setStart(node, start); range.setEnd(node, start + words.length);
    const lines = [];
    for (const r of range.getClientRects()) {
      if (r.width < 1 || r.height < 1) continue;
      const last = lines[lines.length - 1];
      if (last && Math.abs(last.top - r.top) < r.height / 2) { last.left = Math.min(last.left, r.left); last.right = Math.max(last.right, r.right); }
      else lines.push({ left: r.left, right: r.right, top: r.top, bottom: r.bottom });
    }
    const [above, below] = lines.length ? trim(el, words) : [0, 0];
    for (const r of lines) {
      const h = r.bottom - r.top;
      texts.push({ el, words: words.replace(/\s+/g, ' ').slice(0, 80), r: { left: r.left + 0.5, right: r.right - 0.5, top: r.top + above * h, bottom: r.bottom - below * h } });
    }
  }
  const told = new Map(), elements = []; // one text with several lines is one finding, shown at its worst line
  const path = (el) => { // a selector for this one element, from the nearest id on
    const steps = [];
    for (let e = el; e && e !== document.body; e = e.parentElement) {
      if (e.id) { steps.unshift(`#${CSS.escape(e.id)}`); return steps.join(' > '); }
      const same = e.parentElement ? [...e.parentElement.children].filter((o) => o.tagName === e.tagName) : [e];
      steps.unshift(e.tagName.toLowerCase() + (same.length > 1 ? `:nth-of-type(${same.indexOf(e) + 1})` : ''));
    }
    return ['body', ...steps].join(' > ');
  };
  window.__uxlint_path = path;
  const tell = (t, kind, side, px, why) => {
    const one = { kind, side, px, why, text: t.words, element: path(t.el), rect: [t.r.left + scrollX, t.r.top + scrollY, t.r.right + scrollX, t.r.bottom + scrollY] };
    if (!told.has(t.el)) told.set(t.el, new Map());
    const old = told.get(t.el).get(kind + side);
    if (!old) { const b = t.el.getBoundingClientRect(); one.n = elements.push([t.el, b.left + scrollX, b.top + scrollY]) - 1; told.get(t.el).set(kind + side, one); found.push(one); } else if (px > old.px) Object.assign(old, one);
  };

  // -- the shapes of a drawing: areas that can hold words, and lines
  const drawings = new Map();
  const drawing = (svg) => {
    let all = drawings.get(svg); if (all) return all;
    all = { areas: [], lines: [] }; drawings.set(svg, all);
    for (const el of svg.querySelectorAll('rect,circle,ellipse,polygon,path,line,polyline')) {
      if (el.closest('defs,marker,clipPath,mask,symbol,pattern') || !shown(el)) continue;
      const s = css(el), r = el.getBoundingClientRect(), stroked = !clear(s.stroke) && parseFloat(s.strokeWidth) > 0 && +s.strokeOpacity > 0;
      const closed = /^(rect|circle|ellipse|polygon)$/.test(el.tagName) || /z\s*$/i.test(el.getAttribute('d') || '');
      const filled = closed && !clear(s.fill) && +s.fillOpacity > 0, solid = filled && (colour(s.fill) || [0, 0, 0, 1])[3] * s.fillOpacity * s.opacity >= 0.9;
      if (!filled && !stroked) continue;
      const [mark, gap] = (s.strokeDasharray.match(/[\d.]+/g) || [1, 0]).map(Number); // dots far apart are the grid of a canvas
      if (closed && Math.min(r.width, r.height) > 6) all.areas.push({ el, r, filled, solid, stroked });
      else if (stroked && mark >= 0.25 * (mark + (gap ?? mark))) all.lines.push({ el, r });
    }
    return all;
  };
  const within = (a, x, y) => {
    const m = a.el.getScreenCTM(); if (!m) return false;
    const p = new DOMPoint(x, y).matrixTransform(m.inverse());
    return a.el.isPointInFill(p) || (a.stroked && a.el.isPointInStroke(p));
  };
  const hidden = (t, under, svg, x, y) => { // is something opaque painted over it (a line, other words) and under the words
    if (svg && drawing(svg).areas.some((a) => a.filled && before(under, a.el) && before(a.el, t.el) && within(a, x, y))) return true;
    for (let e = t.el; e && e !== svg && !e.contains(under); e = e.parentElement) {
      if (e instanceof SVGElement || (css(e).backgroundImage === 'none' && (colour(css(e).backgroundColor) || [0, 0, 0, 1])[3] < 0.5)) continue;
      const r = e.getBoundingClientRect(); if (x >= r.left && x <= r.right && y >= r.top && y <= r.bottom) return true;
    }
    return false;
  };
  const crossing = (line, r) => { // where a line first runs through the words
    if (line.r.right < r.left || line.r.left > r.right || line.r.bottom < r.top || line.r.top > r.bottom) return null;
    const m = line.el.getScreenCTM(), length = line.el.getTotalLength(); if (!m) return null;
    const steps = Math.min(600, Math.max(2, Math.ceil(length * (Math.hypot(m.a, m.b) || 1) / 3)));
    for (let i = 0; i <= steps; i++) {
      const p = line.el.getPointAtLength(length * i / steps).matrixTransform(m);
      if (p.x > r.left + 1 && p.x < r.right - 1 && p.y > r.top + 1 && p.y < r.bottom - 1) return p;
    }
    return null;
  };

  // -- the boxes of the page
  const inBoxes = (t) => { // what clips the words, and the first box around them that can be seen
    const r = t.r; let boxed = false;
    for (let el = t.el; el && el !== document.documentElement; el = el.parentElement) {
      if (el instanceof SVGElement && el.tagName !== 'svg') continue;
      const s = css(el), b = el.getBoundingClientRect(), svg = el.tagName === 'svg', placed = /absolute|fixed/.test(s.position);
      if (s.display === 'inline' && !svg) { if (placed) return; continue; }
      const side = (name) => parseFloat(s[`border${name}Width`]) || 0;
      const room = { left: b.left + side('Left'), right: b.right - side('Right'), top: b.top + side('Top'), bottom: b.bottom - side('Bottom') };
      const scrolls = /auto|scroll/.test(s.overflowX + s.overflowY), clips = svg ? s.overflow !== 'visible' : /hidden|clip/.test(s.overflowX);
      if (scrolls || clips) {
        const out = { right: r.right - room.right, left: room.left - r.left, bottom: r.bottom - room.bottom - 0.5, top: room.top - r.top - 0.5 };
        const cut = Object.keys(out).find((k) => out[k] > 1);
        r.left = Math.max(r.left, room.left); r.right = Math.min(r.right, room.right); r.top = Math.max(r.top, room.top); r.bottom = Math.min(r.bottom, room.bottom);
        if (r.right - r.left < 2 || r.bottom - r.top < 2) { t.gone = true; return; } // nothing of them is to be seen
        if (scrolls) return;
        if (cut) {
          if (s.textOverflow !== 'ellipsis' && s.webkitLineClamp === 'none') tell(t, 'cut', cut, out[cut], `<${el.tagName.toLowerCase()}> hides what leaves it`);
          return;
        }
      }
      if (!svg && !boxed && el !== document.body) {
        const edged = (name) => side(name) > 0 && s[`border${name}Style`] !== 'none' && !clear(s[`border${name}Color`]);
        const own = painted(el, s), edges = ['Left', 'Right', 'Top', 'Bottom'].filter(edged);
        if (own || edges.length) {
          boxed = true;
          const out = { left: b.left - r.left, right: r.right - b.right, top: b.top - r.top, bottom: r.bottom - b.bottom }, sides = Object.keys(out).filter((k) => out[k] > 1);
          for (const k of sides) tell(t, 'crosses', k, out[k], `the box of <${el.tagName.toLowerCase()}>`);
          if (sides.length) return;
          const near = [['left', r.left - room.left, 'Left'], ['right', room.right - r.right, 'Right']].filter(([, gap, name]) => gap < TOUCH - 0.7 && (own || edges.includes(name)));
          if (near.length) tell(t, 'touches', near[0][0], Math.max(0, near[0][1]), `the box of <${el.tagName.toLowerCase()}>`);
        }
      }
      if (placed) return;
    }
    const width = document.documentElement.clientWidth;
    if (r.right > width + 1) { tell(t, 'cut', 'right', r.right - width, 'the edge of the window'); r.right = width; }
  };
  const strikes = (line, svg) => { // a level line that begins and ends with the words of its row strikes them through or underlines them
    const y = (line.r.top + line.r.bottom) / 2; if (line.r.height > 3) return false;
    const row = texts.filter((t) => svg.contains(t.el) && t.r.top <= y + 3 && t.r.bottom >= y - 3 && t.r.right >= line.r.left && t.r.left <= line.r.right);
    const reach = 0.8 * Math.max(...row.map((t) => t.r.bottom - t.r.top));
    return line.r.left >= Math.min(...row.map((t) => t.r.left)) - reach && line.r.right <= Math.max(...row.map((t) => t.r.right)) + reach;
  };
  const inDrawing = (t, svg) => {
    const r = t.r, x = (r.left + r.right) / 2, y = (r.top + r.bottom) / 2, { areas, lines } = drawing(svg);
    let home = null; // the ground under their middle: the last solid shape painted before them, or a smaller outline on it
    for (const a of areas) {
      if (a.r.left > x || a.r.right < x || a.r.top > y || a.r.bottom < y || !before(a.el, t.el) || !within(a, x, y)) continue;
      if (a.solid || !home || a.r.width * a.r.height <= home.r.width * home.r.height) home = a;
    }
    if (home) {
      const why = `the shape <${home.el.tagName}>`, wide = r.right - r.left;
      const out = (from, step) => { let d = 0; while (d < wide && !within(home, from + step * d, y)) d++; return d; };
      const free = (from, step) => { let d = 0; while (d < TOUCH && within(home, from + step * d, y)) d++; return d; };
      const left = out(r.left, 1), right = out(r.right, -1), high = home.r.top - r.top, low = r.bottom - home.r.bottom;
      if (left > 1) tell(t, 'crosses', 'left', left, why);
      if (right > 1) tell(t, 'crosses', 'right', right, why);
      if (left <= 1 && right <= 1) {
        if (high > 1) tell(t, 'crosses', 'top', high, why);
        else if (low > 1) tell(t, 'crosses', 'bottom', low, why);
        else {
          const gaps = [free(r.left, -1), free(r.right, 1)], least = Math.min(...gaps);
          if (least < TOUCH) tell(t, 'touches', gaps[0] === least ? 'left' : 'right', least, why);
        }
      }
    }
    for (const line of lines) {
      const p = crossing(line, r);
      if (p && !strikes(line, svg) && !hidden(t, line.el, svg, p.x, p.y)) { tell(t, 'on-line', 'across', 0, `the line <${line.el.tagName}>`); break; }
    }
  };
  for (const t of texts) {
    inBoxes(t);
    const svg = t.el.ownerSVGElement || (t.el.closest('foreignObject') || {}).ownerSVGElement;
    if (svg && !t.gone) inDrawing(t, svg);
  }
  const rows = texts.filter((t) => !t.gone).sort((a, b) => a.r.top - b.r.top);
  rows.forEach((a, i) => {
    for (let j = i + 1; j < rows.length && rows[j].r.top < a.r.bottom; j++) {
      const b = rows[j], w = Math.min(a.r.right, b.r.right) - Math.max(a.r.left, b.r.left), h = Math.min(a.r.bottom, b.r.bottom) - b.r.top;
      if (w <= 3 || h <= 0.12 * Math.min(a.r.bottom - a.r.top, b.r.bottom - b.r.top) || (a.el === b.el && !(a.el instanceof SVGElement))) continue;
      if (a.words === b.words && Math.hypot(a.r.left - b.r.left, a.r.top - b.r.top) < 2) continue; // a copy exactly on its words looks like one text
      const [upper, under] = before(a.el, b.el) ? [b, a] : [a, b], svg = upper.el.ownerSVGElement;
      if (hidden(upper, under.el, svg && svg.contains(under.el) ? svg : null, Math.max(a.r.left, b.r.left) + w / 2, b.r.top + h / 2)) continue;
      tell(upper, 'on-text', 'over', w, `"${under.words}"`);
    }
  });
  // -- the ink of every line, for whoever measures its ground
  const inks = new Map(), ink = (c) => { // any way to write a colour, as red, green, blue, alpha
    if (!inks.has(c)) { pen.clearRect(0, 0, 1, 1); pen.fillStyle = c; pen.fillRect(0, 0, 1, 1); inks.set(c, [...pen.getImageData(0, 0, 1, 1).data]); }
    return inks.get(c);
  };
  const faded = (el) => { let a = 1; for (let e = el; e; e = e.parentElement) a *= +css(e).opacity; return a; };
  const sized = (el, s) => { const m = el instanceof SVGElement && el.getScreenCTM(); return parseFloat(s.fontSize) * (m ? Math.hypot(m.a, m.b) : 1); };
  const moving = LINES ? document.getAnimations().filter((a) => a.playState === 'running' && a.effect && a.effect.target).map((a) => a.effect.target) : [];
  const inView = (t) => { // not scrolled out of a list or cut off by a box
    const x = (t.r.left + t.r.right) / 2, y = (t.r.top + t.r.bottom) / 2;
    for (let e = t.el; e && e !== document.body; e = e.parentElement) {
      if (css(e).overflowX === 'visible' && css(e).overflowY === 'visible') continue;
      const b = e.getBoundingClientRect(); if (x < b.left || x > b.right || y < b.top || y > b.bottom) return false;
    }
    return true;
  };
  const legible = !LINES ? [] : texts.filter((t) => !t.gone && /[\p{L}\p{N}]/u.test(t.words) && !t.el.closest(':disabled,[aria-disabled=true]') && inView(t) && !moving.some((el) => el.contains(t.el)));
  if (LINES) window.__uxlint_lines = legible.map((t) => t.el);
  const lines = legible.map((t, n) => {
    const s = css(t.el), c = ink(t.el instanceof SVGElement ? s.fill : s.webkitTextFillColor);
    return { n, text: t.words, rect: [t.r.left + scrollX, t.r.top + scrollY, t.r.right + scrollX, t.r.bottom + scrollY], ink: c.slice(0, 3), alpha: c[3] / 255 * faded(t.el), size: sized(t.el, s), bold: +s.fontWeight >= 700 };
  });
  // -- what only a picture can tell
  const pictures = [...document.querySelectorAll('img,canvas,video')].filter(shown).map((el) => [el, el.getBoundingClientRect()]).filter(([, r]) => r.width >= 120 && r.height >= 60)
    .map(([el, r]) => ({ name: el.currentSrc || `<${el.tagName.toLowerCase()}>`, tag: el.tagName, rect: [r.left + scrollX, r.top + scrollY, r.width, r.height] }));
  if (!LINES) window.__uxlint_texts = elements;
  return { found, pictures, lines, texts: texts.length, ms: performance.now() - began };
}"""


def measure(page: Any) -> Any:
    """What the script finds on the page as it is: ``found`` (one entry per fault), ``pictures`` (what only the
    pixels can tell), ``texts`` (how many lines of text it measured) and ``ms``."""
    return page.evaluate(MEASURE_JS, [TOUCH, False])


def lines(page: Any) -> List[Dict[str, Any]]:
    """Every line of text that can be seen, with its place (CSS px of the page), its colour and its size."""
    return page.evaluate(MEASURE_JS, [TOUCH, True])["lines"]


SHOW_JS = r"""(n) => {
  const [el, x, y] = window.__uxlint_texts[n]; el.scrollIntoView({ block: 'center', inline: 'nearest', behavior: 'instant' });
  const r = el.getBoundingClientRect(); return [r.left + scrollX - x, r.top + scrollY - y];
}"""


def show(page: Any, number: int) -> Tuple[float, float]:
    """Bring the words of a finding (``n`` of its entry in ``found``) into the view of whatever scrolls around them;
    returns how far they are now from where they were measured."""
    dx, dy = page.evaluate(SHOW_JS, number)
    return dx, dy


def findings(measured: Any, where: str) -> List[Finding]:
    return [Finding(f["kind"], tuple(f["rect"]), f["side"], f["px"], f["why"], f["text"], where, element=f["element"]) for f in measured["found"]]
