"""Measure local images or a self-contained local web build in a clean browser."""

import argparse
import json
import os
from pathlib import Path
from urllib.parse import unquote, urlsplit


def capture(index, widths):
    from playwright.sync_api import sync_playwright
    from . import measure

    root = index.parent.resolve()

    def serve(route):
        url = urlsplit(route.request.url)
        path = (root / unquote(url.path).lstrip("/")).resolve()
        if (
            url.netloc != "preview.invalid"
            or url.scheme != "https"
            or not path.is_relative_to(root)
            or not path.is_file()
            or route.request.method != "GET"
        ):
            return route.abort()
        route.fulfill(path=path)

    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=os.getenv("UXLINT_CHROME"))
        for width in widths:
            context = browser.new_context(
                viewport={"width": width, "height": 900}, service_workers="block"
            )
            context.route("**/*", serve)
            context.route_web_socket("**/*", lambda socket: socket.close())
            page = context.new_page()
            errors = []
            page.on("pageerror", lambda _: errors.append(True))
            page.goto("https://preview.invalid/" + index.name, timeout=15000)
            page.evaluate("document.fonts.ready")
            if errors or not page.locator("body").inner_text().strip():
                raise RuntimeError("Page script error or empty body")
            yield from measure.findings(measure.measure(page), f"{index.name}@{width}")
            from . import contrast, prose

            where = f"{index.name}@{width}"
            yield from contrast.on_page(page, measure.lines(page), where)
            yield from prose.on_page(page, where)
            context.close()
        browser.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("--width", action="append", type=int)
    args = parser.parse_args()
    if args.path.suffix.lower() == ".html":
        found = list(capture(args.path, args.width or [390, 1440]))
    else:
        import cv2
        from .text_fit import check

        img = cv2.imread(str(args.path))
        if img is None:
            parser.error("Expected a readable picture or HTML")
        found = check(img, 1)
    print(json.dumps([f.entry() for f in found], ensure_ascii=False))
    return int(any(not f.warning for f in found))
