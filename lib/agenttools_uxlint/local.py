"""Measure local images or a self-contained local web build in a clean browser."""

import argparse
import json
import os
import math
import time
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit


def capture(index, widths, out=None, pixels=False):
    from playwright.sync_api import sync_playwright
    from . import measure

    root = index.parent.resolve()

    def serve(route):
        try:
            return asset(route)
        except (OSError, ValueError, RuntimeError):
            return route.abort()

    def asset(route):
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
            page.goto("https://preview.invalid/" + quote(index.name), timeout=15000)
            page.wait_for_function("document.fonts.status === 'loaded'", timeout=5000)
            # Bounded settling window for hydration and delayed layout.
            started = changed = time.monotonic()
            last = None
            while True:
                seen = measure.measure(page)
                # Sampling duration varies even when the UI is stable.
                seen.pop("ms", None)
                now = time.monotonic()
                if seen != last:
                    changed = now
                    last = seen
                if now - changed >= 0.4:
                    break
                if now - started > 5:
                    raise RuntimeError("Unstable layout")
                page.wait_for_timeout(100)

            if errors or (
                not page.locator("body").inner_text().strip()
                and not page.locator("img,canvas,video,svg").count()
            ):
                raise RuntimeError("Page script error or empty body")
            found = measure.findings(seen, f"{index.name}@{width}")
            from . import contrast, prose

            where = f"{index.name}@{width}"
            found.extend(contrast.on_page(page, measure.lines(page), where))
            found.extend(prose.on_page(page, where))
            if out or pixels:
                import cv2
                import numpy as np

                png = page.screenshot(full_page=True, animations="disabled")
                image = cv2.imdecode(
                    np.frombuffer(png, dtype=np.uint8), cv2.IMREAD_COLOR
                )
                if pixels:
                    from .check import read_picture

                    found.extend(read_picture(image, where + " pixels"))
                if out:
                    annotate(out / f"screen-{width}.png", image, found)
            yield from found
            context.close()
        browser.close()


def annotate(path, img, findings):
    import cv2
    from .finding import mark

    if not cv2.imwrite(str(path), mark(img, findings)):
        raise OSError("Cannot write marked screenshot")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--width", action="append", type=int)
    parser.add_argument(
        "--out", type=Path, help="New folder for numbered screenshots and JSON"
    )
    parser.add_argument(
        "--fail-on", choices=("warning", "fault", "never"), default="fault"
    )
    parser.add_argument(
        "--scale", type=float, default=1, help="Image pixels per CSS pixel"
    )
    parser.add_argument(
        "--pixels", action="store_true", help="Also inspect pixels of the rendered page"
    )
    args = parser.parse_args()
    if not math.isfinite(args.scale) or args.scale <= 0:
        parser.error("Scale must be positive")
    widths = list(dict.fromkeys(args.width or [390, 1440]))
    if not args.path.is_file() or args.path.is_symlink():
        parser.error("Provide a local regular file")
    if not all(1 <= w <= 7680 for w in widths):
        parser.error("Width must be 1 to 7680")
    try:
        if args.out:
            args.out.mkdir(parents=True, exist_ok=False)
        if args.path.suffix.lower() == ".html":
            found = []
            for width in widths:
                try:
                    found.extend(capture(args.path, [width], args.out, args.pixels))
                except Exception as exc:
                    if args.out:
                        (args.out / "failure.json").write_text(
                            json.dumps({"width": width, "type": type(exc).__name__})
                        )
                    raise
                if args.out:
                    (args.out / "findings.json").write_text(
                        json.dumps([f.entry() for f in found]), encoding="utf-8"
                    )
        else:
            import cv2
            from .check import read_picture

            import numpy as np

            img = cv2.imdecode(np.fromfile(args.path, np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                parser.error("Expected a readable picture or HTML")
            found = read_picture(img, args.path.name, args.scale)
            if args.out:
                annotate(args.out / "picture.png", img, found)
        report = json.dumps([f.entry() for f in found], ensure_ascii=False)
        if args.out:
            (args.out / "findings.json").write_text(report, encoding="utf-8")
        print(report)
        return int(
            any(
                args.fail_on == "warning" or (args.fail_on == "fault" and not f.warning)
                for f in found
            )
        )
    except FileExistsError:
        parser.error("Choose a new output directory. Existing results are preserved.")
    except Exception as error:
        parser.exit(
            3,
            f"Check incomplete ({type(error).__name__}). Verify visual dependencies, browser and local assets.\n",
        )
