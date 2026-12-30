import argparse
import tempfile
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
from .finding import Finding, mark

EXIT_CLEAN, EXIT_FAULTS, EXIT_USAGE, EXIT_NOT_LOADED = 0, 1, 2, 3
UNSURE = (
    "on-text",
    "touches",
)  # what the pixels alone often mistake: a warning when seen in a picture
QUIET_S = (
    0.4  # no request for this long and two equal measurements: the page holds still
)
SAMPLES = 24  # measurements, some 3 s, of a page that never does
AROUND = 90  # CSS px of the page shown around a finding
MAX_MARKED = 60  # pictures of one page and width


class Report:
    """What was found, written as it comes: a check that stops half way has still said what it saw."""

    def __init__(self, out: Path) -> None:
        self.out = out
        out.mkdir(parents=True, exist_ok=True)
        self.entries: List[Dict[str, Any]] = []

    def add(self, found: Sequence[Finding], marked: Sequence[str]) -> None:
        for finding, name in zip(found, marked):
            entry = {**finding.entry(), "marked": name}
            self.entries.append(entry)
            print(
                f"{'warning' if entry['warning'] else 'fault  '} {entry['level']} {entry['kind']:8s} {entry['where']}: {entry['says']}",
                flush=True,
            )
        self.save()

    def save(self, **more: Any) -> None:
        (self.out / "findings.json").write_text(
            json.dumps(
                {"findings": self.entries, **more}, ensure_ascii=False, indent=1
            ),
            encoding="utf-8",
        )

    def faults(self) -> int:
        return sum(not e["warning"] for e in self.entries)

    def close(self, what: str, **more: Any) -> None:
        self.save(**more)
        faults = self.faults()
        print(
            f"{what}: {faults} fault{'s' * (faults != 1)}, {len(self.entries) - faults} warnings; {self.out / 'findings.json'}"
        )


def _name(text: str) -> str:
    return re.sub(r"[^\w.-]+", "_", text).strip("_")[-80:]


def _out(given: Optional[str], name: str) -> Path:
    if given:
        return Path(given)
    root = Path.home() / ".local" / "state" / "uxlint" / "checks"
    root.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=_name(name) + "-", dir=root))


# -- pictures -----------------------------------------------------------------------------------------------


def read_picture(img: Any, where: str, density: float = 1) -> List[Finding]:
    """The faults of one picture (BGR)."""
    from . import text_fit

    found = text_fit.check(img, density)
    for f in found:
        f.where, f.unsure = where, f.unsure or f.kind in UNSURE
    return found


def _filling(img: Any, where: str, kind: str) -> List[Finding]:
    from . import composition

    found = composition.check(img, kind)
    for f in found:
        f.where = where
    return found


def pictures(argv: List[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="check-pictures",
        description="Find text that leaves its box, is cut, lies on text or on a line, or is hard to read.",
    )
    parser.add_argument("files", nargs="+", help="PNG, JPEG or WebP")
    parser.add_argument(
        "--scale",
        type=float,
        default=1,
        help="px of the pictures for one CSS px: 2 for screenshots of a 2x screen",
    )
    parser.add_argument(
        "--composition",
        choices=("drawing", "screen"),
        help="also warn of large empty places and of weight on one side; a drawing must be better filled than a screen",
    )
    parser.add_argument("--out", help="where the report and the marked pictures go")
    args = parser.parse_args(argv)
    import cv2
    import numpy as np

    report, unread, began = Report(_out(args.out, "pictures")), [], time.monotonic()
    for file in args.files:
        path = Path(file)
        img = (
            cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
            if path.is_file() and path.stat().st_size
            else None
        )
        if img is None:
            unread.append(file)
            print(f"not a picture: {file}", file=sys.stderr)
            continue
        found = read_picture(img, file, args.scale) + (
            _filling(img, file, args.composition) if args.composition else []
        )
        if found:
            name = f"{len(report.entries) + 1:03d}-{_name(path.stem)}.png"
            cv2.imwrite(str(report.out / name), mark(img, found))
            report.add(found, [name] * len(found))
    report.close(
        f"{len(args.files) - len(unread)} pictures in {time.monotonic() - began:.1f} s",
        unread=unread,
    )
    return EXIT_USAGE if unread else EXIT_FAULTS if report.faults() else EXIT_CLEAN


# -- pages --------------------------------------------------------------------------------------------------


def pages(argv):
    from .local import capture

    parser = argparse.ArgumentParser()
    parser.add_argument("--site", type=Path, required=True)
    parser.add_argument("--widths", default="390,1440")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    report = Report(args.out)
    failed = []
    for width in map(int, args.widths.split(",")):
        try:
            found = list(capture(args.site / "index.html", [width]))
        except Exception as exc:
            failed.append({"width": width, "type": type(exc).__name__})
        else:
            report.add(found, [""] * len(found))
        report.save(failed=failed)
    report.close("UI checks", failed=failed)
    return EXIT_NOT_LOADED if failed else int(bool(report.faults()))
