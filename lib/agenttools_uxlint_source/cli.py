from __future__ import annotations

import argparse
import subprocess
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from . import __version__
from .cache import UxCache
from .rules import DATA_DIR, RULES, Thresholds

EXIT_OK, EXIT_FINDINGS, EXIT_USAGE, EXIT_INSUFFICIENT, EXIT_RUNTIME = 0, 1, 2, 3, 4
_RANK = {"info": 0, "warn": 1, "error": 2}
_FAIL = {"info": 0, "warn": 1, "error": 2, "never": 3}


def _cache(args: argparse.Namespace) -> UxCache:
    return UxCache(Path(args.cache) if args.cache else None, enabled=not args.no_cache)


def _exit_for(severities: Sequence[str], fail_on: str) -> int:
    worst = max((_RANK[s] for s in severities), default=-1)
    return EXIT_FINDINGS if worst >= _FAIL[fail_on] else EXIT_OK


def _profile(args: argparse.Namespace, root: Path) -> Any:
    from .profile import load_profile

    return load_profile(Path(args.profile) if args.profile else None, root=root)


def _cmd_check(args: argparse.Namespace) -> int:
    from .check import run_check
    from .report import FORMATS

    if args.full and args.new_only:
        raise ValueError("Choose either --full or --new-only")
    if args.all and (args.paths or args.base or args.new_only or args.staged):
        raise ValueError("--all takes no paths or diff options")
    if args.staged and (args.paths or args.base):
        raise ValueError("--staged requires the index only")
    if args.new_only and args.paths and not args.base:
        raise ValueError("Explicit paths require --base with --new-only")
    for key in args.rule:
        if key not in RULES:
            raise ValueError("Unknown rule: " + key)
    root = Path(args.root)
    profile = _profile(args, root)
    if any(v not in _RANK for v in profile.severity.values()):
        raise ValueError("Expected severity info, warn or error")
    new_only = True if args.new_only else False if args.full else None
    result = run_check(
        root,
        args.paths,
        base=args.base,
        staged=args.staged,
        all_files=args.all,
        new_only=new_only,
        profile=profile,
        cache=_cache(args),
        rule_ids=args.rule or None,
    )
    severities = [f.severity for f in result["findings"]]
    if args.severity:
        result["findings"] = [
            f for f in result["findings"] if _RANK[f.severity] >= _RANK[args.severity]
        ]
    print(FORMATS[args.format](result))
    if result["errors"]:
        return EXIT_RUNTIME
    return _exit_for(severities, args.fail_on)


def _cmd_rules(args: argparse.Namespace) -> int:
    rows = [
        dict(
            id=r.id,
            level=r.level,
            principle=r.principle,
            subsystem=r.subsystem,
            tier=r.tier,
            input=r.input,
            severity=r.severity,
            version=r.version,
            summary=r.summary,
        )
        for r in sorted(RULES.values(), key=lambda r: (r.level, r.id))
    ]
    print(json.dumps(rows, indent=1))
    return EXIT_OK


def _cmd_principles(args: argparse.Namespace) -> int:
    print((DATA_DIR / "principles.json").read_text(encoding="utf-8"))
    return EXIT_OK


def _cmd_run(args: argparse.Namespace) -> int:
    from .engine import analyze_snapshot_file

    cache = _cache(args)
    out: List[Dict[str, Any]] = []
    severities: List[str] = []
    for path in args.snapshots:
        result = analyze_snapshot_file(
            Path(path),
            baseline=Path(args.baseline) if args.baseline else None,
            th=Thresholds(),
            cache=cache,
        )
        out.append(
            {
                "path": path,
                "cache": result.cache,
                "ms": round(result.ms, 2),
                "findings": [f.to_dict() for f in result.findings],
            }
        )
        for f in result.findings:
            print(f"{path}: {f.rule}: {f.message}", file=sys.stderr)
            severities.append(f.severity)
    print(json.dumps(out, indent=1))
    return _exit_for(severities, args.fail_on)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="uxlint", description="UX / design-system lint (agent-tools)"
    )
    p.add_argument("--version", action="version", version=f"uxlint {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    def cached(cmd: argparse.ArgumentParser) -> None:
        cmd.add_argument("--cache")
        cmd.add_argument("--no-cache", action="store_true")
        cmd.add_argument("--fail-on", choices=tuple(_FAIL), default="never")

    c = sub.add_parser(
        "check", help="lint changed files (default), given files or a whole tree"
    )
    c.add_argument(
        "paths",
        nargs="*",
        help="files to check in full; without files: the git changes of --root",
    )
    c.add_argument("--root", default=".")
    c.add_argument(
        "--base", help="compare the work tree with the merge base of this ref"
    )
    c.add_argument("--staged", action="store_true", help="check the index")
    c.add_argument("--all", action="store_true", help="every UI file under --root")
    c.add_argument(
        "--new-only",
        action="store_true",
        help="only findings the change introduced (default in git mode)",
    )
    c.add_argument(
        "--full",
        action="store_true",
        help="every finding in the changed files, not only new ones",
    )
    c.add_argument(
        "--profile", help="uxlint profile (default: <root>/uxlint.profile.json)"
    )
    c.add_argument(
        "--format", choices=("text", "json", "jsonl", "sarif"), default="text"
    )
    c.add_argument(
        "--severity",
        choices=("info", "warn", "error"),
        help="hide findings below this severity",
    )
    c.add_argument("--rule", action="append", default=[])
    cached(c)
    c.set_defaults(fn=_cmd_check)

    sub.add_parser("rules", help="print the rule registry").set_defaults(fn=_cmd_rules)
    sub.add_parser("principles", help="print the principle catalog").set_defaults(
        fn=_cmd_principles
    )
    r = sub.add_parser("run", help="analyse UI snapshot files (cached)")
    r.add_argument("snapshots", nargs="+")
    r.add_argument(
        "--baseline", help="previous version of the same screen (regression mode)"
    )
    cached(r)
    r.set_defaults(fn=_cmd_run)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.fn(args))
    except (
        subprocess.TimeoutExpired,
        OSError,
        ValueError,
        RuntimeError,
        KeyError,
        TypeError,
    ) as exc:
        print(f"uxlint: {exc}", file=sys.stderr)
        return EXIT_RUNTIME


if __name__ == "__main__":
    sys.exit(main())
