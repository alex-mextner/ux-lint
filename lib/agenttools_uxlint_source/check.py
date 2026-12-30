"""Check a change set: which UI files changed, and which findings the change introduced.

WHAT THIS FILE IS
    ``run_check`` lints explicit files, the changed files of a git work tree (against ``HEAD``, the
    index or a base branch) or a whole tree. In change mode each file is analysed with its previous
    version: only findings the change *introduced* are reported (by rule and finding shape, so moved
    lines do not count as new), together with the regression verdicts (density or hierarchy got
    worse). ``added_lines`` reads a unified diff for the gate plugin.

HOW IT'S REACHED
    ``uxlint check`` and ``gates.check``.

INVARIANTS
    * Git is only read (``--no-optional-locks``); nothing in the work tree is written here.
    * A file that cannot be analysed is listed under ``errors``, never reported as clean.
"""

from __future__ import annotations

import os
import re
import subprocess
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .cache import UxCache
from .checks_project import apply as apply_project
from .engine import analyze_bytes
from .engine_source import applicable
from .profile import Profile
from .project import FactCache, Project, dir_source, git_batch
from .rules import UxFinding

MAX_BYTES = 1_000_000
_DIGITS = re.compile(r"\d+(?:\.\d+)?")


def _git(root: Path, *args: str) -> bytes:
    proc = subprocess.run(["git", "--no-optional-locks", "-C", str(root), *args], stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, timeout=120, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"git {' '.join(args[:3])}: {proc.stderr.decode('utf-8', 'replace').strip()[:300]}")
    return proc.stdout


def _blob(root: Path, spec: str) -> Optional[bytes]:
    """A blob by revision syntax, read through the repository's one ``git cat-file --batch`` process."""
    found = None if "\n" in spec else git_batch(root).get(spec)
    return found[2] if found and found[1] == "blob" else None


def changed_files(root: Path, *, base: Optional[str] = None, staged: bool = False) -> Tuple[List[Tuple[str, str]], str]:
    """(status, repository path) of the change and the revision the previous versions come from."""
    top = Path(_git(root, "rev-parse", "--show-toplevel").decode().strip())
    if staged:
        ref, args = "HEAD", ["diff", "--cached", "--name-status", "-z", "--no-renames"]
    elif base:
        ref = _git(top, "merge-base", base, "HEAD").decode().strip()
        args = ["diff", "--name-status", "-z", "--no-renames", ref]
    else:
        ref, args = "HEAD", ["diff", "--name-status", "-z", "--no-renames", "HEAD"]
    parts = _git(top, *args).split(b"\0")
    out = [(parts[i].decode(), parts[i + 1].decode("utf-8", "replace")) for i in range(0, len(parts) - 1, 2)]
    if not staged:
        for rel in _git(top, "ls-files", "--others", "--exclude-standard", "-z").split(b"\0"):
            if rel:
                out.append(("A", rel.decode("utf-8", "replace")))
    return out, ref


def fingerprint(f: UxFinding) -> Tuple[str, str, str]:
    """A finding's shape without its position: the same defect on a moved line is not new."""
    return f.rule, str(f.evidence.get("check", "")), _DIGITS.sub("#", f.message)


def introduced(before: Sequence[UxFinding], after: Sequence[UxFinding]) -> List[UxFinding]:
    left = Counter(fingerprint(f) for f in before)
    out: List[UxFinding] = []
    for f in after:
        key = fingerprint(f)
        if left[key] > 0 and f.evidence.get("mode") != "regression":
            left[key] -= 1
            continue
        out.append(f)
    return out


def added_lines(diff: str) -> Dict[str, List[Tuple[int, int]]]:
    """Added line ranges per file of a unified diff."""
    out: Dict[str, List[Tuple[int, int]]] = {}
    path = ""
    for line in diff.splitlines():
        if line.startswith("+++ "):
            path = line[6:] if line.startswith("+++ b/") else ""
        elif path and line.startswith("@@"):
            m = re.match(r"@@ -\S+ \+(\d+)(?:,(\d+))?", line)
            if m:
                start, count = int(m.group(1)), int(m.group(2) or 1)
                if count:
                    out.setdefault(path, []).append((start, start + count - 1))
    return out


def _walk(root: Path, profile: Profile) -> List[str]:
    out: List[str] = []
    for directory, names, files in os.walk(root):
        names[:] = sorted(n for n in names if n not in ("node_modules", "dist", "build") and not n.startswith("."))
        for name in sorted(files):
            rel = (Path(directory) / name).relative_to(root).as_posix()
            if applicable(rel, profile) or name.endswith(".uxsnap.json"):
                out.append(rel)
    return out


def run_check(root: Path, paths: Sequence[str] = (), *, base: Optional[str] = None, staged: bool = False,
              all_files: bool = False, new_only: Optional[bool] = None, profile: Profile = Profile(),
              cache: Optional[UxCache] = None, rule_ids: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    started = time.perf_counter()
    root = Path(root).resolve()
    previous_ref = ""
    targets: List[Tuple[str, str]] = []  # (status, relative path)
    if paths:
        for given in paths:
            path = Path(given) if Path(given).is_absolute() else Path.cwd() / given
            try:
                rel = path.resolve().relative_to(root).as_posix()
            except ValueError:
                rel = path.as_posix()
            targets.append(("M", rel))
        if base:
            previous_ref = _git(root, "merge-base", base, "HEAD").decode().strip()
    elif all_files:
        targets = [("M", rel) for rel in _walk(root, profile)]
    else:
        targets, previous_ref = changed_files(root, base=base, staged=staged)
        root = Path(_git(root, "rev-parse", "--show-toplevel").decode().strip())
    if new_only is None:
        new_only = bool(previous_ref)
    findings: List[UxFinding] = []
    checked: List[str] = []
    errors: List[Dict[str, str]] = []
    before_total = 0
    project: Optional[Project] = None  # cross-file facts, loaded once a UI file needs them
    for status, rel in targets:
        if status == "D" or not (applicable(rel, profile) or rel.endswith((".uxsnap.json",))):
            continue
        path = Path(rel) if Path(rel).is_absolute() else root / rel
        try:
            data = _blob(root, f":{rel}") if staged else path.read_bytes()
            if data is None or len(data) > MAX_BYTES or b"\0" in data[:4000]:
                continue
            old = None
            if previous_ref and status != "A":
                old = _blob(root, f"{previous_ref}:{rel}")
            if project is None:
                project = Project.load(dir_source(root), FactCache(cache.directory if cache and cache.enabled else None))
            found = analyze_bytes(rel, data, profile=profile, baseline=old, cache=cache, rule_ids=rule_ids).findings
            found = [f for f in apply_project(project, rel, found) if not rule_ids or f.rule in rule_ids]
            if new_only and old is not None:
                before = analyze_bytes(rel, old, profile=profile, cache=cache, rule_ids=rule_ids).findings
                before = apply_project(project.with_file(rel, old), rel, before)
                before_total += len(before)
                found = introduced(before, found)
            findings += found
            checked.append(rel)
        except Exception as exc:  # noqa: BLE001 - one broken file must not hide the others
            errors.append({"path": rel, "error": f"{type(exc).__name__}: {exc}"[:300]})
    findings.sort(key=lambda f: (f.path, f.line, f.rule))
    return {
        "root": str(root), "files": checked, "errors": errors, "new_only": new_only, "previous": previous_ref,
        "preexisting_in_changed_files": before_total, "findings": findings,
        "seconds": round(time.perf_counter() - started, 3),
        "cache_hit_rate": round(cache.stats().hit_rate, 4) if cache is not None else None,
    }
