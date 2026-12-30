"""Source files as artifacts: which files are UI sources, and the cached per-file entry points.

WHAT THIS FILE IS
    ``applicable`` decides which paths are linted (test, story, fixture, generated and vendored paths
    are not UI); ``analyze_source_file`` runs one file through ``engine.analyze_bytes``;
    ``analyze_source_text`` is the in-memory form and ``analyze_source_pair`` the eval's view (a case
    instance is a file plus optionally its previous version).

HOW IT'S REACHED
    ``check``, ``gates``, ``eval.runner``, tests.

INVARIANTS
    * A skipped path yields no findings and no cache entry.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import List, Optional, Sequence

from .cache import UxCache
from .engine import Analysis, analyze_bytes
from .profile import Profile
from .rules import Thresholds, UxFinding

UI_EXT = (".tsx", ".jsx", ".ts", ".js", ".vue", ".svelte", ".html", ".css")
SKIP_PATH = re.compile(
    r"(^|/)(__tests__|__mocks__|tests?|e2e|fixtures?|stories|storybook|node_modules|dist|build|templates|\.worktrees|lint|vendor)/"
    r"|\.(test|spec|stories|story|fixture)\.[a-z]+$|\.d\.ts$|\.min\.(js|css)$"
)


def applicable(path: str, profile: Optional[Profile] = None) -> bool:
    if not path.endswith(UI_EXT) or SKIP_PATH.search(path):
        return False
    return not (profile and any(path.startswith(prefix) for prefix in profile.skip))


def analyze_source_file(path_hint: str, data: bytes, *, th: Thresholds = Thresholds(), cache: Optional[UxCache] = None,
                        rule_ids: Optional[Sequence[str]] = None, profile: Profile = Profile(),
                        baseline: Optional[bytes] = None) -> Analysis:
    if not applicable(path_hint, profile):
        return Analysis([], "bypass", 0.0, "")
    return analyze_bytes(path_hint, data, profile=profile, th=th, baseline=baseline, cache=cache, rule_ids=rule_ids)


def analyze_source_text(path: str, text: str, profile: Profile = Profile()) -> List[UxFinding]:
    return analyze_source_file(path, text.encode("utf-8"), profile=profile).findings


def analyze_source_pair(path: Path, baseline: Optional[Path], *, path_hint: str, th: Thresholds = Thresholds(),
                        cache: Optional[UxCache] = None, rule_ids: Optional[Sequence[str]] = None) -> Analysis:
    return analyze_source_file(path_hint, Path(path).read_bytes(), th=th, cache=cache, rule_ids=rule_ids)
