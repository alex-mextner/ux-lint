"""The analysis pipeline and its cache: artifact -> adapter -> UI graph -> rules -> profile balance.

WHAT THIS FILE IS
    ``analyze_bytes`` turns one file (TSX, HTML, a captured snapshot, an accessibility tree, a Figma
    export, screenshot boxes) into findings, with an optional previous version for regression verdicts,
    cached by content, rule/adapter versions and profile. ``analyze_graph`` is the rule pipeline over
    one graph, ``analyze_snapshot_file`` the file form used by the gates and the eval.

HOW IT'S REACHED
    ``check`` (change sets), ``gates`` (gate platform), ``cli``, ``eval.runner`` and ``eval.cases``.

INVARIANTS
    * The key covers every byte the rules read: artifact, previous version, path (path exemptions),
      adapter name and version, rule table and data digest, thresholds, profile digest.
    * A rule or adapter exception propagates (nothing is cached) so a caller answers ``unknown``
      instead of a false clean.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from . import balance, checks_elements, checks_ux
from .adapters import adapter_for, load
from .cache import UxCache, digest_bytes, key_for
from .checks_graph import analyze_snapshot, compare_snapshots
from .context import Ctx
from .graph import build_graph
from .profile import Profile
from .rules import Thresholds, UxFinding, ruleset_digest
from .snapshot import Snapshot


@dataclass
class Analysis:
    findings: List[UxFinding]
    cache: str  # hit | miss | bypass
    ms: float
    key: str


@lru_cache(maxsize=64)
def _config_digest(th: Thresholds, extra: Tuple[str, ...]) -> str:
    blob = json.dumps([th.digest(), list(extra)])
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def config_digest(th: Thresholds, extra: Optional[Sequence[str]] = None) -> str:
    return _config_digest(th, tuple(sorted(extra or ())))


def thresholds_for(profile: Profile, th: Thresholds) -> Thresholds:
    target = profile.target_px
    return th if th.target_min_px == target else replace(th, target_min_px=target)


def analyze_graph(snap: Snapshot, profile: Profile, *, th: Thresholds = Thresholds(), path: Optional[str] = None,
                  baseline: Optional[Snapshot] = None) -> List[UxFinding]:
    """Every rule over one graph; ``baseline`` (the previous version) adds the regression verdicts."""
    path = path or str(snap.meta.get("id", "snapshot"))
    th = thresholds_for(profile, th)
    graph = build_graph(snap)
    findings = analyze_snapshot(snap, baseline=baseline, th=th, path=path, graph=graph)
    ctx = Ctx(snap, graph, profile, th, path)
    findings += checks_elements.run(ctx)
    findings += checks_ux.run(ctx)
    return _dedupe(balance.apply(findings, profile))


def _dedupe(findings: List[UxFinding]) -> List[UxFinding]:
    seen = set()
    out: List[UxFinding] = []
    for f in findings:
        key = (f.rule, f.line, f.message, f.node if not f.line else None)
        if key not in seen:
            seen.add(key)
            out.append(f)
    return out


def analyze_graphs(graphs: Sequence[Snapshot], profile: Profile, *, th: Thresholds, path: str,
                   baselines: Sequence[Snapshot] = ()) -> List[UxFinding]:
    out: List[UxFinding] = []
    for k, snap in enumerate(graphs):
        out += analyze_graph(snap, profile, th=th, path=path, baseline=baselines[k] if k < len(baselines) else None)
    return out


def analyze_bytes(path: str, data: bytes, *, profile: Profile = Profile(), th: Thresholds = Thresholds(),
                  baseline: Optional[bytes] = None, cache: Optional[UxCache] = None,
                  rule_ids: Optional[Sequence[str]] = None) -> Analysis:
    """Findings of one artifact. ``path`` is the repository-relative name (exemptions depend on it)."""
    started = time.perf_counter()
    adapter = adapter_for(path, data)
    if adapter is None:
        return Analysis([], "bypass", 0.0, "")
    digests = [digest_bytes(data), digest_bytes(path.encode())]
    if baseline is not None:
        digests.append(digest_bytes(baseline))
    key = key_for(f"{adapter.name}/{adapter.version}", digests, ruleset_digest(),
                  f"{config_digest(th, rule_ids)}:{profile.digest}")
    if cache is not None:
        hit = cache.get(key)
        if hit is not None:
            return Analysis(hit, "hit", (time.perf_counter() - started) * 1000.0, key)
    graphs = adapter.parse(path, data, profile)
    before = adapter.parse(path, baseline, profile) if baseline is not None else []
    findings = analyze_graphs(graphs, profile, th=th, path=path, baselines=before)
    if rule_ids:
        wanted = set(rule_ids)
        findings = [f for f in findings if f.rule in wanted]
    if cache is not None:
        cache.put(key, findings)
    return Analysis(findings, "miss" if cache is not None else "bypass", (time.perf_counter() - started) * 1000.0, key)


def analyze_snapshot_file(path: Path, *, baseline: Optional[Path] = None, th: Thresholds = Thresholds(),
                          cache: Optional[UxCache] = None, rule_ids: Optional[Sequence[str]] = None,
                          profile: Profile = Profile()) -> Analysis:
    started = time.perf_counter()
    data = Path(path).read_bytes()
    base_data = Path(baseline).read_bytes() if baseline is not None else None
    digests = [digest_bytes(data)] + ([digest_bytes(base_data)] if base_data is not None else [])
    adapter = load("dom_snapshot")
    key = key_for(f"{adapter.name}/{adapter.version}", digests, ruleset_digest(),
                  f"{config_digest(th, rule_ids)}:{profile.digest}")
    if cache is not None:
        cached = cache.get(key)
        if cached is not None:
            return Analysis(cached, "hit", (time.perf_counter() - started) * 1000.0, key)
    snap = Snapshot.from_dict(json.loads(data))
    base = Snapshot.from_dict(json.loads(base_data)) if base_data is not None else None
    findings = analyze_graph(snap, profile, th=th, path=str(snap.meta.get("id", Path(path).stem)), baseline=base)
    if rule_ids:
        wanted = set(rule_ids)
        findings = [f for f in findings if f.rule in wanted]
    if cache is not None:
        cache.put(key, findings)
    return Analysis(findings, "miss" if cache is not None else "bypass", (time.perf_counter() - started) * 1000.0, key)


__all__ = ["Analysis", "analyze_bytes", "analyze_graph", "analyze_graphs", "analyze_snapshot_file", "compare_snapshots",
           "config_digest", "thresholds_for"]
