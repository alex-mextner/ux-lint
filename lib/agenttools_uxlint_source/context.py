"""What a rule sees: one graph, its profile and a way to report a finding at a node.

WHAT THIS FILE IS
    ``Ctx`` bundles the snapshot, its semantic graph, the project profile and thresholds, and builds
    ``UxFinding`` values with the node's source location and the profile's severity override.

HOW IT'S REACHED
    ``engine_graph`` builds one per graph and passes it to every rule module.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Mapping, Optional, Sequence

from .graph import Graph
from .meaning import Names
from .profile import Profile
from .rules import RULES, Thresholds, UxFinding
from .snapshot import Node, Snapshot


class Ctx:
    def __init__(self, snap: Snapshot, graph: Graph, profile: Profile, th: Thresholds, path: str) -> None:
        self.snap = snap
        self.graph = graph
        self.profile = profile
        self.th = th
        self.path = path
        self.names = Names(snap)
        fidelity = snap.meta.get("fidelity") or {}
        self.geometry = str(fidelity.get("geometry", "measured"))
        self.styles = str(fidelity.get("styles", "computed"))
        self.facts: Mapping[str, Any] = snap.meta.get("facts") or {}

    @property
    def from_source(self) -> bool:
        return self.styles == "declared"

    def finding(self, rule: str, node: Optional[Node], message: str, *, severity: Optional[str] = None,
                confidence: float = 0.8, evidence: Optional[Mapping[str, Any]] = None, fix: str = "",
                edits: Sequence[Mapping[str, Any]] = ()) -> UxFinding:
        spec = RULES[rule]
        loc = node.loc if node is not None else None
        return UxFinding(
            rule=rule, message=message, path=self.path, line=loc[0] if loc else 0, col=loc[1] if loc else 0,
            end_line=loc[2] if loc else 0, node=node.i if node is not None else None,
            severity=severity or spec.severity, confidence=confidence, evidence=dict(evidence or {}), fix=fix,
            edits=tuple(edits),
        )

    def edit(self, node: Node, find: str, replacement: str) -> Sequence[Mapping[str, Any]]:
        """A safe autofix inside the node's source lines (applied only when ``find`` is there)."""
        if node.loc is None:
            return ()
        return ({"line": node.loc[0], "end_line": node.loc[2], "find": find, "replace": replacement},)

    def with_severity(self, finding: UxFinding) -> UxFinding:
        override = self.profile.severity.get(finding.rule)
        return replace(finding, severity=override) if override else finding
