"""Apply the project profile to conflicting principles and record what it decided.

WHAT THIS FILE IS
    ``data/principles.json`` names the pairs that pull against each other (density vs target size,
    density vs contrast ...). Choices that change *what a rule measures* are read by the rule itself
    (target size, hover reveal, destructive confirmation, icon rows, replacements); this module applies
    the choices that change *how much a verdict weighs*, plus the profile's disabled rules and severity
    overrides.

HOW IT'S REACHED
    ``engine.analyze_graph`` after every rule ran.

INVARIANTS
    * A finding is never invented here; it may be dropped (disabled rule), re-weighted, or annotated
      with ``evidence.balance`` naming the choice.
"""

from __future__ import annotations

from dataclasses import replace
from typing import List, Sequence

from .profile import Profile
from .rules import UxFinding

_SPACIOUS_SOFT = ("layout.vertical-economy", "information.progressive-disclosure")


def apply(findings: Sequence[UxFinding], profile: Profile) -> List[UxFinding]:
    out: List[UxFinding] = []
    for finding in findings:
        if finding.rule in profile.disabled:
            continue
        evidence = dict(finding.evidence)
        severity = finding.severity
        if evidence.get("caption") and profile.choice("captions", "exempt") == "strict":
            severity, evidence["balance"] = "warn", "captions=strict"
        elif evidence.get("caption"):
            evidence["balance"] = "captions=exempt: de-emphasised section caption"
        if profile.density == "spacious" and finding.rule in _SPACIOUS_SOFT:
            severity, evidence["balance"] = "info", "density=spacious"
        if finding.rule == "a11y.target-size":
            evidence["balance"] = f"target_size={profile.target_standard}"
        severity = profile.severity.get(finding.rule, severity)
        out.append(replace(finding, severity=severity, evidence=evidence)
                   if severity != finding.severity or evidence != finding.evidence else finding)
    return out
