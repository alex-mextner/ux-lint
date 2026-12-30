"""Findings as text, JSON, JSON lines or SARIF 2.1.0.

WHAT THIS FILE IS
    Renderers for one ``check`` result. SARIF carries the rule catalog (level, principle, sources),
    stable fingerprints and the safe autofix as ``fixes``.

HOW IT'S REACHED
    ``uxlint check --format``.

INVARIANTS
    * Every renderer is a pure function of the result; text output is one finding per line plus its fix.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, List, Mapping, Sequence

from . import __version__
from .rules import DATA_DIR, RULES, UxFinding

_SARIF_LEVEL = {"error": "error", "warn": "warning", "info": "note"}


def text(result: Mapping[str, Any]) -> str:
    lines: List[str] = []
    for f in result["findings"]:
        where = f"{f.path}:{f.line}" if f.line else f.path
        lines.append(f"{where}: {f.severity} {f.rule} [{f.level} {f.principle}]: {f.message}")
        if f.fix:
            lines.append(f"    fix: {f.fix}" + ("  (autofix: uxlint check --fix)" if f.edits else ""))
    for err in result["errors"]:
        lines.append(f"{err['path']}: error: could not analyse: {err['error']}")
    counts: Dict[str, int] = {}
    for f in result["findings"]:
        counts[f.severity] = counts.get(f.severity, 0) + 1
    mode = "introduced by the change" if result.get("new_only") else "in the checked files"
    summary = ", ".join(f"{counts[s]} {s}" for s in ("error", "warn", "info") if s in counts) or "none"
    lines.append(f"uxlint: {len(result['files'])} UI files, findings {mode}: {summary} ({result['seconds']}s)")
    return "\n".join(lines)


def _payload(result: Mapping[str, Any]) -> Dict[str, Any]:
    return {**{k: v for k, v in result.items() if k != "findings"}, "findings": [f.to_dict() for f in result["findings"]]}


def as_json(result: Mapping[str, Any]) -> str:
    return json.dumps(_payload(result), indent=1, ensure_ascii=False)


def jsonl(result: Mapping[str, Any]) -> str:
    return "\n".join(json.dumps(f.to_dict(), ensure_ascii=False) for f in result["findings"])


def _fingerprint(f: UxFinding) -> str:
    return hashlib.sha256(f"{f.rule}\0{f.path}\0{f.message}".encode()).hexdigest()[:32]


def sarif(result: Mapping[str, Any]) -> str:
    principles = {p["id"]: p for p in json.loads((DATA_DIR / "principles.json").read_text(encoding="utf-8"))["principles"]}
    findings: Sequence[UxFinding] = result["findings"]
    used = sorted({f.rule for f in findings})
    rules = []
    for rule_id in used:
        spec = RULES[rule_id]
        principle = principles.get(spec.principle, {})
        rules.append({"id": rule_id, "shortDescription": {"text": spec.summary},
                      "help": {"text": f"{principle.get('statement', '')} Sources: {'; '.join(principle.get('sources', []))}".strip()},
                      "properties": {"level": spec.level, "principle": spec.principle, "tags": [spec.subsystem]}})
    results = []
    for f in findings:
        region = {"startLine": max(1, f.line)}
        if f.col:
            region["startColumn"] = f.col
        if f.end_line:
            region["endLine"] = max(f.end_line, f.line, 1)
        entry: Dict[str, Any] = {
            "ruleId": f.rule, "level": _SARIF_LEVEL.get(f.severity, "warning"), "message": {"text": f.message},
            "locations": [{"physicalLocation": {"artifactLocation": {"uri": f.path}, "region": region}}],
            "partialFingerprints": {"uxlint/v1": _fingerprint(f)},
            "properties": {"confidence": f.confidence, "fix": f.fix},
        }
        if f.edits:
            entry["fixes"] = [{"description": {"text": f.fix or "safe replacement"}, "artifactChanges": [{
                "artifactLocation": {"uri": f.path},
                "replacements": [{"deletedRegion": {"startLine": e["line"], "endLine": e["end_line"]},
                                  "insertedContent": {"text": ""}, "properties": {"find": e["find"], "replace": e["replace"]}}
                                 for e in f.edits]}]}]
        results.append(entry)
    return json.dumps({"$schema": "https://json.schemastore.org/sarif-2.1.0.json", "version": "2.1.0", "runs": [{
        "tool": {"driver": {"name": "uxlint", "version": __version__,
                            "informationUri": "https://github.com/alex-mextner/ux-lint", "rules": rules}},
        "results": results}]}, indent=1, ensure_ascii=False)


FORMATS = {"text": text, "json": as_json, "jsonl": jsonl, "sarif": sarif}
