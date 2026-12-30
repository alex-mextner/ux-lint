"""Rules that need facts from other files: hosts, routes, parent layout, host key bindings, DS reach.

WHAT THIS FILE IS
    ``apply(project, path, findings)`` drops findings that only make sense where the design system
    exists and adds the cross-file findings of ``path``: a toast call in a surface that mounts no
    toast host, a webview that never maps the host theme onto its dark mode, a link to a route no
    router declares, ``flex-1`` on a child of a non-flex parent, host key bindings that fire while the
    user types in a webview.

HOW IT'S REACHED
    ``check.run_check``, ``gates.analyze_root`` and the case scorer, with a ``project.Project``.

INVARIANTS
    * A rule that cannot resolve a fact (unknown parent, no router, no surface) stays silent.
"""

from __future__ import annotations

import posixpath
import re
from typing import List, Sequence, Set

from .project import Project
from .rules import RULES, UxFinding

_EDITING_KEYS = frozenset(("backspace", "delete", "enter", "tab", "escape"))
_BUILTIN_INPUT = re.compile(r"!?\b(?:inputFocus|textInputFocus|editorTextFocus)\b")
_INPUT_CONTEXT = re.compile(r"input|typing|textfield|editing", re.I)
_FLEX = re.compile(r"(?<![\w-])(?:inline-)?(?:flex|grid)(?![\w-])")


def _finding(rule: str, path: str, line: int, message: str, *, fix: str, check: str, end_line: int = 0,
             confidence: float = 0.7, severity: str = "") -> UxFinding:
    return UxFinding(rule=rule, message=message, path=path, line=line, end_line=end_line or line,
                     severity=severity or RULES[rule].severity, confidence=confidence, evidence={"check": check}, fix=fix)


def toast_host(project: Project, path: str) -> List[UxFinding]:
    entry = project.surface_root_of(path)
    if entry is None or any(project.facts[f].get("host") for f in project.closure(entry)):
        return []
    components = [t for t, _ in project.imports_of(entry) if any(project.facts[f].get("toast") for f in project.closure(t))]
    if entry != path and (not components or components[0] != path):
        return []  # reported once, on the surface's app component
    callers = sorted(f for f in project.closure(path) if project.facts[f].get("toast"))
    if not callers:
        return []
    own = project.facts[path].get("toast")
    line = own or next((n for spec, _, n in project.facts[path].get("imports", ())
                        if (target := project.resolve(path, spec)) and any(c in project.closure(target) for c in callers)), 1)
    return [_finding("feedback.host-not-mounted", path, line,
                     f"toast() is called in {posixpath.basename(callers[0])}, but this surface mounts no <Toaster>: "
                     "the message never appears.", fix="Mount <Toaster /> in this surface's root.", check="feedback:toast-host",
                     end_line=max(n for _, _, n in project.facts[path].get("imports", [("", (), line)])), confidence=0.8)]


_PROBE_ENTRY = re.compile(r"(probe|harness|sandbox)[\w-]*\.[tj]sx$", re.I)


def theme_bridge(project: Project, path: str) -> List[UxFinding]:
    """A webview that uses ``dark:`` classes but never puts ``.dark`` on the page: they never apply."""
    if path not in project.entries or _PROBE_ENTRY.search(path):
        return []
    package = project.package(path)
    manifest = project.facts.get(posixpath.join(package, "package.json") if package else "package.json", {})
    if not manifest.get("vscode"):
        return []
    reached = [project.facts[f] for f in project.closure(path)]
    if not any(f.get("dark_utilities") for f in reached):
        return []  # CSS that maps variables under body.vscode-dark follows the theme without the class
    if any(f.get("theme_bridge") for f in reached) or any(
            f.get("vscode_dark_mode") for p, f in project.facts.items() if project.package(p) == package):
        return []
    return [_finding("theme.host-not-synced", path, 1,
                     "Nothing puts `.dark` on this webview's page, so its `dark:` styles never apply in a dark editor.",
                     end_line=10_000, fix="Toggle `dark` on <html> from the vscode-dark body class and watch for changes.",
                     check="theme:host-sync", confidence=0.7)]


def _route_match(target: str, routes: Sequence[str]) -> bool:
    parts = [p for p in target.split("/") if p]
    for route in routes:
        if route in ("*", "/*", ""):
            continue
        wanted = [p for p in route.split("/") if p]
        star = bool(wanted) and wanted[-1] in ("*",)
        if star:
            wanted = wanted[:-1]
        nested = not route.startswith("/")
        candidate = parts[-len(wanted):] if nested and len(parts) >= len(wanted) else parts
        if (len(candidate) == len(wanted) or (star and len(candidate) >= len(wanted))) and all(
                w.startswith(":") or w == c for w, c in zip(wanted, candidate)):
            return True
    return False


def dead_routes(project: Project, path: str) -> List[UxFinding]:
    links = project.facts[path].get("links")
    if not links:
        return []
    routes: Set[str] = set()
    for entry in project.surfaces(path):
        for f in project.closure(entry):
            routes.update(project.facts[f].get("routes", ()))
    if not any(r.strip("/*") for r in routes):
        return []  # no router in the surfaces that show this file
    served = [s.rstrip("/*") for f in project.facts.values() for s in f.get("server_routes", ()) if s.strip("/*")]
    out = []
    for target, line in links:
        bare = re.split(r"[?#]", target)[0].rstrip("/") or "/"
        if bare == "/" or bare.startswith("/api") or re.search(r"\.\w{2,5}$", bare):
            continue
        if _route_match(bare, sorted(routes)) or any(bare == s or bare.startswith(s + "/") for s in served):
            continue
        out.append(_finding("navigation.dead-route", path, line,
                            f"Link to \"{target}\", which no route declares: it lands on the fallback page.",
                            fix="Point it at an existing route or add the route.", check="navigation:dead-route",
                            severity="warn", confidence=0.7))
    return out


def grow_without_flex(project: Project, path: str) -> List[UxFinding]:
    out = []
    for component, line, end in project.facts[path].get("grow", ()):
        places = []
        for user in [path, *project.importers(path)]:
            local = {component} if user == path else set()
            for target, names in project.imports_of(user):
                if target == path:
                    local.update(n for n in names if n == component)
            places += [(user, classes, use_line) for tag, classes, use_line in project.facts[user].get("uses", ()) if tag in local]
        if not places or any(classes is None or _FLEX.search(classes) for _, classes, _ in places):
            continue
        user, _, use_line = places[0]
        out.append(_finding("layout.grow-without-flex-parent", path, line,
                            f"`flex-1` on <{component}>'s root does nothing: it is placed in a non-flex element "
                            f"({posixpath.basename(user)}:{use_line}), so it does not fill it.", end_line=end,
                            fix="Use h-full, or make the parent a flex column.", check="layout:grow-parent", confidence=0.65))
    return out


def _clauses(when: str) -> List[str]:
    """The alternatives of a ``when`` expression: split at ``||`` outside parentheses."""
    out, depth, start = [], 0, 0
    for i, c in enumerate(when):
        depth += {"(": 1, ")": -1}.get(c, 0)
        if not depth and when.startswith("||", i):
            out.append(when[start:i])
            start = i + 2
    return [*out, when[start:]]


def _needs_focus(clause: str) -> bool:
    """The clause holds only while something else is focused (``xFocused``, ``focusedView == ..``)."""
    return any(re.search(r"focus", term, re.I) and not re.search(r"input[-_]?focus", term, re.I)
               and "!=" not in term and not term.strip().startswith(("!", "(")) for term in clause.split("&&"))


def _steals(key: str, when: str) -> bool:
    *modifiers, main = key.lower().split("+")
    if main not in _EDITING_KEYS or set(modifiers) - {"shift"}:
        return False
    return any(not _needs_focus(clause) and not _INPUT_CONTEXT.search(_BUILTIN_INPUT.sub("", clause))
               for clause in _clauses(when or ""))


def host_keys(project: Project, path: str) -> List[UxFinding]:
    entry = project.surface_root_of(path)
    if entry is None or entry == path:
        return []
    package = project.package(entry)
    manifest = project.facts.get(posixpath.join(package, "package.json") if package else "package.json", {})
    stealing = sorted({k for k, when in manifest.get("keybindings", ()) if _steals(k, when)})
    if not manifest.get("vscode") or not stealing:
        return []
    reached = [project.facts[f] for f in project.closure(path)]
    if not any(f.get("text_input") for f in reached) or any(f.get("reports_focus") for f in reached):
        return []
    start, end = project.facts[path].get("channel") or [1, 1]
    return [_finding("keyboard.host-binding-steals-typing", path, start,
                     f"This webview has text fields but never tells the host when one is focused: the extension's "
                     f"{', '.join(stealing[:3])} keybindings fire while the user types.", end_line=end,
                     fix="On focusin/focusout post the state to the host, set a context key and exclude it in `when`.",
                     check="keyboard:host-binding", confidence=0.65, severity="warn")]


_RULES = (toast_host, theme_bridge, dead_routes, grow_without_flex, host_keys)


def apply(project: Project, path: str, findings: List[UxFinding]) -> List[UxFinding]:
    """Per-file findings filtered by project knowledge, plus the findings only the project can give."""
    if path not in project.facts:
        return findings
    if not project.ds_available(path):
        findings = [f for f in findings if f.rule != "ds.component-reuse"]
    for rule in _RULES:
        findings = findings + rule(project, path)
    return findings
