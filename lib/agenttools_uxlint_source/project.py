"""Cross-file facts of a project, for the questions one file cannot answer.

WHAT THIS FILE IS
    ``Project`` reads a source tree (a directory, or a git revision through ``git cat-file --batch``),
    extracts per-file facts (imports, JSX usage and its parent, feedback hosts and calls, routes and
    links, theme bridges, focus reporting, host key bindings) and answers what the project rules ask:
    what a surface reaches, which routes exist, whether the design system is used in an area.

HOW IT'S REACHED
    ``checks_project`` from tree and change checks, and the case scorer.

INVARIANTS
    * Facts are keyed by file content (git blob id, or sha1) and ``FACTS_VERSION``: an unchanged file
      is never parsed twice, a changed one always is (the incremental cache).
    * Test, story, fixture and vendored paths are not part of the project.
    * One ``git cat-file --batch`` process per repository, however many files and revisions are read.
"""

from __future__ import annotations

import atexit
import hashlib
import json
import os
import posixpath
import re
import subprocess
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Tuple

from . import tsx
from .adapters.jsx import own_returns
from .adapters.spans import source_templates
from .engine_source import SKIP_PATH

FACTS_VERSION = 1
_CODE = (".tsx", ".ts", ".jsx", ".js", ".mjs")
_SKIP_DIRS = frozenset(("node_modules", "dist", "build", "coverage", "vendor", "out"))
_EXTENSIONS = ("", ".tsx", ".ts", ".jsx", ".js", ".css", "/index.tsx", "/index.ts", "/index.jsx", "/index.js")
_IMPORT = re.compile(r"^\s*(?:import|export)\s+(?:type\s+)?([^'\";]*?)\s*(?:from\s+)?['\"]([^'\"]+)['\"]", re.M)
_DYNAMIC_IMPORT = re.compile(r"\bimport\(\s*['\"]([^'\"]+)['\"]\s*\)")
_DS_MODULE = re.compile(r"(^|/)(components/ui|ui-kit|design-system)(/|$)")
_ENTRY = re.compile(r"\b(?:createRoot|hydrateRoot)\s*\(|\bReactDOM\.render\s*\(")
_TOAST_SOURCE = re.compile(r"toast|sonner", re.I)
_TOAST_CALL = re.compile(r"(?<![\w.])toast(?:\.(?:error|success|warning|info|message|loading))?\s*\(")
_TOAST_HOST = re.compile(r"<(?:Toaster|Sonner|ToastContainer|ToastViewport)\b")
_ROUTE_JSX = re.compile(r"<Route\b[^>]*?\bpath=\{?\s*['\"]([^'\"]*)['\"]", re.S)
_ROUTE_OBJECT = re.compile(r"\{\s*path\s*:\s*['\"]([^'\"]*)['\"]\s*,\s*(?:element|Component|lazy|children)\b")
_SERVER_ROUTE = re.compile(r"\b(?:app|router|server)\.(?:get|post|put|patch|delete|use|all)\(\s*['\"](/[^'\"]*)['\"]")
_LINK = re.compile(r"(?<![\w-])(?:href|to)=\{?\s*['\"](/(?!/)[^'\"{}]*)['\"]|\bnavigate\(\s*['\"`](/(?!/)[^'\"`$]*)['\"`]")
# Only a bridge from the VS Code theme counts: an app's own light/dark switch does not follow the editor.
_THEME_BRIDGE = re.compile(r"vscode-(?:dark|light|high-contrast)|data-vscode-theme|ColorThemeKind|onDidChangeActiveColorTheme")
_SETS_DARK = re.compile(r"classList\.(?:toggle|add|replace)\([^)]{0,80}dark|setAttribute\(\s*['\"](?:class|data-theme)['\"][^)]*dark|"
                        r"className\s*=[^;\n]{0,80}dark")
_CSS_HOST_THEME = re.compile(r"\.vscode-(?:dark|light|high-contrast)")
_CSS_CLASS_DARK = re.compile(r"(?<![\w-])\.dark\b[^{}]*\{")
_DARK_UTILITY = re.compile(r"['\"`\s]dark:[a-z]")
_TEXT_INPUT = re.compile(r"<(?:Input|Textarea)\b|<textarea\b|contentEditable|<input\b(?![^>]*\btype=\{?['\"]"
                         r"(?:checkbox|radio|button|submit|range|color|file|hidden))")
# The webview tells its host that a field is focused (so the host's keybindings can stand aside).
_FOCUS_REPORT = re.compile(r"(?:sendEvent|postMessage|sendMessage)\s*\(\s*\{[^}]{0,200}input[-_:]?focus|"
                           r"setContext['\"]?\s*,\s*['\"][^'\"]*input[^'\"]*focus", re.I)
_HOST_CHANNEL = re.compile(r"usePlatform\w+\(|acquireVsCodeApi|useSharedEditorStateSync|postMessage\(")
_GROW = re.compile(r"(?<![\w:-])(?:flex-1|grow|flex-grow)(?![\w-])")
_FLEX_PARENT = re.compile(r"(?<![\w-])(?:inline-)?(?:flex|grid)(?![\w-])")
_HEADS = re.compile(r"\n(?=(?:export\s+)?(?:default\s+)?(?:async\s+)?function\s+[A-Z])")


class GitBatch:
    """One ``git cat-file --batch`` process of a repository; reads objects by any revision syntax."""

    def __init__(self, repo: Path) -> None:
        self.proc = subprocess.Popen(["git", "--no-optional-locks", "-C", str(repo), "cat-file", "--batch"],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.trees: Dict[str, List[Tuple[bytes, str, str]]] = {}

    def get(self, spec: str) -> Optional[Tuple[str, str, bytes]]:
        stdin, stdout = self.proc.stdin, self.proc.stdout
        assert stdin is not None and stdout is not None
        stdin.write(spec.encode() + b"\n")
        stdin.flush()
        head = stdout.readline().split()
        if len(head) < 3:
            return None
        data = stdout.read(int(head[2]))
        stdout.read(1)
        return head[0].decode(), head[1].decode(), data

    def tree(self, spec: str) -> List[Tuple[bytes, str, str]]:
        """(mode, name, object id) of one tree; identical trees of other revisions are read once."""
        if spec not in self.trees:
            found = self.get(spec)
            if found is None or found[1] != "tree":
                raise ValueError(f"no tree {spec}")
            data, i, entries = found[2], 0, []
            while i < len(data):
                space = data.index(b" ", i)
                nul = data.index(b"\0", space)
                entries.append((data[i:space], data[space + 1:nul].decode("utf-8", "replace"), data[nul + 1:nul + 21].hex()))
                i = nul + 21
            self.trees[spec] = entries
        return self.trees[spec]

    def close(self) -> None:
        if self.proc.stdin is not None:
            self.proc.stdin.close()
        self.proc.wait(timeout=10)


_BATCHES: Dict[str, GitBatch] = {}


def git_batch(repo: Path) -> GitBatch:
    key = str(repo)
    if key not in _BATCHES:
        _BATCHES[key] = GitBatch(repo)
        atexit.register(_BATCHES[key].close)
    return _BATCHES[key]


def wanted(path: str) -> bool:
    if SKIP_PATH.search(path):
        return False
    name = path.rsplit("/", 1)[-1]
    return name == "package.json" or (name.startswith("tsconfig") and name.endswith(".json")) \
        or path.endswith((*_CODE, ".css", ".html"))


def _walkable(name: str) -> bool:
    return name not in _SKIP_DIRS and not name.startswith(".")


class Source:
    """File list with content keys, and a reader: a directory on disk or a git revision."""

    def __init__(self, keys: Dict[str, str], read: Callable[[str], bytes]) -> None:
        self.keys, self.read = keys, read


def dir_source(root: Path) -> Source:
    contents: Dict[str, bytes] = {}
    keys: Dict[str, str] = {}
    for directory, names, files in os.walk(root):
        names[:] = sorted(n for n in names if _walkable(n))
        for name in sorted(files):
            path = Path(directory) / name
            rel = path.relative_to(root).as_posix()
            if not wanted(rel):
                continue
            try:
                data = path.read_bytes()
            except OSError:
                continue
            if len(data) <= 1_000_000:
                contents[rel] = data
                keys[rel] = hashlib.sha1(data).hexdigest()
    return Source(keys, contents.__getitem__)


def git_source(repo: Path, rev: str) -> Source:
    batch = git_batch(repo)
    keys: Dict[str, str] = {}

    def walk(tree: str, prefix: str) -> None:
        for mode, name, oid in batch.tree(tree):
            if mode == b"40000":
                if _walkable(name):
                    walk(oid, f"{prefix}{name}/")
            elif mode.startswith(b"100") and wanted(prefix + name):
                keys[prefix + name] = oid

    root = batch.get(f"{rev}^{{tree}}")
    if root is None:
        raise ValueError(f"no revision {rev}")
    walk(root[0], "")

    def read(path: str) -> bytes:
        found = batch.get(keys[path])
        return found[2] if found else b""

    return Source(keys, read)


class FactCache:
    """Facts of file contents, persisted as one JSON file; ``directory=None`` keeps them in memory."""

    def __init__(self, directory: Optional[Path] = None) -> None:
        self.path = None if directory is None else Path(directory) / f"project-facts-v{FACTS_VERSION}.json"
        self.facts: Dict[str, Dict[str, Any]] = {}
        self.dirty = False
        self.parsed = 0
        if self.path is not None and self.path.exists():
            try:
                self.facts = json.loads(self.path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                self.facts = {}

    def of(self, key: str, path: str, read: Callable[[str], bytes]) -> Dict[str, Any]:
        name = path.rsplit("/", 1)[-1]
        slot = f"{key}:{name if name.endswith('.json') else path.rsplit('.', 1)[-1]}"
        found = self.facts.get(slot)
        if found is None:
            found = extract(path, read(path).decode("utf-8", "replace"))
            self.facts[slot] = found
            self.dirty = True
            self.parsed += 1
        return found

    def save(self) -> None:
        if self.path is None or not self.dirty:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.facts, separators=(",", ":")), encoding="utf-8")
        tmp.replace(self.path)
        self.dirty = False


# -- per-file facts ----------------------------------------------------------------------------------


def _line(text: str, offset: int) -> int:
    return text.count("\n", 0, offset) + 1


_JSONC = re.compile(r'("(?:\\.|[^"\\])*")|//[^\n]*|/\*.*?\*/|,(?=\s*[}\]])', re.S)


def _json(text: str) -> Any:
    """JSON with comments and trailing commas (tsconfig): ``"@/*"`` is a string, not a comment."""
    try:
        return json.loads(_JSONC.sub(lambda m: m.group(1) or "", text))
    except ValueError:
        return {}


def extract(path: str, text: str) -> Dict[str, Any]:
    name = path.rsplit("/", 1)[-1]
    if name == "package.json":
        doc = _json(text) or {}
        bindings = [[b.get("key", ""), b.get("when", "")] for b in (doc.get("contributes") or {}).get("keybindings") or []]
        return {"package": True, "vscode": "vscode" in (doc.get("engines") or {}), "keybindings": bindings}
    if name.startswith("tsconfig"):
        options = (_json(text) or {}).get("compilerOptions") or {}
        return {"paths": {k: v[0] for k, v in (options.get("paths") or {}).items() if v}, "base": options.get("baseUrl", ".")}
    if path.endswith(".css"):
        return {"imports": [[m, [], 1] for m in re.findall(r"@import\s+['\"]([^'\"]+)['\"]", text)],
                "host_theme": bool(_CSS_HOST_THEME.search(text)), "class_dark": bool(_CSS_CLASS_DARK.search(text))}
    if not path.endswith(_CODE):
        return {}
    for start, end in source_templates(text):  # code written into strings is another file's, not this one's
        text = text[:start + 1] + re.sub(r"[^\n]", " ", text[start + 1:end]) + text[end:]
    imports: List[List[Any]] = []
    toast_names = False
    for m in _IMPORT.finditer(text):
        names = [p.split(" as ")[-1].strip() for p in re.split(r"[{},]", m.group(1)) if p.strip()]
        imports.append([m.group(2), names, _line(text, m.start())])
        toast_names = toast_names or (bool(_TOAST_SOURCE.search(m.group(2))) and any("toast" in n.lower() for n in names))
    imports += [[m.group(1), [], _line(text, m.start())] for m in _DYNAMIC_IMPORT.finditer(text)]
    toast = _TOAST_CALL.search(text) if toast_names else None
    router = any("router" in spec or spec == "wouter" for spec, _, _ in imports)
    mounts = bool(_ENTRY.search(text)) and any(spec.startswith("react-dom") for spec, _, _ in imports)
    facts: Dict[str, Any] = {
        "imports": imports,
        "mounts": mounts,
        "helpers": re.findall(r"export\s+(?:async\s+)?function\s+(\w+)", text) if mounts else [],
        "calls": sorted({n for _, names, _ in imports for n in names if re.search(rf"(?m)^{re.escape(n)}\s*\(", text)}),
        "toast": _line(text, toast.start()) if toast else 0,
        "host": bool(_TOAST_HOST.search(text)),
        "routes": _ROUTE_JSX.findall(text) + (_ROUTE_OBJECT.findall(text) if router else []),
        "server_routes": _SERVER_ROUTE.findall(text),
        "links": [[m.group(1) or m.group(2), _line(text, m.start())] for m in _LINK.finditer(text)],
        "theme_bridge": bool(_THEME_BRIDGE.search(text) and _SETS_DARK.search(text)),
        "dark_utilities": bool(_DARK_UTILITY.search(text)),
        "vscode_dark_mode": bool(re.search(r"darkMode\s*:[^\n]*vscode", text)),
        "text_input": bool(_TEXT_INPUT.search(text)),
        "reports_focus": bool(_FOCUS_REPORT.search(text)),
    }
    if path.endswith((".tsx", ".jsx")):
        facts.update(_jsx_facts(text))
    return facts


def _static_classes(el: tsx.Element) -> Optional[str]:
    """The element's classes when they are written out; None when an expression may add any."""
    classes = el.attr("className")
    style = el.attr("style")
    if classes is not None and classes.value is None:
        return None
    if style is not None and style.value is None and not (style.expr or "").startswith("{"):
        return None
    extra = " flex" if style is not None and re.search(r"display\s*:\s*['\"](?:inline-)?(?:flex|grid)", style.expr or "") else ""
    return (classes.value if classes is not None and classes.value else "") + extra


def _jsx_facts(text: str) -> Dict[str, Any]:
    """JSX component usages with their parent element, growing return roots, and the host channel span."""
    module = tsx.parse_tsx(text)
    uses: List[List[Any]] = []

    def walk(el: tsx.Element, parent: Optional[tsx.Element]) -> None:
        if el.tag[:1].isupper():
            if parent is None or not parent.tag[:1].islower() or "." in parent.tag:
                uses.append([el.tag, None, _line(text, el.start)])
            else:
                uses.append([el.tag, _static_classes(parent), _line(text, el.start)])
        inner = parent if el.tag in ("", "Fragment", "React.Fragment") else el
        for attr in el.attrs:
            for sub in attr.elements:
                walk(sub, None)
        for child in el.children:
            if isinstance(child, tsx.Element):
                walk(child, inner)
            elif isinstance(child, tsx.Expr):
                for sub in child.elements:
                    walk(sub, inner)

    grow: List[List[Any]] = []
    components = {id(r) for r in own_returns(module)}
    for root in module.roots:
        walk(root, None)
        classes = root.attr("className")
        if id(root) in components and root.tag[:1].islower() and classes is not None and classes.value \
                and _GROW.search(classes.value):
            grow.append([module.component_at(root.start), module.position(root.start)[0], module.position(root.open_end - 1)[0]])
    channel: List[int] = []
    for part in _spans(text):
        start, end = part
        if _HOST_CHANNEL.search(text, start, end):
            ret = re.compile(r"\breturn\s*[(<]").search(text, start, end)
            channel = [_line(text, start), _line(text, ret.start() if ret else end)]
            break
    return {"uses": uses, "grow": grow, "channel": channel}


def _spans(text: str) -> Iterable[Tuple[int, int]]:
    """Spans of top-level component functions (from each ``function X`` to the next)."""
    heads = [m.start() + 1 for m in _HEADS.finditer("\n" + text)]
    heads = [h - 1 for h in heads]
    return [(a, heads[k + 1] if k + 1 < len(heads) else len(text)) for k, a in enumerate(heads)]


# -- the project -------------------------------------------------------------------------------------


class Project:
    def __init__(self, facts: Dict[str, Dict[str, Any]]) -> None:
        self.facts = facts
        # (tsconfig directory, alias, target): a tsconfig's paths apply only below its own directory.
        self.aliases: List[Tuple[str, str, str]] = []
        for path, facts in self.facts.items():
            base = posixpath.dirname(path)
            for alias, target in (facts.get("paths") or {}).items():
                goal = posixpath.normpath(posixpath.join(base, facts.get("base", "."), target.rstrip("*")))
                self.aliases.append((base, alias.rstrip("*"), "" if goal == "." else goal + ("/" if target.endswith("*") else "")))
        self.packages = sorted((posixpath.dirname(p) for p, f in self.facts.items() if f.get("package")), key=len, reverse=True)
        self._imports: Dict[str, List[Tuple[str, List[str]]]] = {}
        self._closures: Dict[str, Set[str]] = {}
        self._importers: Optional[Dict[str, List[str]]] = None
        helpers = {p: set(f["helpers"]) for p, f in self.facts.items() if f.get("helpers")}
        # An entry mounts a React root itself, or calls a mount helper of a module that does.
        self.entries = sorted(p for p, f in self.facts.items() if (f.get("mounts") and not f.get("helpers")) or (
            f.get("calls") and any(set(f["calls"]) & helpers.get(t, set()) for t, _ in self.imports_of(p))))
        ds_users = {self.area(p) for p, f in self.facts.items()
                    if any(_DS_MODULE.search(spec) for spec, _, _ in f.get("imports", ()))}
        self._ds_areas = ds_users

    @classmethod
    def load(cls, source: Source, cache: Optional[FactCache] = None, *, save: bool = True) -> "Project":
        """Facts of every file of ``source``, parsing only contents the cache has not seen."""
        cache = cache or FactCache()
        project = cls({p: cache.of(k, p, source.read) for p, k in source.keys.items()})
        if save:
            cache.save()
        return project

    def with_file(self, path: str, data: bytes) -> "Project":
        """The same project with one file's content replaced (a previous or evaluated version)."""
        return Project({**self.facts, path: extract(path, data.decode("utf-8", "replace"))})

    def resolve(self, importer: str, spec: str) -> Optional[str]:
        if spec.startswith("."):
            base = posixpath.normpath(posixpath.join(posixpath.dirname(importer), spec))
        else:
            found = [(len(d), len(a), t + spec[len(a):]) for d, a, t in self.aliases
                     if a and spec.startswith(a) and (not d or importer.startswith(d + "/"))]
            if not found:
                return None
            base = posixpath.normpath(max(found)[2])
        return next((base + ext for ext in _EXTENSIONS if base + ext in self.facts), None)

    def imports_of(self, path: str) -> List[Tuple[str, List[str]]]:
        """(resolved file, imported names) for every project-local import of ``path``."""
        if path not in self._imports:
            out = []
            for spec, names, _ in self.facts.get(path, {}).get("imports", ()):
                target = self.resolve(path, spec)
                if target is not None:
                    out.append((target, names))
            self._imports[path] = out
        return self._imports[path]

    def importers(self, path: str) -> List[str]:
        if self._importers is None:
            self._importers = {}
            for p in self.facts:
                for target, _ in self.imports_of(p):
                    self._importers.setdefault(target, []).append(p)
        return self._importers.get(path, [])

    def closure(self, path: str) -> Set[str]:
        """Every project file ``path`` reaches through imports, itself included."""
        if path not in self._closures:
            seen, todo = {path}, [path]
            while todo:
                for target, _ in self.imports_of(todo.pop()):
                    if target not in seen:
                        seen.add(target)
                        todo.append(target)
            self._closures[path] = seen
        return self._closures[path]

    def surfaces(self, path: str) -> List[str]:
        return [e for e in self.entries if path in self.closure(e)]

    def surface_root_of(self, path: str) -> Optional[str]:
        """The entry that renders a component of ``path`` as its app (or ``path`` if it is an entry itself)."""
        if path in self.entries and self.facts[path].get("uses"):
            return path
        for entry in self.importers(path):
            if entry in self.entries and path.endswith(".tsx"):
                names = {n for target, found in self.imports_of(entry) if target == path for n in found}
                if names & {use[0] for use in self.facts[entry].get("uses", ())}:
                    return entry
        return None

    def package(self, path: str) -> str:
        return next((d for d in self.packages if not d or path.startswith(d + "/")), "")

    def area(self, path: str) -> str:
        """Package plus its first source directory: where "this code can use X" is decided."""
        package = self.package(path)
        rest = path[len(package) + 1:] if package else path
        return f"{package}/{rest.split('/', 1)[0]}" if "/" in rest else package

    def ds_available(self, path: str) -> bool:
        return not self._ds_areas or bool(_DS_MODULE.search(path)) or self.area(path) in self._ds_areas


__all__ = ["FACTS_VERSION", "FactCache", "Project", "Source", "dir_source", "extract", "git_source"]
