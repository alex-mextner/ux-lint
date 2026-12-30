#!/usr/bin/env python3
"""Check newly authored prose using text-lint's public input@1 and report@1 contracts."""

from __future__ import annotations

import argparse
import html
import json
import os
import re
import shutil
import subprocess
import sys
from bisect import bisect_right
from collections import defaultdict
from pathlib import Path, PurePosixPath
from time import monotonic

DOCS = {".md", ".mdx", ".markdown", ".txt", ".rst"}
CODE = {
    ".py",
    ".sh",
    ".js",
    ".jsx",
    ".ts",
    ".tsx",
    ".java",
    ".kt",
    ".kts",
    ".swift",
    ".rs",
    ".go",
    ".c",
    ".h",
    ".cpp",
    ".cc",
    ".hpp",
    ".cjs",
    ".mjs",
}
MARKDOWN = {".md", ".mdx", ".markdown"}
HASH_COMMENT = {".py", ".sh"}
NON_PROSE = {"cmakelists.txt"}
PY_DEPS = re.compile(r"(?:.+[-_.])?(?:requirements|constraints)(?:[-_.].+)?\.txt")
CHECK_BUDGET_SECONDS = 240
FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
JSX_TAG = re.compile(r"<([A-Za-z_$][\w$.:-]*(?=[\s/<>])|(?=>))")
JSX_CLOSE = re.compile(r"</([A-Za-z_$][\w$.:-]*|)\s*>")
JSX_ATTRIBUTE = re.compile(r"(?<!\S)(?:aria-label|placeholder|title|alt)\s*=\s*$")
# Quote/comment tokens consume their delimiters before braces and angle brackets are interpreted.
JSX_TOKEN = re.compile(
    r"""(?P<quoted>"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|`(?:\\.|[^`\\])*`)"""
    r"""|/\*[\s\S]*?(?:\*/|$)|//[^\n]*|[{}<>]"""
)
# Ordinary JS quoted strings only cross a source line via a backslash continuation.
JS_SOURCE_TOKEN = re.compile(
    r"""(?P<quoted>"(?:\\(?:\r\n|[\s\S])|[^"\\\r\n\u2028\u2029])*"|'(?:\\(?:\r\n|[\s\S])|[^'\\\r\n\u2028\u2029])*'|`(?:\\[\s\S]|[^`\\])*`)"""
    r"|/\*[\s\S]*?(?:\*/|$)|//[^\r\n\u2028\u2029]*|(?P<word>[\w$]+)|\S"
)
JS_REGEX = re.compile(
    r"/(?:\\[^\r\n\u2028\u2029]|\[(?:\\[^\r\n\u2028\u2029]|[^\]\\\r\n\u2028\u2029])*\]|[^/\\[\r\n\u2028\u2029])+/[a-z]*"
)
EXPRESSION_KEYWORDS = {
    "return",
    "yield",
    "await",
    "throw",
    "case",
    "default",
    "else",
    "void",
    "typeof",
    "delete",
}


JSX_BOUNDARY = re.compile(r"[<{]")
UI_CALL = re.compile(
    r"""\b(?:Text|LocalizedStringKey|NSLocalizedString|gettext|ngettext|alert|confirm|prompt|print|println)\s*\(\s*(["'])(.*?)\1"""
)
LOCALE = re.compile(
    r"""^\s*"[^"\\]*(?:\\.[^"\\]*)*"\s*:\s*("(?:\\.|[^"\\])*")\s*,?\s*$""",
)
SCISSORS = b" ------------------------ >8 ------------------------"
HUNK = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@")


class InputTypeError(TypeError):
    """The declared configuration, event or checker response has the wrong shape."""


def git(*args: str, data: bytes | None = None) -> bytes:
    return subprocess.run(
        ["git", "--literal-pathspecs", *args],
        input=data,
        stdout=subprocess.PIPE,
        check=True,
    ).stdout


def field(name: str, text: str, fmt: str = "plain") -> dict[str, str]:
    return {"name": name, "text": text, "format": fmt}


def local_mode() -> str:
    root = Path(os.fsdecode(git("rev-parse", "--show-toplevel").rstrip(b"\n")))
    if not (root / "rig.yaml").exists():
        return "warn"
    result = subprocess.run(
        ["rig", "config", "get", "ci", "--json", "-C", str(root)],
        capture_output=True,
        encoding="utf-8",
        check=False,
        timeout=15,
    )
    if result.returncode:
        if "config path 'ci' not found (no 'ci' under <root>)" in result.stderr:
            return "warn"
        raise ValueError(f"cannot read ci from rig.yaml: {result.stderr.strip()}")
    ci = json.loads(result.stdout)
    items = ci.get("items", {}) if isinstance(ci, dict) else None
    spec = items.get("text-lint", {}) if isinstance(items, dict) else None
    if not isinstance(spec, dict):
        raise InputTypeError("ci.items and ci.items.text-lint must be mappings")
    if "tier" in spec:
        raise ValueError("select ci.items.text-lint.variant instead of tier")
    mode = spec.get("variant", "warn")
    if mode not in ("warn", "block"):
        raise ValueError("ci.items.text-lint.variant must be warn or block")
    return mode


def raw_files(raw):
    names = iter(raw.split(b"\0"))
    files = []
    for metadata in names:
        _, mode, _, blob, status = metadata.split()
        path = next(names, None)
        if status.startswith((b"R", b"C")):
            path = next(names, None)
        if not path:
            raise ValueError("Git returned an incomplete raw file manifest")
        destination = PurePosixPath(os.fsdecode(path))
        files.append((mode, destination, blob.decode("ascii"), status))
    return files


def file_patches(revisions: list[str]):
    """Pair raw NUL-delimited names with patches. Git path quoting never enters field names."""
    data = git(
        "-c",
        "diff.suppressBlankEmpty=false",
        "diff",
        "--patch-with-raw",
        "-z",
        "--no-ext-diff",
        "--no-textconv",
        "--find-renames",
        "--diff-filter=ACMRT",
        "--unified=0",
        "--submodule=short",
        "--inter-hunk-context=0",
        "--no-abbrev",
        "--no-color",
        *revisions,
        "--",
    )
    if not data:
        return
    raw, separator, patches = data.partition(b"\0\0")
    if not separator:
        raise ValueError("Git did not return a raw patch manifest")
    files = raw_files(raw)
    chunks = re.split(rb"(?m)^diff --git ", patches)[1:]
    if sum(2 if status == b"T" else 1 for _, _, _, status in files) != len(chunks):
        raise ValueError("Git's patch count differs from its file manifest")
    patches = iter(chunks)
    for mode, path, blob, status in files:
        patch = next(patches)
        if status == b"T":
            # Git emits the old object deletion followed by the new object creation.
            patch = next(patches)
        if mode in (b"100644", b"100755"):
            yield path, blob, patch


def added_hunks(patch: bytes):
    next_line = None
    run = []
    for line in patch.decode("utf-8", errors="replace").split("\n"):
        match = HUNK.match(line)
        if match or line.startswith(" "):
            if run:
                yield next_line - len(run), run
                run = []
            if match:
                next_line = int(match[1])
            elif next_line is not None:
                next_line += 1
        elif next_line is not None and line.startswith("+"):
            run.append(line[1:])
            next_line += 1
    if run:
        yield next_line - len(run), run


def locale_path(path):
    return path.suffix.lower() == ".json" and any(
        part.lower() in {"locale", "locales", "i18n", "l10n", "translations"}
        for part in path.parts[:-1]
    )


def literal_lines(value, offset):
    return [
        (offset + line.start(), line[0].strip())
        for line in re.finditer(r"[^\n]+", value)
        if line[0].strip()
    ]


def note_attribute(text, boundary, token, values):
    literal = token[0]
    if literal[0] != "`" and JSX_ATTRIBUTE.search(text, boundary, token.start()):
        values.extend(literal_lines(literal[1:-1], token.start() + 1))


def type_arguments_end(text, start):
    """Skip a TSX component's type arguments, including nested generics and function types."""
    depth = 1
    for token in JS_SOURCE_TOKEN.finditer(text, start + 1):
        if token[0] == "<":
            depth += 1
        elif token[0] == ">" and text[token.start() - 1] != "=":
            depth -= 1
            if depth == 0:
                return token.end()
    return len(text)


class JsxElement:
    """Scan markup and embedded JS with explicit contexts, including JSX inside an expression."""

    def __init__(self, text, opening, closings):
        self.text = text
        self.cursor = opening.end()
        self.closings = closings
        self.values = []
        self.contexts = [("tag", opening[1])]
        self.valid = True

    def read(self):
        readers = {
            "tag": self.tag,
            "children": self.children,
            "expression": self.expression,
        }
        while self.valid and self.contexts:
            kind, context = self.contexts[-1]
            readers[kind](context)
        return self.cursor, self.values if self.valid else []

    def tag(self, name):
        if self.text.startswith("<", self.cursor):
            self.cursor = type_arguments_end(self.text, self.cursor)
        boundary = self.cursor
        for token in JSX_TOKEN.finditer(self.text, boundary):
            symbol = token[0]
            self.cursor = token.end()
            if token.lastgroup == "quoted":
                note_attribute(self.text, boundary, token, self.values)
            elif symbol == "{":
                self.contexts.append(("expression", (1, True)))
                return
            elif symbol == ">":
                self.contexts.pop()
                if not self.text.endswith("/>", 0, self.cursor):
                    self.valid = name in self.closings
                    self.contexts.append(("children", name))
                return
            elif symbol == "<":
                self.valid = False
                self.cursor = token.start()
                return
            boundary = self.cursor
        self.valid = False
        self.cursor = len(self.text)

    def children(self, name):
        boundary = JSX_BOUNDARY.search(self.text, self.cursor)
        if boundary is None:
            self.valid = False
            self.cursor = len(self.text)
            return
        content = self.text[self.cursor : boundary.start()]
        self.values.extend(literal_lines(content, self.cursor))
        self.cursor = boundary.end()
        if boundary[0] == "{":
            self.contexts.append(("expression", (1, True)))
            return
        close = JSX_CLOSE.match(self.text, boundary.start())
        if close:
            self.valid = name == close[1]
            self.cursor = close.end()
            self.contexts.pop()
            return
        nested = JSX_TAG.match(self.text, boundary.start())
        if nested is None:
            self.valid = False
            return
        self.cursor = nested.end()
        self.contexts.append(("tag", nested[1]))

    def expression(self, context):
        depth, may_open = context
        previous = ""
        offset = self.cursor
        while token := source_token(self.text, offset, may_open):
            offset = token.end()
            symbol = token[0]
            if symbol.startswith(("//", "/*")):
                continue
            if may_open and symbol == "<":
                nested = JSX_TAG.match(self.text, token.start())
                if nested:
                    self.cursor = nested.end()
                    self.contexts[-1] = ("expression", (depth, False))
                    self.contexts.append(("tag", nested[1]))
                    return
            if symbol == "{":
                depth += 1
            elif symbol == "}":
                depth -= 1
                if depth == 0:
                    self.cursor = token.end()
                    self.contexts.pop()
                    return
            may_open = tag_can_follow(token, previous)
            previous = symbol
        self.valid = False
        self.cursor = len(self.text)


def source_token(text, offset, may_open):
    token = JS_SOURCE_TOKEN.search(text, offset)
    if token and token[0] == "/" and may_open:
        return JS_REGEX.match(text, token.start()) or token
    return token


def tag_can_follow(token, previous):
    if token.re is JS_REGEX or token.lastgroup == "quoted":
        return False
    if token.lastgroup == "word":
        return token[0] in EXPRESSION_KEYWORDS and previous != "."
    return token[0] not in (")", "]", ".")


def jsx_strings(blob):
    """Index static attributes and child text by Git line. Ignore TS types and quoted source."""
    text = git("cat-file", "blob", blob).decode(errors="replace")
    breaks = [m.start() for m in re.finditer("\n", text)]
    closings = {m[1] for m in JSX_CLOSE.finditer(text)}
    by_line = defaultdict(list)
    offset = 0
    previous = ""
    may_open = True
    while token := source_token(text, offset, may_open):
        offset = token.end()
        if token[0].startswith(("//", "/*")):
            continue
        opens_element = may_open and token[0] == "<"
        opening = JSX_TAG.match(text, token.start()) if opens_element else None
        may_open = tag_can_follow(token, previous)
        previous = token[0]
        if opening:
            offset, values = JsxElement(text, opening, closings).read()
            for pos, value in values:
                by_line[bisect_right(breaks, pos) + 1].append(value)
    return by_line


def source_strings(suffix, line, attributes):
    line = line.strip()
    markers = ("#",) if suffix in HASH_COMMENT else ("//", "/*")
    if line.startswith(markers) and not line.startswith("#!"):
        count = 1 if suffix in HASH_COMMENT else 2
        text = (
            (line[count:-2] if line.endswith("*/") else line[count:])
            .lstrip("/*!" if count == 2 else "#")
            .strip()
        )
        if text:
            yield "prose", text
        return
    for match in UI_CALL.finditer(line):
        yield "ui-strings", match[2]
    if suffix in {".tsx", ".jsx"}:
        for value in attributes:
            yield "ui-strings", value


def locale_fields(path, start, lines):
    for index, line in enumerate(lines, start):
        match = LOCALE.match(line)
        if match:
            text = json.loads(match[1])
            if text.strip():
                yield "ui-strings", field(f"{path}:{index}#1", text)


def source_fields(path, start, lines, attributes):
    if locale_path(path):
        yield from locale_fields(path, start, lines)
        return
    suffix = path.suffix.lower()
    for index, line in enumerate(lines, start):
        for part, (profile, text) in enumerate(
            source_strings(suffix, line, attributes.get(index, ())), 1
        ):
            if text.strip():
                yield profile, field(f"{path}:{index}#{part}", text.strip())


def fields_for_hunk(path, start, lines, attributes):
    suffix = path.suffix.lower()
    if suffix in DOCS:
        prose = "\n".join(lines)
        if prose.strip():
            markdown = suffix in MARKDOWN
            yield (
                "md" if markdown else "prose",
                field(f"{path}:{start}", prose, "markdown" if markdown else "plain"),
            )
        return
    yield from source_fields(path, start, lines, attributes)


def prose_path(path):
    name = path.name.lower()
    if name in NON_PROSE or PY_DEPS.fullmatch(name):
        return False
    if path.suffix.lower() == ".txt" and any(
        part.lower() in {"requirements", "constraints"} for part in path.parts[:-1]
    ):
        return False
    return path.suffix.lower() in DOCS | CODE or locale_path(path)


def added_lines(revisions):
    """Use final blob IDs and final-side coordinates, including for renamed files."""
    for path, blob, patch in file_patches(revisions):
        if prose_path(path):
            for start, lines in added_hunks(patch):
                yield path, blob, start, lines


def merge_line_filter(revisions):
    if revisions != ["--cached"]:
        return None
    raw = git("rev-parse", "--git-path", "MERGE_HEAD").rstrip(b"\n")
    merge_file = Path(os.fsdecode(raw))
    if not merge_file.is_file():
        return None
    common = None
    for parent in merge_file.read_text().splitlines():
        additions = {
            (path, line)
            for path, _, start, lines in added_lines(["--cached", parent])
            for line in range(start, start + len(lines))
        }
        common = additions if common is None else common & additions
    return common


def fenced_lines(blob):
    """Exclude code fences even when the zero-context diff starts inside one."""
    fence = ""
    ignored = set()
    for index, line in enumerate(
        git("cat-file", "blob", blob).decode(errors="replace").split("\n"), 1
    ):
        match = FENCE.match(line)
        if fence:
            ignored.add(index)
            if match and match[1].startswith(fence) and not match[2].strip():
                fence = ""
        elif match and (match[1][0] != "`" or "`" not in match[2]):
            fence = match[1]
            ignored.add(index)
    return ignored


def included_runs(path, start, lines, common, ignored):
    """Keep physical line numbers and keep disjoint edits in separate fields."""
    group = []
    for number, line in enumerate(lines, start):
        if number not in ignored and (common is None or (path, number) in common):
            group.append(line)
        elif group:
            yield number - len(group), group
            group = []
    if group:
        yield start + len(lines) - len(group), group


def changed_fields(revisions: list[str]):
    common = merge_line_filter(revisions)
    grouped = defaultdict(list)
    fences = {}
    jsx = {}
    for path, blob, start, lines in added_lines(revisions):
        suffix = path.suffix.lower()
        if suffix in MARKDOWN and blob not in fences:
            fences[blob] = fenced_lines(blob)
        if suffix in {".tsx", ".jsx"} and blob not in jsx:
            jsx[blob] = jsx_strings(blob)
        ignored = fences.get(blob, ()) if suffix in MARKDOWN else ()
        for number, run in included_runs(path, start, lines, common, ignored):
            for profile, item in fields_for_hunk(path, number, run, jsx.get(blob, {})):
                grouped[profile].append(item)
    return grouped.items()


def finding_location(field_name, line):
    valid_field = field_name is None or isinstance(field_name, str)
    if not valid_field or type(line) is not int or line < 1:
        raise ValueError("text-lint returned an invalid field or line")
    if field_name is None:
        # Whole-text findings (the advisory Laya score) carry no field.
        return f"whole text (line {line})"
    source = re.fullmatch(r"(.+):([1-9]\d*)(#\d+)?", field_name, re.DOTALL)
    if source:
        physical_line = int(source[2]) if source[3] else int(source[2]) + line - 1
        return f"{source[1]}:{physical_line}{source[3] or ''}"
    return f"{field_name} (line {line})"


def add_report(summary, profile, report):
    if (
        not isinstance(report, dict)
        or report.get("schema") != "text-lint/report@1"
        or report.get("verdict") not in ("pass", "warn", "block")
    ):
        raise ValueError("text-lint returned an invalid report")
    engines = report.get("engines")
    laya = engines.get("laya") if isinstance(engines, dict) else None
    if not isinstance(laya, dict) or not isinstance(laya.get("status"), str):
        raise InputTypeError("text-lint report has no valid engines.laya.status")
    findings, suppressed = report.get("findings"), report.get("suppressed")
    if not isinstance(findings, list) or not isinstance(suppressed, list):
        raise InputTypeError("text-lint requires findings and suppressed arrays")
    summary.append(
        f"{profile}: {report['verdict']}; Laya {laya['status']} {laya.get('reason', '')}".rstrip()
    )
    for finding in findings:
        if (
            not isinstance(finding, dict)
            or not {"field", "line", "rule_id", "message"} <= finding.keys()
        ):
            raise ValueError("text-lint report contains an incomplete finding")
        summary.append(
            f"{finding_location(finding['field'], finding['line'])}: {finding['rule_id']} — {finding['message']}"
        )
    for item in suppressed:
        if not isinstance(item, dict) or not {"rule_id", "reason"} <= item.keys():
            raise ValueError("text-lint report contains an incomplete suppression")
        summary.append(f"Suppressed {item['rule_id']}: {item['reason']}")


def check(profile, fields, mode, ci, summary, timeout=CHECK_BUDGET_SECONDS):
    args = [
        "text-lint",
        "check",
        "--input-json",
        "--profile",
        profile,
        "--enforce",
        mode,
        "--format",
        "json",
    ]
    if ci:
        args += ["--laya-mode", "ci"]
    payload = json.dumps({"schema": "text-lint/input@1", "fields": fields})
    result = subprocess.run(
        args,
        input=payload,
        capture_output=True,
        encoding="utf-8",
        check=False,
        timeout=timeout,
    )
    if result.returncode not in (0, 1):
        # Prefix every external line so PR text cannot become a runner command.
        for line in result.stderr.splitlines():
            print(f"text-lint error: {runner_line(line, ci)}", file=sys.stderr)
        details = result.stderr.strip().splitlines()
        reason = f": {details[-1][:300]}" if details else ""
        raise ValueError(f"checker exited {result.returncode}{reason}")
    add_report(summary, profile, json.loads(result.stdout))
    return result.returncode


def git_comment_prefix() -> bytes:
    # Match Git's editor scissors and respect a configured comment prefix. A repository
    # without the setting uses '#'. stripspace keeps real trailers and removes comments.
    result = subprocess.run(
        ["git", "config", "--null", "--get-regexp", r"^core\.comment(char|string)$"],
        capture_output=True,
        check=False,
    )
    if result.returncode not in (0, 1):
        raise ValueError("cannot read Git's comment prefix")
    values = [r.partition(b"\n")[2] for r in result.stdout.split(b"\0") if r]
    return values[-1] if values else b"#"


def commit_cleanup_mode(editing: bool) -> str:
    result = subprocess.run(
        ["git", "config", "--get", "commit.cleanup"], capture_output=True, check=False
    )
    if result.returncode not in (0, 1):
        raise ValueError("cannot read Git's commit cleanup mode")
    mode = result.stdout.decode().strip() or "default"
    if mode == "default":
        return "strip" if editing else "whitespace"
    if mode == "scissors" and not editing:
        return "whitespace"
    return mode


def split_scissors(message, prefix):
    lines = message.splitlines(keepends=True)
    for index, line in enumerate(lines):
        value = line.rstrip(b"\r\n")
        selected = value[:1] if prefix == b"auto" else prefix
        if value == selected + SCISSORS:
            return b"".join(lines[:index]), b"".join(lines[index + 1 :]), selected
    return message, b"", prefix


def commit_message(path: Path) -> str:
    message = path.read_bytes()
    # Git sets GIT_EDITOR=: for a non-editor commit. A caller can also select the
    # colon editor explicitly; a real editor template distinguishes that case.
    editing = os.environ.get("GIT_EDITOR") != ":" or bool(
        re.search(rb"(?m)^. Please enter the commit message", message)
    )
    cleanup = commit_cleanup_mode(editing)
    if editing and cleanup in ("verbatim", "whitespace"):
        prefix = git_comment_prefix()
        before, after, _ = split_scissors(message, prefix)
        if re.search(rb"(?m)^diff --git ", after):
            message = before
    if cleanup == "verbatim":
        return message.decode(errors="replace")
    if cleanup == "whitespace":
        return git("stripspace", data=message).decode(errors="replace")
    return editor_message(message, cleanup)


def editor_message(message: bytes, cleanup: str) -> str:
    before, _, prefix = split_scissors(message, git_comment_prefix())
    lines = before.splitlines(keepends=True)
    if cleanup == "scissors":
        return git("stripspace", data=b"".join(lines)).decode(errors="replace")
    if prefix == b"auto":
        # Git chose a prefix for its editor template. Preserve a real message line
        # such as '#123' when Git used another marker for its status/instructions.
        prefix = next(
            (
                line[:1]
                for line in lines
                if line[1:].startswith(b" Please enter the commit message")
            ),
            b"#",
        )
    return git(
        "-c",
        "core.commentChar=" + os.fsdecode(prefix),
        "-c",
        "core.commentString=" + os.fsdecode(prefix),
        "stripspace",
        "--strip-comments",
        data=b"".join(lines),
    ).decode(errors="replace")


def pull_request_inputs(path: Path):
    event = json.loads(path.read_text(encoding="utf-8"))
    change = event.get("pull_request") if isinstance(event, dict) else None
    if not isinstance(change, dict) or not isinstance(change.get("title"), str):
        raise InputTypeError("Actions event must contain a pull request with a title")
    body = change.get("body")
    if body is not None and not isinstance(body, str):
        raise InputTypeError("pull request body must be text or null")
    revisions = []
    for side in ("base", "head"):
        revision = change.get(side)
        if not isinstance(revision, dict) or not isinstance(revision.get("sha"), str):
            raise InputTypeError(f"pull request event has no {side} commit")
        revisions.append(revision["sha"])
    fields = [field("title", change["title"])]
    if body and body.strip():
        fields.append(field("body", body, "markdown"))
    return revisions[0], revisions[1], fields


def metadata_file_fields(title_file, body_file):
    fields = []
    for name, path, kind in (
        ("title", title_file, "plain"),
        ("body", body_file, "markdown"),
    ):
        if path is not None:
            value = path.read_text(encoding="utf-8")
            if value.strip():
                fields.append(field(name, value, kind))
    return fields


def ci_inputs(args):
    if args.base is not None or args.head is not None:
        if not args.base or not args.head:
            raise ValueError("provide both --base and --head")
        return (
            args.base,
            args.head,
            metadata_file_fields(args.title_file, args.body_file),
        )
    if args.title_file is not None or args.body_file is not None:
        raise ValueError("--title-file and --body-file require --base and --head")
    event_path = os.environ.get("GITHUB_EVENT_PATH")
    if not event_path:
        raise ValueError("outside Actions supply --base and --head")
    return pull_request_inputs(Path(event_path))


def collect(args):
    if args.event == "commit-msg":
        message = commit_message(args.message)
        return [("commit", [field("message", message)])] if message.strip() else []
    if args.event == "staged":
        return list(changed_fields(["--cached"]))
    if os.environ.get("CI") != "true":
        raise ValueError("the CI command requires an actual CI runner")
    base, head, pr_fields = ci_inputs(args)
    sha = re.compile(r"(?:[0-9a-f]{40}|[0-9a-f]{64})")
    if not all(sha.fullmatch(value) for value in (base, head)):
        raise ValueError("invalid event base or head commit")
    git("merge-base", base, head)
    groups = list(changed_fields([f"{base}...{head}"]))
    records = git(
        "log",
        "--no-show-signature",
        "-z",
        "--reverse",
        "--format=%H%x00%B",
        f"{base}..{head}",
    ).split(b"\0")
    if records[-1] == b"":
        records.pop()
    if len(records) % 2:
        raise ValueError("Git returned an incomplete commit record")
    commits = [
        field(f"commit {sha.decode('ascii')}", message.decode(errors="replace"))
        for sha, message in zip(records[::2], records[1::2])
        if message.strip()
    ]
    if commits:
        groups.append(("commit", commits))
    if pr_fields:
        groups.append(("pr", pr_fields))
    return groups


def check_groups(groups, mode, ci, summary, deadline):
    worst = 0
    for index, (profile, fields) in enumerate(groups):
        remaining = deadline - monotonic()
        if remaining <= 0:
            skipped = ", ".join(name for name, _ in groups[index:])
            reason = f"shared time budget exhausted before {skipped}"
            summary.append(f"Check unavailable: {reason}")
            return 2
        try:
            result = check(profile, fields, mode, ci, summary, remaining)
        except (OSError, ValueError, InputTypeError, subprocess.SubprocessError) as exc:
            summary.append(f"Check unavailable: {profile}: {exc}")
            result = 2
        worst = max(worst, result)
    return worst


def runner_line(line, ci):
    return line.replace("##[", "## [") if ci else line


def write_summary(summary, ci):
    for entry in summary:
        for line in entry.splitlines():
            print(f"text-lint: {runner_line(line, ci)}")
    if ci and os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as target:
            escaped = html.escape("\n".join(summary))
            target.write(f"### Text lint\n\n<pre>{escaped}</pre>\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="event", required=True)
    commands.add_parser("staged")
    commands.add_parser("commit-msg").add_argument("message", type=Path)
    ci_command = commands.add_parser("ci")
    ci_command.add_argument("--enforce", choices=("warn", "block"), required=True)
    ci_command.add_argument("--base", help="base commit SHA for a non-GitHub CI runner")
    ci_command.add_argument("--head", help="head commit SHA for a non-GitHub CI runner")
    ci_command.add_argument(
        "--title-file",
        type=Path,
        help="pull request title for the explicit commit range",
    )
    ci_command.add_argument(
        "--body-file", type=Path, help="pull request body for the explicit commit range"
    )
    args = parser.parse_args()
    ci = args.event == "ci"
    if not ci and not shutil.which("text-lint"):
        print(
            "text-lint: checker unavailable; install text-lint through Rig to check this commit.",
            file=sys.stderr,
        )
        return 0
    summary = []
    worst = 0
    deadline = monotonic() + CHECK_BUDGET_SECONDS
    try:
        groups = collect(args)
        if not groups:
            return 0
        mode = args.enforce if ci else local_mode()
        worst = check_groups(groups, mode, ci, summary, deadline)
    except (OSError, ValueError, InputTypeError, subprocess.SubprocessError) as exc:
        summary.append(f"Check unavailable: {exc}")
        worst = 2
    write_summary(summary, ci)
    if ci and args.enforce == "warn":
        return 0
    return 1 if worst and not ci else worst


if __name__ == "__main__":
    sys.exit(main())
