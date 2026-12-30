#!/usr/bin/env python3
"""Merge/PR gate: a PR must carry a SCREENSHOT (an embedded image) as proof.

Generalizes the "no visual change ships without a screenshot" rule. It (1) decides whether a
screenshot is required (the PR touches a UI path, or the repo requires one on every PR) and
(2) fails unless the PR body or its comments embed at least one image. Use it as a CI check
at PR-open AND as a preflight at merge-time (the two enforcement points the rule wants).

A repo can require the image on EVERY PR (not only on UI paths) with
`SHIP_SCREENSHOT_REQUIRED=always` in its committed `.ship-config` - the same file and key
`gh ship` reads, so the CI check and the merge command apply one policy. The way out for a
PR with nothing to look at is a recorded one: a PR-body line `No visual surface: <reason>`,
accepted only under that policy and only when no changed file is a UI path.

Requires: gh (authenticated). PR number from argv[1] or $PR_NUMBER.

Knobs (env):
  PR_NUMBER         the PR (or pass it as the first argument).
  UI_PATH_REGEX     POSIX ERE, read as grep -E read it (no Python-only escapes such as a
                    digit class) and matched against each changed file path. If ANY changed file
                    matches, the PR is "UI-touching" and a screenshot is required. Order: a
                    `SHIP_UI_PATH_REGEX` committed in ./.ship-config (as in gh ship), else
                    this env, else the default below (common
                    front-end locations + any *.tsx/*.jsx/*.vue/*.svelte).
  REQUIRE_ALWAYS    "1" = require a screenshot on EVERY PR, ignore UI_PATH_REGEX. Unset:
                    "1" when ./.ship-config says `SHIP_SCREENSHOT_REQUIRED=always` (run it
                    from a checkout of the PR's BASE branch, as the workflow does, so a PR
                    cannot edit its own policy), else "0".
  (An embedded image counts only as an attachment URL; links into a repo branch never do.)
  ALLOW_NO_SHOT     a non-empty override REASON; logs it and passes (escape hatch for
                    genuinely non-visual UI-path changes, e.g. a CSS var rename).

Usage:
  PR_NUMBER=123 python3 ci/screenshots/require_screenshots.py
  REQUIRE_ALWAYS=1 python3 ci/screenshots/require_screenshots.py 123
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys

_UI_PATH_ALTERNATIVES = (
    r"(^|/)(components|pages|views|ui|app|src/app)/",
    r"\.(tsx|jsx|vue|svelte)$",
)
DEFAULT_UI_PATH_REGEX = "|".join(_UI_PATH_ALTERNATIVES)

# An image linked from a repo branch (raw.githubusercontent.com, blob/...?raw=true, a proof or
# pr-assets branch) renders broken in a private repo and is never proof. Under the every-PR policy
# (`strict`) only a real attachment counts (github.com/user-attachments/..., the user-images host,
# Forgejo/tracker /attachments/ URLs, absolute or root-relative); elsewhere any other image does.
_IMAGE_URL = re.compile(
    r"""!\[[^\]]*\]\(\s*<?((?:https?://|/)[^\s)>]+)|<img\b[^>]*?\bsrc\s*=\s*["']?((?:https?://|/)[^"'\s>]+)""",
    re.IGNORECASE,
)
_ANY_ATTACHMENT_REF = re.compile(
    r"https?://(?:github\.com/user-attachments/|(?:private-)?user-images\.githubusercontent\.com/)[^\s)>\"']+",
    re.IGNORECASE,
)
# Forgejo serves /owner/repo/attachments/<uuid>; trackers may put /api/ in front.
_FORGEJO_PATH = r"(?:/[\w.-]+/[\w.-]+)?/(?:api/)?attachments/"
_UUID_PREFIX = r"[0-9a-f]{8}-[0-9a-f]{4}-"
_ATTACHMENT_URL = re.compile(
    r"https?://github\.com/user-attachments/(?:assets|files)/"
    r"|https?://(?:private-)?user-images\.githubusercontent\.com/"
    # Forgejo / tracker attachments: a UUID-named attachment on any host.
    rf"|(?:https?://[^/\s]+)?{_FORGEJO_PATH}{_UUID_PREFIX}",
    re.IGNORECASE,
)
# Reference-style images: `![after][1]` with `[1]: <url>` on a line of its own.
_REF_LABEL = r"\[([^\]\n]+)\]:[ \t]*<?((?:https?://|/)[^\s>]+)"
_REFERENCE_DEF = re.compile(rf"^ {{0,3}}{_REF_LABEL}", re.MULTILINE)
_REFERENCE_USE = re.compile(r"!\[([^\]\n]*)\](?:\[([^\]\n]*)\])?(?!\()")
# What GitHub's drag-and-drop pastes for a file it hosts: a bare URL on a line of its own.
_BARE_ATTACHMENT = re.compile(
    r"^[ \t]*(https?://github\.com/user-attachments/assets/[\w-]+)[ \t]*$",
    re.IGNORECASE | re.MULTILINE,
)
_BRANCH_URL = re.compile(
    r"raw\.githubusercontent\.com|/blob/|/raw/|/tree/|/refs/heads/|[?&]raw=true",
    re.IGNORECASE,
)


def _image_urls(text: str) -> list:
    inline = [a or b for a, b in _IMAGE_URL.findall(text)]
    if "![" not in text:
        return inline
    # Reference-style: only a definition some image in the text actually uses (`![alt][label]`,
    # `![label][]` or `![label]`), never a plain link definition.
    used = {m.group(2) or m.group(1) for m in _REFERENCE_USE.finditer(text)}
    wanted = {label.strip().lower() for label in used}
    defs = [(m.group(1), m.group(2)) for m in _REFERENCE_DEF.finditer(text)]
    return inline + [url for label, url in defs if label.strip().lower() in wanted]


def attachment_image_urls(text: str, strict: bool = True) -> list:
    """Embedded images in `text` that count as proof: never a branch link; with `strict`, only a
    real attachment. Without `strict` any GitHub-hosted attachment reference (a link, a bare URL)
    counts as well, as it always did."""
    text = visible_text(text)
    urls = [
        url
        for url in _image_urls(text)
        if not _BRANCH_URL.search(url) and (not strict or _ATTACHMENT_URL.match(url))
    ]
    urls += _BARE_ATTACHMENT.findall(text)
    if not strict:
        urls += _ANY_ATTACHMENT_REF.findall(text)
    return urls


def attachment_image_urls_in(texts: list, strict: bool = True) -> list:
    """`attachment_image_urls` over each text on its own: the PR renders the body and each comment
    separately, so an unclosed comment or fence in one never hides an image in another."""
    return [url for text in texts for url in attachment_image_urls(text, strict)]


def branch_image_urls(text: str) -> list:
    """Embedded images in `text` that point into a repo branch (they do not count as proof)."""
    return [url for url in _image_urls(visible_text(text)) if _BRANCH_URL.search(url)]


_PROOF_PATH = re.compile(
    r"(^|/)(project/)?review-proofs?/|(^|/)pr-assets/|(^|/)proof/", re.IGNORECASE
)
_IMAGE_FILE = re.compile(r"\.(png|jpe?g|gif|webp|svg)$", re.IGNORECASE)
_UPLOAD = "upload proof images with attach-image <pr> <file>"
_EMBED = "and embed the URL; never commit them."
COMMITTED_PROOF_MESSAGE = f"FAIL: {_UPLOAD} {_EMBED}"


def committed_proof_images(files: list) -> list:
    """Image files a PR touches under a proof-like path (proof/, pr-assets/, review-proofs/...)."""
    return [f for f in files if _IMAGE_FILE.search(f) and _PROOF_PATH.search(f)]


NO_VISUAL_SURFACE_LABEL = "No visual surface:"
MIN_REASON_CHARS = 11

# HTML comments and code fences are cut in ONE pass, so whichever opens first in the document wins:
# a fence marker inside a comment never starts a fence, and a comment marker inside a fence never
# starts a comment; an inline code span is cut first, so a `<!--` quoted in one hides nothing. A fence is an opening run of 3+ backticks or tildes, up to a closing run of the
# same character (at least as long), or the end of the text.
_HIDDEN = re.compile(
    r"`[^`\n]+`"
    r"|<!--.*?(?:-->|\Z)"
    r"|^ {0,3}(([`~])\2{2,})(?![^\n]*`)[^\n]*\n.*?(?:^ {0,3}\1\2*[ \t]*$|\Z)",
    re.DOTALL | re.MULTILINE,
)


def visible_text(text: str) -> str:
    """`text` as the rendered PR shows it: LF line ends, no code fences, no HTML comments."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return _HIDDEN.sub("", text)


# `No visual surface: <reason>` on a line of its own (optionally a list item, optionally bold).
_DECLARATION_LINE = re.compile(
    r"^[ \t]*(?:[-*][ \t]+)?(?:\*\*)?no visual surface(?:\*\*)?:(?:\*\*)?[ \t]*(\S.*?)[ \t\r]*$",
    re.IGNORECASE | re.MULTILINE,
)
_PLACEHOLDER = re.compile(r"<[^<>]*>|\.{2,}|\u2026")


def no_visual_surface_reason(body: str) -> str:
    """The reason on a `No visual surface: <reason>` line of the PR body; '' when there is none.

    HTML comments and code fences are cut out first: text the rendered PR does not show is not
    a recorded reason. The reason must be a real sentence: at least MIN_REASON_CHARS characters
    once emphasis and trailing punctuation are stripped, and not just a `<placeholder>` or
    `...`, so a PR template that ships the line unfilled cannot satisfy the gate by itself.
    """
    body = visible_text(body)
    for match in _DECLARATION_LINE.finditer(body):
        reason = match.group(1)
        plain = reason.strip("*_` \t").rstrip(".!")
        if len(plain) < MIN_REASON_CHARS:
            continue
        if (
            "://" not in plain
            and len(_PLACEHOLDER.sub("", plain).strip(" ,;:/&-.*_")) < MIN_REASON_CHARS
        ):
            continue
        return reason
    return ""


def config_value(config_text: str, key: str) -> str:
    """The value of the LAST `key=value` line of a `.ship-config` text ('' when absent).

    Same rule as gh ship's loader: surrounding whitespace is stripped and `#` lines are skipped.
    """
    value = ""
    for raw in config_text.splitlines():
        line = raw.strip()
        if line.startswith(key + "="):
            value = line.partition("=")[2].strip()
    return value


def _read_config(path: str = ".ship-config") -> str:
    # A regular file only: gh ship ignores a symlinked or non-regular .ship-config.
    if os.path.islink(path) or not os.path.isfile(path):
        return ""
    with open(path, encoding="utf-8", errors="replace") as handle:
        return handle.read()


def _gh(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["gh", *args], capture_output=True, text=True, check=False)


def _changed_files(pr: str):
    result = _gh("pr", "diff", pr, "--name-only")
    if result.returncode != 0:
        return None
    return [line for line in result.stdout.splitlines() if line]


_POSIX_CLASSES = {
    "alpha": "a-zA-Z",
    "digit": "0-9",
    "alnum": "a-zA-Z0-9",
    "upper": "A-Z",
    "lower": "a-z",
    "space": " \\t\\n\\r\\f\\v",
    "blank": " \\t",
    "xdigit": "0-9A-Fa-f",
    "punct": "!-/:-@\\[-`{-~",
    "print": "\\x20-\\x7e",
    "graph": "\\x21-\\x7e",
    "cntrl": "\\x00-\\x1f\\x7f",
}


def _escape_to_python(nxt: str) -> str:
    """The Python spelling of an ERE backslash escape `\\<nxt>`."""
    if nxt in "<>":
        return r"\b"
    if nxt == "`":
        return r"\A"
    if nxt == "'":
        return r"\Z"
    if nxt in "wWsSbB" or nxt.isdigit():
        return "\\" + nxt
    if nxt.isalpha():
        return re.escape(nxt)
    return "\\" + nxt


def _bracket_class_item(ere: str, j: int):
    """(Python spelling, index after it) of the `[:name:]`/`[.x.]`/`[=x=]` item at j, or None."""
    kind = ere[j + 1]
    end = ere.find(kind + "]", j + 2)
    if end < 0:
        return None
    name = ere[j + 2 : end]
    item = _POSIX_CLASSES.get(name, "") if kind == ":" else re.escape(name)
    return item, end + 2


def _bracket_item(ere: str, j: int):
    """(Python spelling, index after it) of the single item at ere[j] inside a bracket expression."""
    if ere[j] == "[" and j + 1 < len(ere) and ere[j + 1] in ":.=":
        got = _bracket_class_item(ere, j)
        if got:
            return got
    ch = ere[j]
    return ("\\" + ch if ch in "\\[]^&|~" else ch), j + 1


def _bracket_to_python(ere: str, i: int):
    """(Python spelling, index after it) of the bracket expression opening at ere[i]; an unclosed
    one is a literal `[`."""
    n = len(ere)
    j = i + 1
    neg = j < n and ere[j] == "^"
    if neg:
        j += 1
    items = []
    first = True
    while j < n:
        if ere[j] == "]" and not first:
            return "[" + ("^" if neg else "") + "".join(items) + "]", j + 1
        first = False
        item, j = _bracket_item(ere, j)
        items.append(item)
    return r"\[", i + 1


def ere_to_python(ere: str) -> str:
    """Translate a POSIX ERE (grep -E) to a Python `re` pattern: bracket expressions (backslash is
    literal inside them, [:class:] names), GNU `\\<` `\\>` word edges, and non-special escapes.

    gh ship reads the same SHIP_UI_PATH_REGEX through this very function, so the check and the merge
    command cannot disagree about which files are UI paths."""
    out = []
    i, n = 0, len(ere)
    while i < n:
        c = ere[i]
        if c == "\\" and i + 1 < n:
            out.append(_escape_to_python(ere[i + 1]))
            i += 2
        elif c == "\\":
            out.append(r"\\")
            i += 1
        elif c == "[":
            piece, i = _bracket_to_python(ere, i)
            out.append(piece)
        else:
            out.append(c)
            i += 1
    return "".join(out)


def _compile(pattern: str):
    try:
        return re.compile(ere_to_python(pattern))
    except re.error as exc:
        print(f"::warning::invalid regex {pattern!r}: {exc}", file=sys.stderr)
        return None


def _err(message: str) -> None:
    print(message, file=sys.stderr)


class _Policy:
    """What this run enforces: the every-PR switch, the waiver, and the UI-path matcher."""

    def __init__(self) -> None:
        config = _read_config()
        regex = (
            config_value(config, "SHIP_UI_PATH_REGEX")
            or os.environ.get("UI_PATH_REGEX")
            or DEFAULT_UI_PATH_REGEX
        )
        # Only an explicit 0/1 in the (base-controlled) workflow env overrides the committed policy.
        env_always = os.environ.get("REQUIRE_ALWAYS", "")
        if env_always in ("0", "1"):
            self.always = env_always == "1"
        else:
            self.always = config_value(config, "SHIP_SCREENSHOT_REQUIRED") == "always"
        self.allow_no_shot = os.environ.get("ALLOW_NO_SHOT", "")
        ui_rx = _compile(regex)
        if ui_rx is None:
            # gh ship treats a regex it cannot compile as matching nothing, and as the default
            # under the every-PR policy (where a declaration is weighed against UI paths).
            default = ere_to_python(DEFAULT_UI_PATH_REGEX) if self.always else r"(?!)"
            ui_rx = re.compile(default)
        self.ui_rx = ui_rx


def _check_committed_proofs(pr: str, files, policy: _Policy) -> int | None:
    """Under the every-PR policy proof images are uploaded, never committed. ALLOW_NO_SHOT waives
    (a PR deleting them)."""
    if not policy.always:
        return None  # an opted-in repo's rule: other repos may keep proof images in a proof/ folder
    if files is None:
        # A huge PR: the image requirement still binds, only the proof-path check cannot run.
        _err(
            f"::warning::could not list changed files for PR #{pr} - the committed-proof-image "
            "check is skipped."
        )
        return None
    committed = committed_proof_images(files)
    if not committed:
        return None
    if policy.allow_no_shot:
        reason = policy.allow_no_shot
        print(f"PASS (overridden): proof images waived - reason: {reason}")
        return None
    _err(f"::error::PR #{pr} commits proof images ({', '.join(committed[:3])}).")
    _err(COMMITTED_PROOF_MESSAGE)
    return 1


def _check_screenshot_required(pr: str, files, policy: _Policy) -> int | None:
    """0 when the PR touches no UI path (nothing to prove), 1 when files are unlistable."""
    if policy.always:
        return None
    if files is None:
        _err(
            f"::error::could not list changed files for PR #{pr} - refusing rather than "
            "skip the visual-proof gate."
        )
        return 1
    if any(policy.ui_rx.search(name) for name in files):
        return None
    print(f"PASS: PR #{pr} does not touch UI paths - screenshot not required.")
    return 0


def _fetch_texts(pr: str):
    """(the PR body, [body] + each comment's text)."""
    view = _gh("pr", "view", pr, "--json", "body,comments")
    if view.returncode != 0:
        return "", []
    data = json.loads(view.stdout or "{}")
    body = data.get("body") or ""
    return body, [body] + [c.get("body") or "" for c in data.get("comments") or []]


def _check_image(pr: str, texts: list, policy: _Policy) -> int | None:
    if attachment_image_urls_in(texts, strict=policy.always):
        print(f"PASS: PR #{pr} has an embedded screenshot.")
        return 0
    branch_linked = [url for text in texts for url in branch_image_urls(text)]
    if branch_linked:
        _err(
            f"::warning::PR #{pr} links images from a repo branch ({branch_linked[0]}); they"
            " render broken and do not count. Upload the image as a PR attachment."
        )
    if policy.allow_no_shot:
        print(
            f"PASS (overridden): PR #{pr} has no screenshot but the requirement was waived"
            f" - reason: {policy.allow_no_shot}"
        )
        return 0
    return None


def _declaration(pr: str, body: str, policy: _Policy):
    """(exit code or None, why a declaration is not accepted). Under the every-PR policy a recorded
    `No visual surface: <reason>` line in the PR BODY is the way out, unless a changed file is a UI
    path (then there IS a surface)."""
    declared = no_visual_surface_reason(body) if policy.always else ""
    if not declared:
        return None, ""
    files = _changed_files(pr)
    if files is None:
        return (
            None,
            "the changed files could not be listed, so a UI path cannot be ruled out",
        )
    ui_files = [name for name in files if policy.ui_rx.search(name)]
    if ui_files:
        return None, "the PR touches UI paths (" + ", ".join(ui_files[:3]) + ")"
    print(
        f"PASS (declared): PR #{pr} has no screenshot; its body declares no visual"
        f" surface: {declared}"
    )
    return 0, ""


def _report_failure(pr: str, policy: _Policy, blocked_by: str) -> int:
    if policy.always:
        _err(
            f"::error::PR #{pr} has NO embedded screenshot (no image in body or comments), and"
            " this repo requires one on every PR."
        )
    else:
        _err(
            f"::error::PR #{pr} touches UI but has NO embedded screenshot (no image in body or"
            " comments)."
        )
    _err("FAIL: embed a screenshot of the result in the PR body.")
    if blocked_by:
        _err(
            f"      The body's '{NO_VISUAL_SURFACE_LABEL}' line is not accepted here: {blocked_by}."
        )
    elif policy.always:
        _err(
            "      When there is genuinely nothing to look at, add a PR-body line"
            f" '{NO_VISUAL_SURFACE_LABEL} <reason>' (recorded in the PR; edit the body to re-run"
            " this check)."
        )
    else:
        _err("      To waive a non-visual change: ALLOW_NO_SHOT=<reason> (logged).")
    return 1


def main(argv: list[str]) -> int:
    pr = argv[1] if len(argv) > 1 else os.environ.get("PR_NUMBER", "")
    if not pr:
        _err(f"Usage: {argv[0]} <pr-number>  (or set PR_NUMBER)")
        return 2
    policy = _Policy()
    files = _changed_files(pr)
    for code in (
        _check_committed_proofs(pr, files, policy),
        _check_screenshot_required(pr, files, policy),
    ):
        if code is not None:
            return code
    body, texts = _fetch_texts(pr)
    code = _check_image(pr, texts, policy)
    if code is not None:
        return code
    code, blocked_by = _declaration(pr, body, policy)
    if code is not None:
        return code
    return _report_failure(pr, policy, blocked_by)


if __name__ == "__main__":
    sys.exit(main(sys.argv))
