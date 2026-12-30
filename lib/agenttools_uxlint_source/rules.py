"""Rule registry, thresholds and the finding type of UX Lint.

WHAT THIS FILE IS
    One table of every rule (id, level L1-L7, subsystem, tier, input kind, severity, version,
    principle, one-line purpose), the numeric ``Thresholds`` the metric rules use, and ``UxFinding``,
    the value every rule returns. Table-driven rules get their requirements from ``data/`` (rows are
    "checks", rules are the operators that evaluate them). ``uxlint rules`` prints this table, the eval
    groups by it, and the cache keys on ``ruleset_digest``: change a rule's logic -> bump its version.

HOW IT'S REACHED
    ``checks_*`` modules import ``UxFinding``; ``gates`` turns one into an ``agenttools_gates`` finding.

INVARIANTS
    * Rule ids are ``<family>.<name>`` and stable; the six information-design ids that the owner's
      desired report names (``information.density`` ...) are exactly those strings.
    * Severity defaults to ``warn``: UX lint advises, it does not block, until a rule has a measured
      precision (``stage`` in the gate platform moves it up, never this table).
    * ``Thresholds`` are plain numbers with a documented unit; ``digest`` covers all of them so a config
      change never reuses a cached result. ``ruleset_digest`` also covers every data table.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

LEVELS = ("L1", "L2", "L3", "L4", "L5", "L6", "L7")
INPUTS = ("snapshot", "compare", "source", "diff", "probe")
DATA_DIR = Path(__file__).resolve().parent / "data"


@dataclass(frozen=True)
class Rule:
    id: str
    level: str
    subsystem: str  # accessibility | interaction | information | layout | visual | design-system | technical | cognitive | product | copy
    tier: int  # gate platform tier: 0 regex, 1 ast/heuristic, 2 graph, 4 probe
    input: str  # snapshot | compare | source | diff | probe
    version: int
    severity: str
    summary: str
    principle: str = ""  # id in data/principles.json


def _r(id: str, level: str, subsystem: str, tier: int, input: str, principle: str, summary: str,
       severity: str = "warn", version: int = 1) -> Rule:
    return Rule(id, level, subsystem, tier, input, version, severity, summary, principle)


RULES: Dict[str, Rule] = {r.id: r for r in (
    # -- information design (metric rules over entry lists; the owner's desired report) --
    _r("information.density", "L3", "information", 2, "snapshot", "density",
       "Most of each entry's height is spent on secondary lines instead of the values users scan for."),
    _r("information.hierarchy", "L3", "information", 2, "snapshot", "hierarchy",
       "Too many fields sit in the middle prominence tier: name, value and details compete."),
    _r("information.progressive-disclosure", "L3", "information", 2, "snapshot", "progressive-disclosure",
       "Rarely used details are always visible on every entry; show them on demand."),
    _r("layout.vertical-economy", "L3", "layout", 2, "snapshot", "density",
       "Entry pitch is large for what it carries, so few entries fit in the viewport."),
    _r("information.redundancy", "L3", "information", 2, "snapshot", "redundancy",
       "Captions or metadata repeat identically on sibling entries; hoist or merge them."),
    _r("visual.complexity", "L4", "visual", 2, "snapshot", "visual-complexity",
       "Boxes and dividers per entry are out of proportion to the data inside."),
    _r("information.proximity", "L3", "information", 2, "snapshot", "proximity",
       "A control sits closer to another control's label than to its own (semantic vs visual structure)."),
    _r("information.group-heading", "L3", "information", 2, "snapshot", "proximity",
       "A heading is closer to the preceding group than to the group it introduces."),
    _r("information.label-missing", "L3", "information", 2, "snapshot", "labelling",
       "A form control has no label, declared or inferable from geometry."),
    _r("information.density-regression", "L3", "information", 2, "compare", "density",
       "The same screen carries the same or more data but its density fell."),
    # -- technical / accessibility over geometry --
    _r("ux.clipped-text", "L1", "technical", 2, "snapshot", "overflow",
       "Text is cut by its container without an ellipsis, so information is lost."),
    _r("ux.offscreen-content", "L1", "technical", 2, "snapshot", "overflow",
       "Content extends beyond the viewport width: horizontal scrolling or lost controls."),
    _r("ux.unreachable-control", "L1", "technical", 2, "snapshot", "overflow",
       "An interactive element is covered by another element at its centre."),
    _r("a11y.target-size", "L1", "accessibility", 2, "snapshot", "target-size",
       "A pointer target is smaller than the profile's minimum (WCAG 2.2 SC 2.5.8, platform guides).",
       severity="info", version=2),
    _r("a11y.text-contrast", "L1", "accessibility", 2, "snapshot", "contrast",
       "Text contrast against its effective background is below WCAG AA (4.5:1, 3:1 large).", version=2),
    _r("ds.sibling-inconsistency", "L2", "design-system", 2, "snapshot", "consistency",
       "Sibling entries of one structure differ in padding, radius, font size or colour."),
    _r("ds.type-scale-outlier", "L2", "design-system", 2, "snapshot", "design-tokens",
       "A font size occurs on very few elements of the screen while the rest use a small scale."),
    _r("visual.alignment-drift", "L4", "visual", 2, "snapshot", "alignment",
       "Left edges of sibling text differ by 1-3 px: a near-miss alignment."),
    _r("visual.rhythm", "L4", "visual", 2, "snapshot", "rhythm",
       "Gaps between consecutive siblings of one list are not equal.", version=2),
    # -- names and structure (tables: data/tables/elements.json, data/standards.json) --
    _r("a11y.icon-button-name", "L1", "accessibility", 1, "source", "accessible-name",
       "A button with no text and no accessible name.", version=2),
    _r("a11y.control-name", "L1", "accessibility", 1, "source", "accessible-name",
       "A link or widget with no accessible name."),
    _r("a11y.img-alt", "L1", "accessibility", 0, "source", "accessible-name", "An image without an alt attribute.", version=2),
    _r("a11y.iframe-title", "L1", "accessibility", 0, "source", "accessible-name", "A frame without a title."),
    _r("a11y.svg-name", "L1", "accessibility", 0, "source", "accessible-name", "An SVG image without a name."),
    _r("a11y.media-captions", "L1", "accessibility", 0, "source", "accessible-name", "A video without captions.", severity="info"),
    _r("a11y.name-required", "L1", "accessibility", 1, "source", "accessible-name", "A role that requires a name has none."),
    _r("a11y.html-lang", "L1", "accessibility", 0, "source", "structure", "The page has no language."),
    _r("a11y.table-headers", "L3", "accessibility", 0, "source", "grouping", "A data table without header cells.", severity="info"),
    _r("forms.group-unlabelled", "L3", "accessibility", 0, "source", "grouping", "A field group without a name."),
    _r("a11y.aria-unknown-attr", "L1", "accessibility", 0, "source", "structure", "An aria attribute that does not exist."),
    _r("a11y.aria-unknown-role", "L1", "accessibility", 0, "source", "structure", "A role that does not exist."),
    _r("a11y.aria-attr-not-allowed", "L1", "accessibility", 1, "source", "structure", "An ARIA attribute the role does not support."),
    _r("a11y.aria-invalid-value", "L1", "accessibility", 0, "source", "structure", "An ARIA attribute with a value outside its type."),
    _r("a11y.aria-required-attr", "L1", "accessibility", 1, "source", "structure", "A role without its required state."),
    _r("a11y.aria-required-context", "L1", "accessibility", 1, "source", "structure", "A role outside its required container."),
    _r("a11y.aria-required-owned", "L1", "accessibility", 1, "source", "structure", "A container role without its required children."),
    _r("a11y.aria-role-not-allowed", "L1", "accessibility", 0, "source", "structure", "A role the HTML element may not take."),
    _r("a11y.nested-interactive", "L1", "accessibility", 1, "source", "structure", "An interactive element inside another one."),
    _r("a11y.aria-hidden-focusable", "L1", "accessibility", 1, "source", "keyboard", "A focusable element hidden from assistive technology."),
    _r("html.content-model", "L1", "technical", 1, "source", "structure", "Markup the HTML parser rewrites or forbids."),
    _r("a11y.duplicate-id", "L1", "accessibility", 0, "source", "structure", "Two elements with one id."),
    # -- keyboard, focus, native behaviour --
    _r("a11y.click-non-interactive", "L5", "accessibility", 1, "source", "keyboard",
       "onClick on a non-interactive element without role/tabIndex/keyboard handler.", version=2),
    _r("a11y.focus-ring-removed", "L5", "accessibility", 0, "source", "focus",
       "outline-none without any replacement focus style.", version=2),
    _r("a11y.positive-tabindex", "L5", "accessibility", 0, "source", "keyboard", "A positive tabindex."),
    _r("interaction.keyboard-pattern", "L5", "interaction", 1, "source", "keyboard",
       "A custom widget without the keys its ARIA pattern expects."),
    _r("interaction.delete-without-backspace", "L5", "interaction", 1, "source", "keyboard",
       "Delete is handled but Backspace is not (Mac keyboards send Backspace)."),
    _r("interaction.global-key-steals-input", "L5", "interaction", 1, "source", "keyboard",
       "A window-level key handler acts while the user types in a field."),
    _r("interaction.shortcut-modifiers", "L5", "interaction", 1, "source", "keyboard",
       "A letter shortcut ignores modifier keys and swallows browser shortcuts."),
    _r("interaction.accesskey", "L5", "interaction", 0, "source", "keyboard", "An accesskey attribute.", severity="info"),
    _r("interaction.autofocus", "L5", "interaction", 0, "source", "focus", "autofocus outside a dialog.", severity="info"),
    _r("interaction.hover-only", "L5", "interaction", 1, "source", "states", "Controls revealed only by the pointer."),
    _r("interaction.link-as-button", "L5", "interaction", 1, "source", "native-behaviour", "A link used as a button."),
    _r("interaction.implicit-submit", "L5", "interaction", 1, "source", "native-behaviour", "A button that submits its form by accident."),
    _r("interaction.new-window-rel", "L5", "interaction", 0, "source", "native-behaviour", "target=_blank without rel.", severity="info"),
    _r("interaction.paste-blocked", "L5", "interaction", 0, "source", "native-behaviour", "Paste is blocked."),
    _r("interaction.context-menu-blocked", "L5", "interaction", 0, "source", "native-behaviour", "The context menu is suppressed.", severity="info"),
    _r("forms.autocomplete-off", "L5", "interaction", 0, "source", "native-behaviour", "Autocomplete disabled where it helps."),
    _r("forms.input-type", "L3", "information", 1, "source", "labelling", "A field whose type or autocomplete does not say what it asks for.", severity="info"),
    _r("a11y.zoom-disabled", "L1", "accessibility", 0, "source", "native-behaviour", "Zoom disabled."),
    _r("interaction.meta-refresh", "L5", "interaction", 0, "source", "native-behaviour", "Meta refresh."),
    _r("interaction.autoplay-sound", "L5", "interaction", 0, "source", "native-behaviour", "Autoplay with sound."),
    _r("interaction.moving-text", "L5", "interaction", 0, "source", "motion", "Moving or blinking text."),
    _r("motion.reduced-motion", "L5", "interaction", 0, "source", "motion", "Large animation without a reduced-motion variant.", severity="info"),
    # -- states, feedback, recovery --
    _r("interaction.state-coverage", "L5", "interaction", 1, "source", "states", "A custom control misses a visual state.", severity="info"),
    _r("interaction.list-empty-state", "L5", "interaction", 1, "source", "states", "A rendered list without an empty state."),
    _r("interaction.async-no-pending", "L5", "interaction", 1, "source", "feedback", "An async action with no pending state."),
    _r("feedback.swallowed-error", "L5", "interaction", 1, "source", "feedback", "A failure caught and shown to nobody."),
    _r("feedback.error-not-announced", "L5", "interaction", 1, "source", "feedback", "An error message that is not announced."),
    _r("a11y.error-not-associated", "L5", "accessibility", 1, "source", "error-recovery", "A field error not tied to its field.",
       severity="info", version=2),
    _r("error.no-next-step", "L5", "interaction", 1, "source", "error-recovery", "An error with no way forward.", severity="info"),
    _r("interaction.destructive-unconfirmed", "L5", "interaction", 1, "source", "error-recovery",
       "A destructive action with neither confirmation nor undo.", severity="info"),
    _r("a11y.ambiguous-action-name", "L5", "accessibility", 2, "source", "accessible-name",
       "The same action name repeats on every entry, so it says nothing about which one."),
    # -- design system --
    _r("ds.raw-color", "L2", "design-system", 0, "source", "design-tokens",
       "A raw colour literal where a semantic token exists.", version=2),
    _r("ds.palette-color", "L2", "design-system", 0, "source", "design-tokens",
       "A palette colour in a project that has semantic tokens (dark theme breaks)."),
    _r("ds.arbitrary-value", "L2", "design-system", 0, "source", "design-tokens",
       "An arbitrary spacing, size or radius outside the scale.", severity="info"),
    _r("ds.z-index", "L2", "design-system", 0, "source", "design-tokens", "A magic z-index."),
    _r("ds.component-reuse", "L2", "design-system", 1, "source", "component-reuse",
       "A raw element where the design system has a component.", severity="info"),
    _r("ds.native-title", "L2", "design-system", 0, "source", "component-reuse",
       "A native title tooltip where the design system has a hint component."),
    # -- layout from source --
    _r("layout.fixed-width", "L1", "layout", 1, "source", "overflow", "A container with a fixed pixel width.", severity="info"),
    _r("layout.width-token-pinned", "L1", "layout", 1, "source", "overflow",
       "A named container width pins controls that should follow the panel."),
    _r("layout.overscroll-uncontained", "L5", "interaction", 1, "source", "native-behaviour",
       "A full-height pan surface lets a horizontal swipe navigate the browser."),
    _r("layout.flex-text-overflow", "L1", "layout", 2, "source", "overflow",
       "Long runtime text in a flex row that can push its siblings out.", severity="info"),
    _r("layout.truncate-hidden", "L1", "layout", 1, "source", "overflow",
       "Truncated runtime text with no way to read the rest.", severity="info"),
    # -- cognitive --
    _r("cognitive.primary-actions", "L6", "cognitive", 2, "source", "cognitive-load", "Several primary actions compete."),
    _r("cognitive.too-many-choices", "L6", "cognitive", 1, "source", "cognitive-load", "Too many options in one group.", severity="info"),
    _r("cognitive.long-form", "L6", "cognitive", 2, "source", "cognitive-load", "A long form without sections.", severity="info"),
    _r("cognitive.icon-row", "L6", "cognitive", 2, "source", "cognitive-load", "A row of many icon-only actions.", severity="info"),
    # -- wording --
    _r("copy.generic-error", "L3", "copy", 0, "source", "error-recovery",
       "A generic error message that names neither the object nor the cause.", version=2),
    _r("copy.generic-link", "L6", "copy", 0, "source", "wording", "Link or button text that says nothing on its own.", severity="info"),
    _r("copy.vague-action", "L6", "copy", 0, "source", "wording", "OK/Submit/Yes instead of the action.", severity="info"),
    _r("copy.filler", "L6", "copy", 0, "source", "wording", "Placeholder text left in the UI."),
    _r("copy.ellipsis", "L6", "copy", 0, "source", "wording", "Three dots instead of the ellipsis character.", severity="info"),
    _r("copy.all-caps", "L6", "copy", 0, "source", "wording", "Text typed in capitals (screen readers may spell it).", severity="info"),
    _r("copy.plural", "L6", "copy", 1, "source", "wording", "A count with a fixed plural noun (\"1 files\").", severity="info"),
    _r("copy.platform-modifier", "L5", "copy", 1, "source", "native-behaviour",
       "A modifier key named for one operating system only."),
    # -- product --
    _r("product.internal-value", "L7", "product", 0, "source", "user-language", "undefined/null/NaN written into the UI."),
    _r("product.raw-error-shown", "L7", "product", 1, "source", "user-language",
       "A raw exception message shown to users.", severity="info"),
    _r("product.raw-data-shown", "L7", "product", 1, "source", "user-language", "Serialised data shown to users."),
    _r("product.raw-units", "L7", "product", 1, "source", "user-language", "Machine units (bytes, ms) shown unformatted.", severity="info"),
    # -- cross-file: needs project facts (checks_project) --
    _r("feedback.host-not-mounted", "L5", "interaction", 2, "source", "feedback",
       "A feedback call in a surface that never mounts its host."),
    _r("theme.host-not-synced", "L2", "design-system", 2, "source", "design-tokens",
       "A webview with a dark theme that nothing switches from the host."),
    _r("navigation.dead-route", "L5", "interaction", 2, "source", "native-behaviour", "A link no route declares."),
    _r("layout.grow-without-flex-parent", "L1", "layout", 2, "source", "alignment",
       "A root that asks to grow inside a parent that is not a flex container.", severity="info"),
    _r("keyboard.host-binding-steals-typing", "L5", "interaction", 2, "source", "keyboard",
       "A host keybinding on an editing key that fires while the user types in a webview."),
    _r("layout.state-fill-mismatch", "L1", "layout", 1, "source", "states",
       "One state of a view fills its box and another, sized with h-full inside, does not."),
    # -- running screen (checks_runtime): captured geometry, pixels, focus, console --
    _r("runtime.clipped-content", "L1", "technical", 2, "snapshot", "overflow",
       "Text or a control is cut by an ancestor's hidden overflow, without an ellipsis."),
    _r("runtime.overlap", "L1", "technical", 2, "snapshot", "overflow", "Content of two elements covers each other."),
    _r("runtime.escapes-frame", "L1", "technical", 2, "snapshot", "overflow", "Content is wider than its panel."),
    _r("runtime.word-broken", "L1", "layout", 2, "snapshot", "overflow",
       "A short word is split across two lines because its box is narrower than the word."),
    _r("runtime.focus-invisible", "L5", "interaction", 2, "probe", "focus", "Keyboard focus changes nothing visible."),
    _r("runtime.layout-shift", "L5", "interaction", 2, "probe", "states", "Hover or focus moves other elements."),
    _r("runtime.console-error", "L1", "technical", 2, "probe", "states", "The component throws while used."),
    _r("runtime.name-missing", "L1", "accessibility", 2, "snapshot", "accessible-name",
       "A focusable control has no name in the browser's accessibility tree."),
    _r("runtime.dark-theme-surface", "L2", "design-system", 2, "compare", "design-tokens",
       "A large surface stays light in the dark theme."),
    _r("runtime.graphic-contrast", "L1", "accessibility", 2, "snapshot", "contrast",
       "An icon or drawing the user must see has less than 3:1 contrast (WCAG 1.4.11)."),
    _r("runtime.control-outlier", "L2", "design-system", 2, "snapshot", "consistency",
       "One control differs in height or text size from its siblings."),
    _r("runtime.dark-theme-ignored", "L2", "design-system", 2, "probe", "design-tokens",
       "A dark host leaves the page in its light styles because .dark is never set."),
    _r("worse.consistency", "L2", "design-system", 2, "compare", "consistency", "A control now stands out among siblings."),
    # -- worse than the previous version of the same screen --
    _r("worse.clipped", "L1", "technical", 2, "compare", "overflow", "Content is cut, escapes or breaks where it did not."),
    _r("worse.overlap", "L1", "technical", 2, "compare", "overflow", "Content now covers other content."),
    _r("worse.contrast", "L1", "accessibility", 2, "compare", "contrast", "Text contrast fell below AA."),
    _r("worse.focus", "L5", "interaction", 2, "compare", "focus", "Focus became invisible or a control left the Tab order."),
    _r("worse.layout-shift", "L5", "interaction", 2, "compare", "states", "Hover or focus now moves other elements."),
    _r("worse.console", "L1", "technical", 2, "compare", "states", "A new exception."),
    _r("worse.name", "L1", "accessibility", 2, "compare", "accessible-name", "A control lost its accessible name."),
    _r("worse.dark-theme", "L2", "design-system", 2, "compare", "design-tokens", "A surface stopped following the theme."),
    _r("worse.target-size", "L1", "accessibility", 2, "compare", "target-size", "A target became too small."),
    _r("worse.content-lost", "L5", "interaction", 2, "compare", "states", "Something shown before is gone."),
    _r("worse.density", "L3", "information", 2, "compare", "density", "The same content takes much more height."),
    _r("worse.hierarchy", "L3", "information", 2, "compare", "hierarchy", "More text styles compete on the screen."),
    _r("worse.alignment", "L4", "visual", 2, "compare", "alignment", "Controls that lined up no longer do."),
    _r("worse.fill", "L3", "layout", 2, "compare", "alignment", "The content uses much less of the panel width."),
    _r("worse.raw-value", "L2", "design-system", 2, "compare", "design-tokens",
       "A value named by a design token is now shown as its raw value."),
)}


@dataclass(frozen=True)
class Thresholds:
    # layout.vertical-economy
    vert_per_viewport_max: float = 12.0   # entries that fit in one viewport
    vert_pitch_min: float = 56.0          # px between consecutive entries
    vert_regress_ratio: float = 0.6       # after/before entries-per-viewport
    vert_regress_per_vp_max: float = 20.0
    # information.density / progressive-disclosure (entries with >=2 secondary lines)
    secondary_lines_min: int = 2
    meta_height_share_min: float = 0.6
    # information.hierarchy
    middle_tier_lo: float = 0.45
    middle_tier_hi: float = 0.9
    middle_tier_min: int = 4
    attention_lo: float = 0.3   # a field at >=30% of the primary prominence still draws the eye
    attention_min: int = 5      # more than this many competing fields = no clear primary
    # information.redundancy
    constants_min: int = 3
    constants_fraction_min: float = 0.4
    # visual.complexity
    chrome_per_text_min: float = 0.6
    chrome_items_min: int = 4
    nested_boxes_min: int = 3
    # entry class gate
    entries_min: int = 3
    # a11y
    target_min_px: float = 24.0
    contrast_aa: float = 4.5
    contrast_large: float = 3.0
    # information.proximity: other label must be closer than own label by this many px
    proximity_margin_px: float = 4.0
    proximity_min_own_px: float = 6.0
    # ds.sibling-inconsistency
    sibling_pad_tolerance_px: float = 1.0
    # visual.rhythm
    rhythm_tolerance_px: float = 1.5
    # cognitive
    choices_max: int = 7
    form_fields_max: int = 7
    icon_row_max: int = 5

    def digest(self) -> str:
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()[:16]


@lru_cache(maxsize=1)
def data_digest() -> str:
    h = hashlib.sha256()
    for path in sorted(DATA_DIR.rglob("*.json")):
        h.update(path.name.encode())
        h.update(path.read_bytes())
    return h.hexdigest()[:16]


@lru_cache(maxsize=1)
def ruleset_digest() -> str:
    """Identity of the rule table and its data: ids and versions (logic changes bump a version)."""
    blob = json.dumps([sorted((r.id, r.version) for r in RULES.values()), data_digest()])
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


@dataclass(frozen=True)
class UxFinding:
    rule: str
    message: str
    path: str  # snapshot id or source file
    line: int = 0
    node: Optional[int] = None
    severity: str = "warn"
    confidence: float = 0.8
    evidence: Mapping[str, Any] = field(default_factory=dict)
    fix: str = ""
    col: int = 0
    end_line: int = 0
    edits: Tuple[Mapping[str, Any], ...] = ()  # safe autofix: {"line", "end_line", "find", "replace"}

    @property
    def level(self) -> str:
        r = RULES.get(self.rule)
        return r.level if r else "L?"

    @property
    def subsystem(self) -> str:
        r = RULES.get(self.rule)
        return r.subsystem if r else self.rule.split(".")[0]

    @property
    def principle(self) -> str:
        r = RULES.get(self.rule)
        return r.principle if r else ""

    def to_dict(self) -> Dict[str, Any]:
        out = {
            "rule": self.rule, "level": self.level, "subsystem": self.subsystem, "principle": self.principle,
            "severity": self.severity, "message": self.message, "path": self.path, "line": self.line,
            "node": self.node, "confidence": self.confidence, "evidence": dict(self.evidence), "fix": self.fix,
        }
        if self.col:
            out["col"] = self.col
        if self.end_line:
            out["end_line"] = self.end_line
        if self.edits:
            out["edits"] = [dict(e) for e in self.edits]
        return out

    @staticmethod
    def from_dict(raw: Mapping[str, Any]) -> "UxFinding":
        return UxFinding(
            rule=raw["rule"], message=raw["message"], path=raw["path"], line=int(raw.get("line", 0)),
            node=raw.get("node"), severity=raw.get("severity", "warn"),
            confidence=float(raw.get("confidence", 0.8)), evidence=dict(raw.get("evidence") or {}),
            fix=raw.get("fix", ""), col=int(raw.get("col", 0)), end_line=int(raw.get("end_line", 0)),
            edits=tuple(raw.get("edits") or ()),
        )
