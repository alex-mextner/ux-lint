"""TSX/JSX + Tailwind -> UI graph with an estimated layout, plus the code facts a UI rule needs.

WHAT THIS FILE IS
    ``parse`` turns one module into one ``Snapshot``: components defined in the file are inlined where
    used, ``.map`` items are materialised (8, or 6 when nested) so list rules see a list, the second
    arm of a ternary and early-return states are kept hidden for element checks, design-system and
    library components become their native kind, unknown components become transparent wrappers.
    Non-markup facts are emitted as zero-box nodes: ``x-message`` (toast/error strings), ``x-classes``
    (class strings in code, e.g. cva), ``x-keys`` (keyboard handlers), ``x-catch`` (swallowed errors).

HOW IT'S REACHED
    ``adapters.adapter_for`` for ``.tsx/.jsx/.ts/.js``; ``engine_graph`` runs the rules on the result.

INVARIANTS
    * Nothing is executed; a runtime value becomes a placeholder ``‹name›`` in ``text`` and is left out
      of ``lit``, so copy rules judge only written words.
    * A component is "exact" (native-like) only when the file or the profile says what it is; a guess
      by name is flagged ``custom`` and rules that report something *missing* skip it.
    * The graph is deterministic for the same bytes and profile.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Set, Tuple

from .. import tsx
from ..profile import Profile
from ..snapshot import Snapshot
from ..tailwind import resolve
from .common import El, build_snapshot
from .lists import Lists, receiver
from .spans import categorical, deliberate_ignore, host_styles, inside, source_templates

name = "jsx"
version = 2

MAX_ELEMENTS = 4000
_IMPORT = re.compile(r"^import\s+(?:type\s+)?([^'\";]*?)\s*(?:from\s+)?['\"]([^'\"]+)['\"]", re.M | re.S)
_ICON_LIB = re.compile(r"lucide|@tabler/icons|react-icons|@heroicons|react-icons|@phosphor-icons|@radix-ui/react-icons")
_UI_LIB = re.compile(r"(^|/)(components/ui|ui-kit|design-system)(/|$)|^@radix-ui/|^react-aria|^@headlessui|^@mui/|^@chakra-ui|"
                     r"^antd|^next/(image|link)$|^react-router|^@/components/ui|^\./ui/|^\.\./ui/")
_LITERAL_ARRAY = re.compile(r"(?:const|let)\s+([A-Za-z_$][\w$]*)\s*(?::[^=\n]+)?=\s*\[\s*[\n{'\"\d]")
_MAP_CALL = re.compile(r"\??\.(?:map|flatMap)\s*\(")
_ASYNC_FN = re.compile(r"async\s+function\s+([A-Za-z_$][\w$]*)|const\s+([A-Za-z_$][\w$]*)\s*=\s*(?:useCallback\(\s*)?async")
_PLATFORM_CHECK = re.compile(r"isMac|navigator\.(?:platform|userAgent)|userAgentData|getModifier|modKey|platform\s*===\s*['\"]darwin")
_KINDS: Tuple[Tuple[str, str], ...] = (
    ("icon", r"^(Icon[A-Z0-9]\w*|\w*Icon|Lucide\w+)$"),
    ("wrapper", r"^(\w*Provider|\w*Portal|Slot|(Dropdown|Context)Menu|Popover|Tooltip|HintTooltip|\w*Tooltip(Trigger)?|Dialog|AlertDialog|Sheet|Drawer|Collapsible|Accordion|Select|Tabs|Form|\w+Trigger|Suspense|ErrorBoundary|AnimatePresence)$"),
    ("tooltip-content", r"^(TooltipContent|HintContent)$"),
    ("button", r"^(Button|IconButton|[A-Z]\w*Button|[A-Z]\w*Btn)$"),
    ("textarea", r"^(Textarea|TextArea)$"),
    ("textbox", r"^(Input|TextInput|TextField|SearchInput|NumberInput|[A-Z]\w*Input)$"),
    ("checkbox", r"^Checkbox$"),
    ("switch", r"^(Switch|Toggle)$"),
    ("combobox", r"^(SelectTrigger|Combobox|[A-Z]\w*Combobox)$"),
    ("radiogroup", r"^RadioGroup$"),
    ("radio", r"^(RadioGroupItem|Radio)$"),
    ("slider", r"^Slider$"),
    ("dialog", r"^(Dialog|AlertDialog|Sheet|Drawer|Modal)Content$|^Modal$"),
    ("heading", r"^(Dialog|AlertDialog|Sheet|Drawer|Card)Title$"),
    ("tablist", r"^TabsList$"),
    ("tab", r"^TabsTrigger$"),
    ("menuitem", r"^(DropdownMenuItem|ContextMenuItem|MenuItem|MenubarItem)$"),
    ("option", r"^(SelectItem|CommandItem)$"),
    ("label", r"^(Label|FormLabel)$"),
    ("link", r"^(Link|NavLink)$"),
    ("separator", r"^Separator$"),
    ("progress", r"^(Spinner|Loader2?|Loading|\w+Spinner|\w+Loader|Skeleton)$"),
    ("badge", r"^(Badge|Chip|Tag)$"),
    ("card", r"^(Card|CardContent|CardHeader|CardFooter)$"),
    ("image", r"^(Image|Img)$"),
)
_KIND_RES = [(kind, re.compile(pattern)) for kind, pattern in _KINDS]
_KIND_TAG = {"button": "button", "textarea": "textarea", "textbox": "input", "checkbox": "input", "switch": "button",
             "combobox": "button", "radiogroup": "div", "radio": "input", "slider": "input", "dialog": "div",
             "heading": "h2", "tablist": "div", "tab": "button", "menuitem": "div", "option": "div", "label": "label",
             "link": "a", "separator": "hr", "progress": "svg", "badge": "div", "card": "div", "image": "img",
             "icon": "svg"}
_KIND_ROLE = {"switch": "switch", "combobox": "combobox", "radiogroup": "radiogroup", "dialog": "dialog",
              "tablist": "tablist", "tab": "tab", "menuitem": "menuitem", "option": "option"}
_KIND_TYPE = {"checkbox": "checkbox", "radio": "radio", "slider": "range"}
# base classes of the shadcn-like defaults, used only for the layout estimate
_DEFAULT_CLASSES = {
    "button": "inline-flex items-center justify-center rounded-md text-sm font-medium h-10 px-4",
    "textbox": "flex h-10 w-full rounded-md border px-3 py-2 text-sm",
    "textarea": "flex min-h-[80px] w-full rounded-md border px-3 py-2 text-sm",
    "checkbox": "h-4 w-4 shrink-0 rounded-sm border", "radio": "h-4 w-4 shrink-0 rounded-full border",
    "switch": "inline-flex h-6 w-11 shrink-0 rounded-full border-2",
    "combobox": "flex h-10 w-full items-center justify-between rounded-md border px-3 py-2 text-sm",
    "badge": "inline-flex items-center rounded-full border px-2.5 py-0.5 text-xs font-semibold",
    "card": "rounded-lg border shadow-sm", "label": "text-sm font-medium",
    "dialog": "grid w-full max-w-lg gap-4 border p-6", "separator": "h-px w-full", "tablist": "inline-flex h-10 items-center",
    "tab": "inline-flex items-center px-3 py-1.5 text-sm", "menuitem": "flex items-center px-2 py-1.5 text-sm",
    "option": "flex items-center px-2 py-1.5 text-sm",
}
_SIZE_CLASSES = {"sm": "h-9 px-3", "lg": "h-11 px-8", "icon": "h-10 w-10 px-0", "xs": "h-7 px-2 text-xs"}
_NAMES = {"classname": "class", "htmlfor": "for", "tabindex": "tabindex", "autofocus": "autofocus",
          "autocomplete": "autocomplete", "readonly": "readonly", "maxlength": "maxlength", "inputmode": "inputmode",
          "spellcheck": "spellcheck", "crossorigin": "crossorigin", "autoplay": "autoplay", "playsinline": "playsinline",
          "defaultvalue": "value", "defaultchecked": "checked", "accesskey": "accesskey", "rowspan": "rowspan",
          "colspan": "colspan", "enterkeyhint": "enterkeyhint", "novalidate": "novalidate", "httpequiv": "http-equiv"}
_MESSAGE = re.compile(
    r"(?<![\w.])((?:toast(?:\.(?:error|warning|success|info|message))?|setError|setErrorMessage|showError|notifyError|"
    r"showErrorMessage|showWarningMessage|showInformationMessage|alert|confirm|window\.alert|window\.confirm|"
    r"vscode\.window\.show(?:Error|Warning|Information)Message))\(\s*(['\"`])((?:\\.|(?!\2).){1,300})\2", re.S)
_TOAST_OBJ = re.compile(r"\btoast\(\s*\{[^{}]{0,200}?\b(title|description)\s*:\s*(['\"`])((?:\\.|(?!\2).){1,200})\2", re.S)
_CLASSY = re.compile(r"(['\"`])((?:[^'\"`\\\n]|\\.){3,400})\1")
_FORWARDED = re.compile(r"\bclassName\b\s*[,)}]")
_COLORISH = re.compile(r"(?<![\w-])(?:bg|text|border|ring|fill|stroke|from|via|to|outline|shadow|decoration|accent|caret|divide)-"
                       r"(?:\[(?:#|rgb|hsl|oklch)|(?:white|black|(?:slate|gray|zinc|neutral|stone|red|orange|amber|yellow|lime|green|"
                       r"emerald|teal|cyan|sky|blue|indigo|violet|purple|fuchsia|pink|rose)-\d{2,3})(?![\w-]))")
_SWALLOW = re.compile(r"catch\s*(?:\(\s*[\w$]*(?:\s*:\s*\w+)?\s*\))?\s*\{\s*(?://[^\n]*\n\s*|/\*.*?\*/\s*)*"
                      r"((?:console\.\w+\([^{}]*?\);?\s*)*)\}|\.catch\(\s*(\(\s*[\w$]*\s*\)\s*=>\s*\{\s*(?:console\.\w+\([^{}]*?\);?\s*)*\}|console\.\w+)\s*\)", re.S)
_KEY_CMP = re.compile(r"\b(?:e|ev|evt|event)\.(?:key|code)\s*(?:===?|!==?)\s*['\"]([\w ]+|.)['\"]|case\s+['\"]([A-Z]\w+|.)['\"]\s*:")
_KEY_LIST = re.compile(r"\[\s*((?:['\"][\w]+['\"]\s*,\s*)+['\"][\w]+['\"])\s*\]\.includes\(\s*(?:e|ev|evt|event)\.(?:key|code)")
_HOOKS = re.compile(r"addEventListener\(\s*['\"]key(?:down|up|press)['\"]\s*,\s*([A-Za-z_$][\w$]*)?")
_GUARD_INPUT = re.compile(r"isContentEditable|\bINPUT\b|\bTEXTAREA\b|HTMLInputElement|HTMLTextAreaElement|isTyping|isEditable|"
                          r"isInputFocused|\.closest\(\s*['\"][^'\"]*(?:input|textarea)|isTextInput|tagName")
# Modifier keys read directly or through a helper (isMod, isModifierPressed, cmdOrCtrl).
_MODIFIER_CHECK = re.compile(r"metaKey|ctrlKey|altKey|getModifierState|\bisMod\b|\bisModifier\w*|\bhasModifier\w*|\bmodKey\b|"
                             r"\bisCmd\w*|\bisCtrl\w*|cmdOrCtrl")


def accepts(path: str, head: bytes) -> bool:
    return path.lower().endswith((".tsx", ".jsx", ".ts", ".js", ".mjs"))


def imports(text: str) -> Dict[str, str]:
    """Local name -> module for every import of the file."""
    out: Dict[str, str] = {}
    for m in _IMPORT.finditer(text):
        clause, module = m.group(1), m.group(2)
        for part in re.split(r"[{},]", clause):
            part = part.strip().removeprefix("type ").strip()
            if not part or part == "*":
                continue
            local = part.split(" as ")[-1].strip()
            if local.startswith("* as"):
                local = local[4:].strip()
            out[local] = module
    return out


# -- attribute values ---------------------------------------------------------------------------------


def _strings(expr: str) -> List[Tuple[str, bool]]:
    """String literals of a class expression with whether a condition guards them."""
    out: List[Tuple[str, bool]] = []
    i, n, depth, arg_start = 0, len(expr), 0, 0
    while i < n:
        c = expr[i]
        if c in "([{":
            depth += 1
            if depth == 1:
                arg_start = i + 1
        elif c in ")]}":
            depth -= 1
        elif c == "," and depth <= 1:
            arg_start = i + 1
        elif c in "\"'":
            j = expr.find(c, i + 1)
            if j < 0:
                break
            before = expr[arg_start:i]
            out.append((expr[i + 1:j], "&&" in before or "?" in before or ":" in before and depth > 1))
            i = j
        elif c == "`":
            j = i + 1
            static: List[str] = []
            buf = ""
            while j < n and expr[j] != "`":
                if expr.startswith("${", j):
                    level, k = 1, j + 2
                    while k < n and level:
                        level += {"{": 1, "}": -1}.get(expr[k], 0)
                        k += 1
                    out.extend((s, True) for s, _ in _strings(expr[j + 2:k - 1]))
                    static.append(buf)
                    buf = ""
                    j = k
                    continue
                buf += expr[j]
                j += 1
            static.append(buf)
            out.append((" ".join(static), False))
            i = j
        i += 1
    return out


def class_names(attr: tsx.Attr) -> Tuple[str, str]:
    """(classes always applied, classes applied under a condition)."""
    if attr.value is not None and attr.expr is None:
        return attr.value, ""
    if attr.value is not None:
        return attr.value, ""
    found = _strings(attr.expr or "")
    base = " ".join(s for s, cond in found if not cond)
    cond = " ".join(s for s, guarded in found if guarded)
    return base, cond


def style_object(expr: str) -> Dict[str, Any]:
    """The literal declarations of ``style={{…}}`` as layout keys."""
    out: Dict[str, Any] = {}
    raw: Dict[str, str] = {}
    for m in re.finditer(r"(?<![\w-])([A-Za-z]\w*)\s*:\s*(?:'([^']*)'|\"([^\"]*)\"|`([^`$]*)`|(-?\d+(?:\.\d+)?))", expr):
        value = next(g for g in m.groups()[1:] if g is not None)
        raw[m.group(1)] = value

    def px(value: str) -> Optional[float]:
        mm = re.match(r"^(-?\d+(?:\.\d+)?)(px|rem|em)?$", value.strip())
        return None if not mm else float(mm.group(1)) * (16.0 if mm.group(2) in ("rem", "em") else 1.0)

    simple = {"width": "w", "height": "h", "minWidth": "minw", "minHeight": "minh", "maxWidth": "maxw",
              "maxHeight": "maxh", "fontSize": "fs", "marginTop": "mt", "marginBottom": "mb", "marginLeft": "ml",
              "marginRight": "mr", "paddingTop": "pt", "paddingBottom": "pb", "paddingLeft": "pl", "paddingRight": "pr",
              "borderRadius": "br"}
    for key, value in raw.items():
        if key in simple:
            number = px(value)
            if number is not None:
                out[simple[key]] = number
        elif key in ("color", "background", "backgroundColor"):
            out["col" if key == "color" else "bg"] = value
        elif key == "padding" or key == "margin":
            parts = [px(p) for p in value.split()]
            if parts and all(p is not None for p in parts):
                t = parts[0]
                r = parts[1] if len(parts) > 1 else t
                b = parts[2] if len(parts) > 2 else t
                l_ = parts[3] if len(parts) > 3 else r
                pre = key[0]
                out.update({f"{pre}t": t, f"{pre}r": r, f"{pre}b": b, f"{pre}l": l_})
        elif key == "gap":
            number = px(value)
            if number is not None:
                out["gx"] = out["gy"] = number
        elif key == "display":
            out["display"] = value
        elif key == "flexDirection":
            out["dir"] = "column" if value.startswith("column") else "row"
        elif key == "position":
            out["pos"] = value
        elif key == "zIndex":
            out["z"] = value
        elif key == "fontWeight" and value.isdigit():
            out["fw"] = int(value)
    return out


_TYPICAL = ((r"name|title|label|caption", 14), (r"desc|message|text|content|summary|body|reason", 40),
            (r"email", 22), (r"url|path|file|href", 30), (r"date|time|At$|_at$|updated|created", 12),
            (r"count|num|total|length|size|index|qty", 3), (r"value|amount|price", 10), (r"id|key|code", 8))


def _label_of(expr: str) -> str:
    m = re.match(r"^\s*(?:await\s+)?([A-Za-z_$][\w$]*(?:\??\.[A-Za-z_$][\w$]*)*)", expr)
    return m.group(1).split(".")[-1] if m else "value"


def placeholder(expr: str, copy: int) -> str:
    label = _label_of(expr)
    length = next((n for pattern, n in _TYPICAL if re.search(pattern, label, re.I)), 10)
    body = f"{label}·{copy}" if copy else label
    pad = max(0, length - len(body))
    return f"‹{body}{'x' * pad}›"


def expr_text(src: str, copy: int, props: Optional[Dict[str, str]] = None,
              tables: Optional[Dict[str, List[str]]] = None) -> Tuple[str, str]:
    """(estimated visible text, literal words) of a ``{…}`` child that renders no element.

    A literal prop passed by the call site (``label="Light"``) and a lookup into a module constant of
    strings (``LABELS[kind]``) are real words; everything else becomes a ``‹name›`` placeholder.
    """
    s = src.strip()
    if props:
        key = s[6:] if s.startswith("props.") else s
        if key in props:
            return props[key], props[key]
    if tables:
        lookup = re.match(r"^([A-Z_][A-Z0-9_]*)\[[^\]]+\]$", s)
        if lookup and lookup.group(1) in tables:
            values = tables[lookup.group(1)]
            value = values[copy % len(values)]
            return value, value
    lit = tsx.literal_value(s)
    if lit is not None:
        return ("", "") if s in ("true", "false", "null", "undefined") else (lit, lit)
    m = re.match(r"^[^?]*\?(?![.?])\s*(['\"`])(.*?)\1\s*:\s*(['\"`])(.*?)\3\s*$", s, re.S)
    if m:
        return m.group(2), m.group(2)
    m = re.match(r"^[\w$.?!\s]+&&\s*(['\"`])(.*?)\1\s*$", s, re.S)
    if m:
        return m.group(2), m.group(2)
    if re.match(r"^(?:t|i18n\.t|intl\.formatMessage)\(", s):
        return "‹i18n label›", ""
    if s.startswith("`") and s.endswith("`"):
        inner = s[1:-1]
        literal = re.sub(r"\$\{[^{}]*(?:\{[^{}]*\})?[^{}]*\}", " ", inner).strip()
        shown = re.sub(r"\$\{([^{}]*(?:\{[^{}]*\})?[^{}]*)\}", lambda g: placeholder(g.group(1), copy), inner)
        return shown, literal
    return placeholder(s, copy), ""


def canonical_attr(name_: str) -> str:
    if name_.startswith("on") and len(name_) > 2 and name_[2].isupper():
        return "on:" + name_[2:].lower()
    if name_.startswith(("aria-", "data-")):
        return name_
    low = name_.lower()
    return _NAMES.get(low, low)


_STATE_FALSE = re.compile(r"\[\s*(\w+)\s*,\s*set\w+\s*\]\s*=\s*(?:React\.)?useState(?:<[^()=]*>)?\(\s*"
                          r"(?:false|null|undefined|''|\"\")?\s*\)")
_STATE_TRUE = re.compile(r"\[\s*(\w+)\s*,\s*set\w+\s*\]\s*=\s*(?:React\.)?useState(?:<[^()=]*>)?\(\s*true\s*\)")
_GUARDED = re.compile(r"^\s*(!?)\s*([A-Za-z_$][\w$]*)\s*(&&|\?(?![.?]))")
_CONST_MAP = re.compile(r"^(?:export\s+)?const\s+([A-Z_][A-Z0-9_]*)\s*(?::[^=]+)?=\s*\{([^{}]*)\}", re.M)
_CONST_ENTRY = re.compile(r"([\w'\"-]+)\s*:\s*['\"]([^'\"]*)['\"]")


# -- builder ----------------------------------------------------------------------------------------


class _Builder:
    def __init__(self, module: tsx.Module, profile: Profile, path: str) -> None:
        self.module = module
        self.profile = profile
        self.theme = profile.theme()
        self.dark_theme = profile.theme(dark=True) if profile.colors_dark else None
        self.path = path
        self.imports = imports(module.text)
        self.components: Dict[str, List[tsx.Element]] = {}
        for root in module.roots:
            self.components.setdefault(module.component_at(root.start), []).append(root)
        self.referenced: Set[str] = set()
        for root in module.roots:
            self._referenced(root, module.component_at(root.start))
        self.count = 0
        self.expanded: Set[str] = set()
        self.lists = Lists(module.text)
        self.category = categorical(module.text)
        self.state_false = set(_STATE_FALSE.findall(module.text))
        self.state_true = set(_STATE_TRUE.findall(module.text))
        self.tables = {m.group(1): [v for _, v in _CONST_ENTRY.findall(m.group(2))]
                       for m in _CONST_MAP.finditer(module.text)}
        self.visibility: Dict[int, bool] = {}  # element -> shown on first paint (overrides the ternary arm)

    def _first_paint(self, expr: tsx.Expr) -> None:
        """``{open && <X/>}`` with ``useState(false)`` is not on screen at first paint."""
        m = _GUARDED.match(expr.src)
        if not m:
            return
        negated, var, op = m.group(1) == "!", m.group(2), m.group(3)
        if var in self.state_false:
            truthy = negated
        elif var in self.state_true:
            truthy = not negated
        else:
            return
        for el in expr.elements:
            self.visibility[id(el)] = truthy if op == "&&" else truthy != el.else_branch

    def _referenced(self, el: tsx.Element, owner: str) -> None:
        if el.tag != owner:
            self.referenced.add(el.tag)
        for attr in el.attrs:
            for sub in attr.elements:
                self._referenced(sub, owner)
        for child in el.children:
            if isinstance(child, tsx.Element):
                self._referenced(child, owner)
            elif isinstance(child, tsx.Expr):
                for sub in child.elements:
                    self._referenced(sub, owner)

    @staticmethod
    def _size(el: tsx.Element) -> int:
        total = 1
        for child in el.children:
            if isinstance(child, tsx.Element):
                total += _Builder._size(child)
            elif isinstance(child, tsx.Expr):
                total += sum(_Builder._size(e) for e in child.elements)
        return total

    def main_root(self, comp: str) -> Tuple[Optional[tsx.Element], List[tsx.Element]]:
        roots = self.components.get(comp, [])
        if not roots:
            return None, []
        candidates = [r for r in roots if not r.else_branch] or roots
        best = max(candidates, key=self._size)
        return best, [r for r in roots if r is not best]

    def build(self) -> List[El]:
        out: List[El] = []
        tops = [c for c in self.components if c == "" or c not in self.referenced]
        for comp in tops or list(self.components):
            main, others = self.main_root(comp)
            if main is not None:
                out.extend(self.element(main, _Ctx((comp,))))
            for other in others:
                alt = self.element(other, _Ctx((comp,)))
                for el in alt:
                    el.hidden = True
                    el.flags.append("alt-state")
                out.extend(alt)
        for comp in self.components:  # local components only referenced from hidden or map-less code
            if comp and comp not in self.expanded and comp in self.referenced and comp not in (tops or ()):
                main, _ = self.main_root(comp)
                if main is not None:
                    extra = self.element(main, _Ctx((comp,)))
                    for el in extra:
                        el.hidden = True
                        el.flags.append("alt-state")
                    out.extend(extra)
        return out

    # -- one element ----------------------------------------------------------------------------
    def element(self, el: tsx.Element, ctx: "_Ctx") -> List[El]:
        copies = 1
        if el.repeated and ctx.repeat < 2:
            copies = 8 if ctx.repeat == 0 else 6
        out: List[El] = []
        for k in range(copies):
            if self.count > MAX_ELEMENTS:
                break
            child_ctx = ctx if copies == 1 else ctx.repeated(k + 1)
            out.extend(self._one(el, child_ctx))
        return out

    def _map_source(self, el: tsx.Element) -> Tuple[str, str]:
        """(collection, why it can be empty) of the ``.map`` that renders ``el``."""
        calls = list(_MAP_CALL.finditer(self.module.text, max(0, el.start - 200), el.start))
        if not calls:
            return "", ""
        chain, ops, flags = receiver(self.module.text, calls[-1].start())
        return chain, self.lists.evidence(chain, ops, flags)

    def _children(self, el: tsx.Element, ctx: "_Ctx") -> Tuple[List[El], List[str], List[str], bool]:
        kids: List[El] = []
        texts: List[str] = []
        lits: List[str] = []
        dynamic = False
        for child in el.children:
            if isinstance(child, tsx.Text):
                value = child.value.strip()
                if value:
                    texts.append(value)
                    lits.append(value)
            elif isinstance(child, tsx.Element):
                kids.extend(self.element(child, ctx))
            elif child.elements:
                self._first_paint(child)
                for sub in child.elements:
                    kids.extend(self.element(sub, ctx))
                for m in re.finditer(r"(?:\?|:|&&)\s*(['\"])([^'\"<>]{2,80})\1", self._outside(child)):
                    texts.append(m.group(2))
                    lits.append(m.group(2))
            elif child.src in ("children", "props.children"):
                if ctx.slot is not None:
                    kids.extend(ctx.slot)
                else:
                    dynamic = True
            else:
                shown, literal = expr_text(child.src, ctx.copy, ctx.props, self.tables)
                if shown:
                    texts.append(shown)
                if literal:
                    lits.append(literal)
                if "‹" in shown:
                    dynamic = True
        return kids, texts, lits, dynamic

    def _outside(self, expr: tsx.Expr) -> str:
        """The expression source without the JSX elements inside it."""
        out, pos = [], expr.start + 1
        for el in expr.elements:
            out.append(self.module.text[pos:el.start])
            pos = max(pos, el.end)
        out.append(self.module.text[pos:expr.end - 1])
        return "".join(out)

    def _one(self, el: tsx.Element, ctx: "_Ctx") -> List[El]:
        self.count += 1
        tag = el.tag
        if tag in ("", "Fragment", "React.Fragment") or tag.endswith((".Provider", ".Consumer", ".Fragment")):
            kids, texts, lits, _ = self._children(el, ctx)
            if texts:
                kids.insert(0, El("x-text", text=" ".join(texts), lit=" ".join(lits), loc=self._loc(el)))
            return self._flags(el, kids)
        if tag in self.components and tag not in ctx.stack and len(ctx.stack) < 6:
            main, others = self.main_root(tag)
            if main is not None:
                slot, texts, lits, _ = self._children(el, ctx)
                if texts:
                    slot.insert(0, El("x-text", text=" ".join(texts), lit=" ".join(lits), loc=self._loc(el)))
                props = {a.name: a.value for a in el.attrs
                         if a.value is not None and a.name not in ("className", "key", "...") and a.value not in ("true", "false")}
                inner = self.element(main, ctx.into(tag, slot, props))
                self._forward_class(el, main, inner)
                for item in inner:
                    item.comp = item.comp or tag
                if tag not in self.expanded:
                    self.expanded.add(tag)
                    for other in others:
                        alt = self.element(other, ctx.into(tag, []))
                        for item in alt:
                            item.hidden = True
                            item.flags.append("alt-state")
                        inner.extend(alt)
                return self._flags(el, inner)
        return self._flags(el, [self._leaf(el, ctx)])

    def _forward_class(self, el: tsx.Element, main: tsx.Element, inner: List[El]) -> None:
        """A local component that puts its ``className`` prop on its root gets the caller's classes there."""
        passed = next((a for a in el.attrs if a.name == "className"), None)
        if passed is None or not inner or not _FORWARDED.search(self.module.text[main.start:main.open_end]):
            return
        extra, conditional = class_names(passed)
        target = inner[0]
        if extra:
            target.cls = f"{target.cls} {extra}".strip()
            resolved = resolve(extra, self.theme)
            target.style.update(resolved.style)
            for variant, utils in resolved.states.items():
                target.states[variant] = list(target.states.get(variant, [])) + list(utils)
        if conditional:
            target.states["conditional"] = list(target.states.get("conditional", [])) + conditional.split()

    def _flags(self, el: tsx.Element, items: List[El]) -> List[El]:
        for item in items:
            if el.repeated and "repeated" not in item.flags:
                item.flags.append("repeated")
            if el.conditional and "conditional" not in item.flags:
                item.flags.append("conditional")
            shown = self.visibility.get(id(el))
            if shown is False or (shown is None and el.else_branch):
                item.hidden = True
                flag = "else-branch" if el.else_branch else "collapsed"
                if flag not in item.flags:
                    item.flags.append(flag)
        return items

    def _loc(self, el: tsx.Element) -> Tuple[int, int, int]:
        """(line, column, last line of the opening tag and its own text): a finding points at the tag,
        not at every line of its subtree."""
        line, col = self.module.position(el.start)
        end = el.open_end
        for child in el.children:
            if isinstance(child, tsx.Text) or (isinstance(child, tsx.Expr) and not child.elements):
                end = max(end, child.end)
        return line, col, self.module.position(max(el.start, end - 1))[0]

    def _suppressed(self, offset: int) -> bool:
        """An eslint-disable for jsx-a11y within three lines above: someone already decided."""
        head = self.module.text[max(0, offset - 400):offset].rsplit("\n", 4)[-4:]
        return any("eslint-disable" in line and "jsx-a11y" in line for line in head)

    def _kind(self, tag: str) -> Tuple[str, bool]:
        """(component kind, exact) for a capitalised or dotted tag."""
        base = tag.split(".")[-1]
        spec = self.profile.components.get(tag) or self.profile.components.get(base)
        if spec is not None:
            return ("wrapper" if spec.wrapper else spec.kind), True
        source = self.imports.get(tag.split(".")[0], "")
        if _ICON_LIB.search(source):
            return "icon", True
        for kind, pattern in _KIND_RES:
            if pattern.match(base):
                return kind, bool(_UI_LIB.search(source)) or kind in ("wrapper",)
        return "", False

    def _leaf(self, el: tsx.Element, ctx: "_Ctx") -> El:
        tag = el.tag
        attrs: Dict[str, Any] = {}
        cls_base, cls_cond, style_attr = "", "", {}
        extra: List[El] = []
        flags: List[str] = []
        for attr in el.attrs:
            if attr.name == "...":
                attrs["..."] = attr.expr or "true"
                flags.append("spread")
                continue
            if attr.name in ("className", "class"):
                cls_base, cls_cond = class_names(attr)
                continue
            if attr.name == "style" and attr.expr:
                style_attr = style_object(attr.expr)
                attrs["style"] = attr.expr[:400]
                continue
            key = canonical_attr(attr.name)
            if attr.value is not None:
                attrs[key] = attr.value
            else:
                attrs[key] = "{" + " ".join((attr.expr or "").split())[:200] + "}"
            if attr.elements and attr.name in ("icon", "leftIcon", "rightIcon", "startIcon", "endIcon", "prefix", "suffix", "trigger"):
                for sub in attr.elements:
                    extra.extend(self.element(sub, ctx))
            elif attr.elements and attr.name in ("fallback", "content", "action", "title", "description"):
                for sub in attr.elements:
                    for item in self.element(sub, ctx):
                        item.hidden = True
                        extra.append(item)

        comp = ""
        transparent = False
        native = tag[:1].islower() and "." not in tag
        if tag.startswith(("motion.", "m.")):
            tag, native = tag.split(".", 1)[1], True
        kind, exact = "", True
        classes = cls_base
        if native:
            node_tag = tag.lower()
        else:
            comp = tag
            kind, exact = self._kind(tag)
            if kind in ("wrapper", "") or "aschild" in attrs:
                node_tag = "x-component"
                transparent = True
            else:
                node_tag = _KIND_TAG.get(kind, "div")
                if kind in _KIND_ROLE:
                    attrs.setdefault("role", _KIND_ROLE[kind])
                if kind in _KIND_TYPE:
                    attrs.setdefault("type", _KIND_TYPE[kind])
                spec = self.profile.components.get(tag)
                defaults = spec.classes if spec is not None and spec.classes else _DEFAULT_CLASSES.get(kind, "")
                size = str(attrs.get("size", ""))
                sized = ""
                if kind == "button" and size in _SIZE_CLASSES:
                    sized = _SIZE_CLASSES[size]
                if spec is not None and size in spec.sizes:
                    sized = f"h-[{spec.sizes[size]:g}px]"
                elif spec is not None and spec.height and not sized:
                    sized = f"h-[{spec.height:g}px]"
                classes = f"{defaults} {sized} {cls_base}".strip()
            if not exact:
                flags.append("custom")
        resolved = resolve(classes, self.theme)
        style = dict(resolved.style)
        style.update(style_attr)
        dark: Dict[str, Any] = {}
        if self.dark_theme is not None and classes:
            dark_style = resolve(classes, self.dark_theme).style
            dark = {k: dark_style[k] for k in ("col", "bg") if k in dark_style}
        states = dict(resolved.states)
        if cls_cond:
            states["conditional"] = cls_cond.split()
        if attrs.get("hidden") == "true":
            style["display"] = "none"
        if node_tag == "svg":
            kids: List[El] = []
            texts: List[str] = []
            lits: List[str] = []
            dynamic = False
        else:
            kids, texts, lits, dynamic = self._children(el, ctx)
            exprs = [c.src for c in el.children if isinstance(c, tsx.Expr) and not c.elements and tsx.literal_value(c.src) is None]
            if exprs:
                attrs["expr"] = " ; ".join(exprs)[:300]
        if dynamic:
            flags.append("dynamic")
        if self._suppressed(el.start):
            flags.append("a11y-suppressed")
        if inside(self.category, el.start):
            flags.append("categorical")
        replaced = self._replaced(node_tag, kind, attrs, style)
        item = El(node_tag, attrs=attrs, style=style, dark=dark, text=" ".join(texts), lit=" ".join(lits), cls=cls_base,
                  comp=comp, states=states, flags=flags, loc=self._loc(el), children=extra + kids,
                  transparent=transparent, replaced=replaced)
        if el.repeated:
            source, evidence = self._map_source(el)
            if source:
                item.attrs = {**item.attrs, "map-source": source, **({"map-evidence": evidence} if evidence else {})}
        return item

    def _replaced(self, tag: str, kind: str, attrs: Dict[str, Any], style: Dict[str, Any]) -> Optional[Tuple[float, float]]:
        def number(key: str, default: float) -> float:
            raw = str(attrs.get(key, "")).strip("{}")
            try:
                return float(raw)
            except ValueError:
                return default

        line = float(style.get("fs", self.profile.base_font)) * 1.5
        if tag == "svg":
            size = number("size", 24.0 if kind == "icon" else 16.0)
            return number("width", size), number("height", size)
        if tag == "img":
            return number("width", 40.0), number("height", 40.0)
        if tag == "input":
            if attrs.get("type") in ("checkbox", "radio"):
                return 13.0, 13.0
            if attrs.get("type") == "hidden":
                style["display"] = "none"
                return None
            return 170.0, line + 2.0
        if tag == "textarea":
            return 170.0, line * number("rows", 2.0) + 2.0
        if tag == "select":
            return 120.0, line + 2.0
        return None

    # -- code facts -------------------------------------------------------------------------------
    def facts(self) -> Tuple[List[El], Dict[str, Any]]:
        text = self.module.text
        out: List[El] = []

        def loc(offset: int) -> Tuple[int, int, int]:
            line, col = self.module.position(offset)
            return line, col, line

        def commented(offset: int) -> bool:
            start = text.rfind("\n", 0, offset) + 1
            head = text[start:offset].lstrip()
            return head.startswith(("//", "*", "/*", "{/*"))

        for m in _MESSAGE.finditer(text):
            if commented(m.start()):
                continue
            body = m.group(3)
            literal = re.sub(r"\$\{[^{}]*\}", " ", body) if m.group(2) == "`" else body
            via = m.group(1)
            level = "error" if re.search(r"error|Error", via) else "warning" if re.search(r"warn|confirm", via) else "info"
            out.append(El("x-message", attrs={"via": via, "level": level}, text=body, lit=literal.strip(), loc=loc(m.start())))
        for m in _TOAST_OBJ.finditer(text):
            if not commented(m.start()):
                out.append(El("x-message", attrs={"via": "toast", "level": "info", "part": m.group(1)}, text=m.group(3),
                              lit=m.group(3), loc=loc(m.start())))
        spans = [(r.start, r.end) for r in self.module.roots]
        generated = source_templates(text)
        for m in _CLASSY.finditer(text):
            value = m.group(2)
            if _COLORISH.search(value) and not any(a <= m.start() < b for a, b in spans) and not commented(m.start()) \
                    and not inside(generated, m.start()):
                out.append(El("x-classes", cls=value, loc=loc(m.start()),
                              flags=["categorical"] if inside(self.category, m.start()) else []))
        if self.path.endswith((".tsx", ".jsx")):
            for m in _SWALLOW.finditer(text):
                if not commented(m.start()):
                    body = m.group(1) or m.group(2) or ""
                    benign = re.search(r"localStorage|sessionStorage|JSON\.parse|new URL\(|clipboard", text[max(0, m.start() - 300):m.start()]) \
                        or deliberate_ignore(text, m.start(), m.end())
                    out.append(El("x-catch", attrs={"body": body.strip()[:120]}, loc=loc(m.start()),
                                  flags=["benign"] if benign else []))
        out.extend(self._key_handlers(text, loc))
        lengths = sorted(set(re.findall(r"([A-Za-z_$][\w$]*)\??\.length\b", text)))
        meta = {
            "confirm": bool(re.search(r"\bconfirm\s*\(|AlertDialog|ConfirmDialog|useConfirm|confirmDelete|isConfirming|"
                                      r"setConfirm|showWarningMessage\([^)]*modal", text)),
            "undo": bool(re.search(r"\bundo\b|\bUndo\b|\brestore\b", text)),
            "length_checks": lengths,
            "host_styles": host_styles(text),
            "branches": self._branches(),
            "empty_component": bool(re.search(r"EmptyState|<Empty\b|NoResults|emptyState|isEmpty", text)),
            "literal_arrays": sorted(set(_LITERAL_ARRAY.findall(text))),
            "async_functions": sorted({a or b for a, b in _ASYNC_FN.findall(text)}),
            "platform_check": bool(_PLATFORM_CHECK.search(text)),
        }
        return out, meta

    def _branches(self) -> List[List[Any]]:
        """(component, tag, static classes or None, line, content sized by the parent) of each returned root."""
        out: List[List[Any]] = []
        for root in own_returns(self.module):
            attr = root.attr("className")
            classes = "" if attr is None else attr.value
            out.append([self.module.component_at(root.start), root.tag, classes, self.module.position(root.start)[0],
                        _sized_by_parent(root), self.module.position(root.open_end - 1)[0]])
        return out

    def _key_handlers(self, text: str, loc: Any) -> List[El]:
        hits: List[Tuple[int, str]] = [(m.start(), m.group(1) or m.group(2)) for m in _KEY_CMP.finditer(text)]
        for m in _KEY_LIST.finditer(text):
            hits.extend((m.start(), k) for k in re.findall(r"[\w]+", m.group(1)))
        if not hits:
            return []
        blocks = function_blocks(text)
        grouped: Dict[Tuple[int, int], List[Tuple[int, str]]] = {}
        for offset, key in sorted(hits):
            inside = [b for b in blocks if b[0] <= offset < b[1]]
            block = min(inside, key=lambda b: b[1] - b[0]) if inside else (0, len(text))
            grouped.setdefault(block, []).append((offset, key))
        global_names = {m.group(1) for m in _HOOKS.finditer(text) if m.group(1)}
        out: List[El] = []
        for (start, end), found in grouped.items():
            body = text[start:end]
            head = text[max(0, start - 160):start]
            named = re.search(r"(?:function\s+|const\s+|let\s+)([A-Za-z_$][\w$]*)[^;{}]*$", head)
            is_global = bool((named and named.group(1) in global_names)
                             or re.search(r"addEventListener\(\s*['\"]key(?:down|up|press)['\"]\s*,\s*\(?[\w$,:\s]*\)?\s*=>\s*$", head)
                             or re.search(r"(?:window|document)\.onkey(?:down|up)\s*=", head)
                             or re.search(r"useHotkeys?\(|useKeyDown\(|useKeyPress\(|useGlobalKeyDown\(", head))
            attrs = {
                "keys": ",".join(sorted({k for _, k in found})),
                "global": "true" if is_global else "false",
                "input-guard": "true" if _GUARD_INPUT.search(body) or _GUARD_INPUT.search(head) else "false",
                "modifiers": "true" if _MODIFIER_CHECK.search(body) else "false",
                "prevent": "true" if "preventDefault" in body else "false",
                "composing": "true" if "isComposing" in body else "false",
            }
            # Point at the letter shortcut when there is one: that line is what a reader must change.
            letter = next((o for o, k in found if re.fullmatch(r"Key[A-Z]|[A-Za-z]", k)), found[0][0])
            out.append(El("x-keys", attrs=attrs, loc=loc(letter)))
        return out


def _sized_by_parent(el: tsx.Element) -> bool:
    """A descendant sizes itself with ``h-full``: it needs its ancestors to have a height."""
    kids = [c for c in el.children if isinstance(c, tsx.Element)]
    kids += [e for c in el.children if isinstance(c, tsx.Expr) for e in c.elements]
    for kid in kids:
        attr = kid.attr("className")
        if attr is not None and attr.value and re.search(r"(?<![\w-])h-full(?![\w-])", attr.value):
            return True
        if _sized_by_parent(kid):
            return True
    return False


def own_returns(module: tsx.Module) -> List[tsx.Element]:
    """Roots a component itself returns, not ones a render helper inside it returns."""
    blocks = function_blocks(module.text)
    return [r for r in module.roots
            if r.tag and re.search(r"\breturn\s*\(?\s*$", module.text[max(0, r.start - 24):r.start])
            and sum(a <= r.start < b for a, b in blocks) == 1]


def _declares_function(text: str, start: int) -> bool:
    """``function f({ a, b }: Props): Element {`` — walk back over the parameter list, braces and all."""
    close = text.rfind(")", max(0, start - 200), start)
    if close < 0 or not re.fullmatch(r"\s*(?::[^;{}()=]*)?", text[close + 1:start]):
        return False
    depth = 0
    for i in range(close, max(-1, close - 2000), -1):
        if text[i] == ")":
            depth += 1
        elif text[i] == "(":
            depth -= 1
            if not depth:
                return bool(re.search(r"\bfunction\b\s*\*?\s*[\w$]*\s*(?:<[^()]*>)?\s*$", text[max(0, i - 120):i]))
    return False


def function_blocks(text: str) -> List[Tuple[int, int]]:
    """Brace spans that are function bodies (strings and comments skipped)."""
    spans: List[Tuple[int, int]] = []
    stack: List[int] = []
    i, n = 0, len(text)
    skip = re.compile(r"[{}\"'`/]")
    while i < n:
        m = skip.search(text, i)
        if not m:
            break
        i = m.start()
        c = text[i]
        if c == "{":
            stack.append(i)
        elif c == "}":
            if stack:
                start = stack.pop()
                head = text[max(0, start - 200):start].rstrip()
                if head.endswith("=>") or re.search(r"function\b[^{};]*\)\s*(?::[^{};]*)?$", head) \
                        or re.search(r"^\s*(?:async\s+)?(?!(?:if|for|while|switch|catch)\b)[\w$]+\s*\([^{}]*\)\s*(?::[^{}=]*)?$",
                                     head.rsplit("\n", 1)[-1]) \
                        or _declares_function(text, start):
                    spans.append((start, i + 1))
        elif c in "\"'`":
            j = i + 1
            while j < n and text[j] != c:
                if text[j] == "\\":
                    j += 1
                elif text[j] == "\n" and c != "`":
                    break
                j += 1
            i = j
        elif text.startswith("//", i):
            j = text.find("\n", i)
            i = n if j < 0 else j
        elif text.startswith("/*", i):
            j = text.find("*/", i + 2)
            i = n if j < 0 else j + 1
        i += 1
    return spans


class _Ctx:
    """Where an element is expanded: component stack, ``{children}`` slot, literal props, ``.map`` copy."""

    __slots__ = ("stack", "slot", "repeat", "copy", "props")

    def __init__(self, stack: Tuple[str, ...], slot: Optional[List[El]] = None, repeat: int = 0, copy: int = 0,
                 props: Optional[Dict[str, str]] = None) -> None:
        self.stack, self.slot, self.repeat, self.copy, self.props = stack, slot, repeat, copy, props or {}

    def repeated(self, copy: int) -> "_Ctx":
        return _Ctx(self.stack, self.slot, self.repeat + 1, self.copy * 10 + copy, self.props)

    def into(self, comp: str, slot: List[El], props: Optional[Dict[str, str]] = None) -> "_Ctx":
        return _Ctx(self.stack + (comp,), slot, self.repeat, self.copy, props)


def parse(path: str, data: bytes, profile: Profile) -> List[Snapshot]:
    text = data.decode("utf-8", "replace")
    module = tsx.parse_tsx(text) if path.endswith((".tsx", ".jsx", ".js", ".mjs")) or "</" in text or "/>" in text \
        else tsx.Module(text, [], [], _line_starts(text))
    builder = _Builder(module, profile, path)
    roots = builder.build()
    facts, meta_facts = builder.facts()
    if facts:
        roots.append(El("x-code", attrs={}, children=facts, hidden=True))
    snap = build_snapshot(roots, meta={"id": path, "path": path, "source": "jsx", "facts": meta_facts}, profile=profile,
                          default_fs=profile.base_font)
    return [snap]


def _line_starts(text: str) -> List[int]:
    starts = [0]
    pos = text.find("\n")
    while pos >= 0:
        starts.append(pos + 1)
        pos = text.find("\n", pos + 1)
    return starts
