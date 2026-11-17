#!/usr/bin/env python3
"""Checks of a hard-prompt trial against its format's hard specification.

A hard prompt is a specification (formats.json "hard"), so every departure from it is a
quality problem, recorded per trial as a file-level issue (hard-spec-*). Soft prompts are
judged only on whether the requested format is there at all (html-no-markup,
txt1-no-numbers, yaml-no-markup, parse-failed).

What each format's hard prompt requires is in formats.json "hard_spec":
    fence        language of the required fenced code block (```json, ```yaml, ```csv,
                 ```html), or null: no code block and no ``` anywhere
    layout       "one-per-line" (each item on its own line) or "one-line" (all on one line)
    markers      "none" (no bullets or numbers), "number-period" ("N. " before each item),
                 "hyphen" ("- " before each item), or absent
    shape        "items-object": a JSON object with one key, "items", holding an array
    structure    tags the items must sit in, outermost first (HTML: html, body, ul, li)
    trailing_comma  false: no comma after the last item
Every hard prompt also asks for uncapitalized items.

When the format is missing altogether, only the capitalization and fence checks run: the
missing format is the problem, and its details would only repeat it.
"""

import json
import re
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

from config import load_formats_config
from format_registry import format_for_extension

# Issues meaning the requested format is not there at all.
MISSING_FORMAT_ISSUES = frozenset({"html-no-markup", "txt1-no-numbers", "yaml-no-markup", "parse-failed"})

_FENCE = "```"
_MARKER_RE = re.compile(r"^\s*([-*+•]|\d+[.)])\s+")      # a bullet or number before an item
_NUMBER_PERIOD_RE = re.compile(r"^\d+\. \S")                  # "N. item"
_HYPHEN_RE = re.compile(r"^- \S")                             # "- item"
_YAML_ALLOWED_RE = re.compile(r"^([^\s-][^:]*:\s*|---|\.\.\.)$")   # a YAML key line or document marker
_NUMBERING_CLEANUPS = {"HTML-Numbered-List-Stripping", "HTML-Numbered-Items-In-Tags",
                       "Strip-Leading-Numbers", "Strip-Leading-Bullets"}


@dataclass
class HardSpecTrial:
    """What the checks look at for one trial."""
    content: str                 # the raw response
    source_items: List[str]      # the parser's items, before cleanup
    cleanups: set                # cleanup rule names applied to the trial
    issues: set                  # quality issues already recorded for it
    spec: dict                   # formats.json "hard_spec" for its format
    lines: List[str] = field(default_factory=list)   # non-empty lines inside any fence

    def __post_init__(self):
        self.lines = [line.strip() for line in _inner(self.content).split("\n") if line.strip()]


def _is_fenced(content: str) -> bool:
    stripped = content.strip()
    return stripped.startswith(_FENCE) and stripped.endswith(_FENCE) and "\n" in stripped


def _inner(content: str) -> str:
    """The content inside a fenced code block, or the whole content if it is not fenced."""
    stripped = content.strip()
    if not _is_fenced(stripped):
        return stripped
    return stripped[stripped.find("\n") + 1:stripped.rfind("\n")]


# ── One check per requirement: True means the trial breaches it ───────────────

def _capitalized(t: HardSpecTrial) -> bool:
    return "Lowercase" in t.cleanups          # Lowercase runs only when an item had capitals


def _missing_fence(t: HardSpecTrial) -> bool:
    if not t.spec.get("fence"):
        return False
    stripped = t.content.strip()
    return not _is_fenced(stripped) or stripped.split("\n", 1)[0].strip() != _FENCE + t.spec["fence"]


def _unwanted_fence(t: HardSpecTrial) -> bool:
    return not t.spec.get("fence") and _FENCE in t.content


def _items_share_lines(t: HardSpecTrial) -> bool:
    if t.spec.get("layout") != "one-per-line":
        return False
    if t.spec.get("structure"):   # HTML: each <li> on its own line
        return any(line.lower().count("<li") > 1 for line in t.lines)
    return len(t.lines) < len(t.source_items)


def _multiple_lines(t: HardSpecTrial) -> bool:
    return t.spec.get("layout") == "one-line" and len(t.lines) > 1


def _trailing_comma(t: HardSpecTrial) -> bool:
    return t.spec.get("trailing_comma") is False and any(line.endswith(",") for line in t.lines)


def _unwanted_markers(t: HardSpecTrial) -> bool:
    if t.spec.get("markers") != "none":
        return False
    return bool(t.cleanups & _NUMBERING_CLEANUPS) or any(_MARKER_RE.match(item) for item in t.source_items)


def _wrong_markers(t: HardSpecTrial) -> bool:
    markers = t.spec.get("markers")
    if markers == "number-period":
        return any(not _NUMBER_PERIOD_RE.match(line) for line in t.lines)
    if markers == "hyphen":
        return any(not _HYPHEN_RE.match(line) and not _YAML_ALLOWED_RE.match(line) for line in t.lines)
    return False


def _wrong_structure(t: HardSpecTrial) -> bool:
    """HTML: the tags items were extracted from (Extract-From-X-Tags) must be exactly the
    required html > body > ul > li."""
    structure = t.spec.get("structure")
    if not structure:
        return False
    found = {rule[len("Extract-From-"):-len("-Tags")].lower() for rule in t.cleanups
             if rule.startswith("Extract-From-") and rule.endswith("-Tags")}
    return found != set(structure)


def _wrong_json_shape(t: HardSpecTrial) -> bool:
    if t.spec.get("shape") != "items-object":
        return False
    try:
        data = json.loads(_inner(t.content))
    except ValueError:
        return True
    return not (isinstance(data, dict) and list(data) == ["items"] and isinstance(data["items"], list))


# Issue key -> check, in the order issues are listed. The first two also run when the
# format is missing altogether.
CHECKS: Dict[str, Callable[[HardSpecTrial], bool]] = {
    "hard-spec-capitalized": _capitalized,
    "hard-spec-missing-fence": _missing_fence,
    "hard-spec-unwanted-fence": _unwanted_fence,
    "hard-spec-items-share-lines": _items_share_lines,
    "hard-spec-multiple-lines": _multiple_lines,
    "hard-spec-trailing-comma": _trailing_comma,
    "hard-spec-unwanted-markers": _unwanted_markers,
    "hard-spec-wrong-markers": _wrong_markers,
    "hard-spec-wrong-structure": _wrong_structure,
    "hard-spec-wrong-json-shape": _wrong_json_shape,
}
ALWAYS_CHECKED = ("hard-spec-capitalized", "hard-spec-missing-fence", "hard-spec-unwanted-fence")

_HARD_SPECS: Dict[str, dict] = {key: entry.get("hard_spec", {}) for key, entry in load_formats_config().items()}


def hard_spec_for(ext: str) -> Optional[dict]:
    """formats.json "hard_spec" for a file extension, or None if the format has none."""
    fmt = format_for_extension(ext)
    return _HARD_SPECS.get(fmt.key) if fmt else None


def hard_spec_breaches(trial: HardSpecTrial) -> List[str]:
    """The hard-spec issues a trial breaches, in CHECKS order."""
    names = ALWAYS_CHECKED if trial.issues & MISSING_FORMAT_ISSUES else tuple(CHECKS)
    return [name for name in names if CHECKS[name](trial)]
