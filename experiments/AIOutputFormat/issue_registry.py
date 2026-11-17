#!/usr/bin/env python3
"""The quality issue types, read from quality_issues.json.

Each issue type has a kebab-case key (since 2026-11-16; before then the keys mixed four
styles), its old key if it had one, a level (item, file or set), a group, a description and
the function that detects it. summarize.py records only these keys (in this order in
_quality.json); reports show issue_label(key).

Older _quality.json and _results.json files use the old keys. current_issue_key and the
normalize_* functions translate them, so set_report.py and generate_report.py read summaries
written before and after the change alike. A retired issue (no longer recorded, e.g.
single-span-tag since 2026-11-17) stays in the registry; the normalize_* functions drop it.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from format_registry import format_named

REGISTRY_FILE = Path(__file__).resolve().parent / "quality_issues.json"
LEVELS = ("item", "file", "set")


@dataclass(frozen=True)
class IssueType:
    """One quality issue type, as described in quality_issues.json."""
    key: str
    level: str
    group: str
    description: str
    detected_by: str
    old_key: Optional[str] = None
    label: Optional[str] = None     # set where the generated label would mislead (tag names)
    retired: Optional[str] = None   # date from which the issue is no longer recorded


REQUIRED_FIELDS = ("key", "level", "group", "description", "detected_by")


def _is_kebab_case(key: str) -> bool:
    """Lowercase words joined by hyphens: no capitals, underscores or spaces."""
    return key == key.lower() and not set(key) & {"_", " "}


def _entry_problem(entry: dict) -> Optional[str]:
    """What is wrong with a registry entry, or None."""
    missing = [field for field in REQUIRED_FIELDS if field not in entry]
    if missing:
        return f"is missing {', '.join(missing)}"
    if entry["level"] not in LEVELS:
        return f"has level '{entry['level']}', not one of {LEVELS}"
    if not _is_kebab_case(entry["key"]):
        return "has a key that is not kebab-case"
    return None


def _issue_type(entry: dict) -> IssueType:
    """IssueType for one registry entry; ValueError naming the entry if it is malformed."""
    problem = _entry_problem(entry)
    if problem:
        raise ValueError(f"quality_issues.json: issue '{entry.get('key', '?')}' {problem}")
    return IssueType(entry["key"], entry["level"], entry["group"], entry["description"], entry["detected_by"],
                     entry.get("old_key"), entry.get("label"), entry.get("retired"))


def load_issue_types(registry: Optional[dict] = None) -> List[IssueType]:
    """The issue types in registry order (registry: a parsed quality_issues.json, for tests).
    ValueError if a key or old key is used twice."""
    data = registry if registry is not None else json.loads(REGISTRY_FILE.read_text(encoding="utf-8"))
    issues = [_issue_type(entry) for entry in data["issues"]]
    seen: Dict[str, str] = {}
    for issue in issues:
        for name in filter(None, (issue.key, issue.old_key)):
            if name in seen:
                raise ValueError(f"quality_issues.json: '{name}' is used by both '{seen[name]}' and '{issue.key}'")
            seen[name] = issue.key
    return issues


ISSUES: List[IssueType] = load_issue_types()
# The issue types summarize.py records (retired ones excluded), in _quality.json order.
ISSUE_TYPES: List[str] = [issue.key for issue in ISSUES if not issue.retired]
RETIRED: frozenset = frozenset(issue.key for issue in ISSUES if issue.retired)
_BY_OLD_KEY: Dict[str, str] = {issue.old_key: issue.key for issue in ISSUES if issue.old_key}


def current_issue_key(key: str) -> str:
    """The current key for an issue key that may be an old one ('preamble_leak' ->
    'preamble-leak'); any other string is returned unchanged."""
    return _BY_OLD_KEY.get(key, key)


def issue_level(key: str) -> Optional[str]:
    """'item', 'file' or 'set' for an issue key (old keys translated); None if unknown."""
    wanted = current_issue_key(key)
    return next((issue.level for issue in ISSUES if issue.key == wanted), None)


def normalize_issue_keys(mapping: dict) -> dict:
    """A copy of a dict keyed by issue keys (a _quality.json set entry, a formatIssues count)
    with old keys replaced by current ones and retired issues dropped (they are no longer
    quality problems). Other keys are kept."""
    current = ((current_issue_key(key), value) for key, value in mapping.items())
    return {key: value for key, value in current if key not in RETIRED}


def normalize_issue_list(keys: Iterable[str]) -> List[str]:
    """A list of issue keys (a trial's formatIssues) with old keys replaced by current ones and
    retired issues dropped."""
    current = (current_issue_key(key) for key in keys)
    return [key for key in current if key not in RETIRED]


def _label_word(word: str) -> str:
    """One word of a label: a format's key, name or extension becomes its label (JSON, HTML,
    CSV, YAML, Markdown, Text, Numbered Text); any other word is capitalized."""
    fmt = format_named(word)
    return fmt.label if fmt else word[:1].upper() + word[1:]


def issue_label(key: str) -> str:
    """How reports show an issue: the registry's label if it has one (issues about one HTML
    tag: 'items-not-in-li' -> 'Items Not In <li> Tags'), otherwise its words in title case,
    hyphens as spaces, and format names as their labels ('inconsistent-json-format' ->
    'Inconsistent JSON Format', 'txt1-no-numbers' -> 'Numbered Text No Numbers'). Old keys
    are translated first. The label is plain text: escape it for HTML or Markdown."""
    current = current_issue_key(key)
    override = next((issue.label for issue in ISSUES if issue.key == current and issue.label), None)
    return override or " ".join(_label_word(word) for word in current.split("-"))
