#!/usr/bin/env python3
"""The output formats: every per-format fact, read from formats.json.

Each entry in formats.json (keyed by the format key used on the command line, e.g. "yml")
gives:
    extension            the output file's extension, without the dot ("yml")
    aliases              (optional) other extensions read as this format (["yaml"])
    name                 the format's name in results and trial sets ("YAML")
    label                how reports show it ("YAML", "Numbered Text")
    color                its colour in report charts
    inconsistency_issue  the quality-issue key for format-rule inconsistencies across a
                         trial set ("inconsistent-yaml-format"), or null if none is checked
    soft, hard           the format instruction added to the prompt (read by config.py)

Everything else that needs these facts (summarize.py, trial_loading.py, format_detection.py,
generate_report.py) asks this module, so adding or renaming a format is one edit to
formats.json. Lookups ignore case. Before 2026-11-16 the facts were copied by hand into
several tables that had drifted apart (see claude_errors.log).
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from config import load_formats_config

UNKNOWN_FORMAT = "unknown"        # the name given to an extension no format claims
DEFAULT_FORMAT_COLOR = "#636363"  # chart colour for an unknown format


@dataclass(frozen=True)
class FormatInfo:
    """One output format, as described in formats.json."""
    key: str
    extension: str
    name: str
    label: str
    color: str
    inconsistency_issue: Optional[str]
    aliases: Tuple[str, ...] = ()

    @property
    def extensions(self) -> Tuple[str, ...]:
        """Every extension (lowercase, without the dot) read as this format."""
        return (self.extension.lower(),) + tuple(alias.lower() for alias in self.aliases)

    def answers_to(self, text: str) -> bool:
        """True if text (any case) is this format's key, name, label or one of its extensions."""
        wanted = text.lower().lstrip(".")
        return wanted in {self.key.lower(), self.name.lower(), self.label.lower(), *self.extensions}


def _format_info(key: str, entry: dict) -> FormatInfo:
    """FormatInfo for one formats.json entry; ValueError naming the format if a field is missing."""
    missing = [field for field in ("extension", "name", "label", "color", "inconsistency_issue")
               if field not in entry]
    if missing:
        raise ValueError(f"formats.json: format '{key}' is missing {', '.join(missing)}")
    return FormatInfo(key=key, extension=entry["extension"], name=entry["name"], label=entry["label"],
                      color=entry["color"], inconsistency_issue=entry["inconsistency_issue"],
                      aliases=tuple(entry.get("aliases", ())))


def _check_unique(formats: List[FormatInfo]) -> None:
    """ValueError if two formats share an extension or a name, which would make lookups ambiguous."""
    claimed: Dict[str, str] = {}
    for fmt in formats:
        for claim in [f"extension '{ext}'" for ext in fmt.extensions] + [f"name '{fmt.name.lower()}'"]:
            if claim in claimed:
                raise ValueError(f"formats.json: formats '{claimed[claim]}' and '{fmt.key}' both use {claim}")
            claimed[claim] = fmt.key


def load_formats(config: Optional[dict] = None) -> Dict[str, FormatInfo]:
    """The formats in formats.json order, keyed by format key (config: a parsed formats.json,
    for tests; default: read the file)."""
    entries = config if config is not None else load_formats_config()
    formats = [_format_info(key, entry) for key, entry in entries.items()]
    _check_unique(formats)
    return {fmt.key: fmt for fmt in formats}


FORMATS: Dict[str, FormatInfo] = load_formats()

# '.ext' -> format name, for every extension and alias ('.yml' and '.yaml' -> 'YAML').
FORMAT_MAP: Dict[str, str] = {f".{ext}": fmt.name for fmt in FORMATS.values() for ext in fmt.extensions}


def format_for_extension(ext: str) -> Optional[FormatInfo]:
    """The format an extension ('.json', 'JSON', '.yaml') belongs to, or None."""
    wanted = ext.lower().lstrip(".")
    return next((fmt for fmt in FORMATS.values() if wanted in fmt.extensions), None)


def format_name(ext: str) -> str:
    """The format name for an extension ('.json' -> 'JSON'); UNKNOWN_FORMAT if no format claims it."""
    fmt = format_for_extension(ext)
    return fmt.name if fmt else UNKNOWN_FORMAT


def format_named(text: str) -> Optional[FormatInfo]:
    """The format whose key, name, label or extension is text (any case), or None."""
    return next((fmt for fmt in FORMATS.values() if fmt.answers_to(text)), None)


def matches_format(ext: str, requested: Optional[str]) -> bool:
    """True if a file with this extension is in the requested format (a key, name, label or
    extension, any case: 'yaml', 'YAML', 'yml', 'numberedtext', 'txt1'). No request matches all."""
    if not requested:
        return True
    fmt = format_for_extension(ext)
    if fmt is None:
        return ext.lower().lstrip(".") == requested.lower().lstrip(".")
    return fmt.answers_to(requested)


def inconsistency_issue_formats() -> Dict[str, str]:
    """{format name: inconsistency issue key} for every format whose rule consistency is checked."""
    return {fmt.name: fmt.inconsistency_issue for fmt in FORMATS.values() if fmt.inconsistency_issue}


def format_for_issue(issue_key: str) -> Optional[FormatInfo]:
    """The format an inconsistency issue key ('inconsistent-md-format') belongs to, or None."""
    return next((fmt for fmt in FORMATS.values() if fmt.inconsistency_issue == issue_key), None)


def format_color(name: str) -> str:
    """Chart colour for a format (name, label, key or extension, any case)."""
    fmt = format_named(name)
    return fmt.color if fmt else DEFAULT_FORMAT_COLOR
