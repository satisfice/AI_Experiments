#!/usr/bin/env python3
"""Cleanup rule names as reports show them (generate_report.py).

A rule that extracts items from, or removes, one HTML tag names the tag:
'Extract-From-P-Tags' -> 'Extract from <p> tags', 'Remove-BR-Tags' -> 'Remove <br> tags'.
Any other rule becomes its words in sentence case, with format names as their labels
(formats.json): 'Remove-Parenthetical' -> 'Remove parenthetical', 'MD-Header-Removal' ->
'Markdown header removal', 'Extract-From-Invalid-HTML-Tags' -> 'Extract from invalid HTML tags'.
The label is plain text: escape it for HTML or Markdown.
"""

import re

from format_registry import format_named
from html_parser import tag_for_cleanup_display

# Extract-From-<Tag>-Tags and Remove-<Tag>-Tags (html_parser._tag_cleanup_name and Remove-BR-Tags).
_TAG_RULE = re.compile(r"(Extract-From|Remove)-(.+)-Tags", re.IGNORECASE)
_NOT_A_TAG = {"invalid-html"}   # Extract-From-Invalid-HTML-Tags: made-up tags in general


def _word(word: str) -> str:
    """A format name as its label (HTML, JSON, Markdown, ...); any other word lowercased."""
    fmt = format_named(word)
    return fmt.label if fmt else word.lower()


def cleanup_label(rule: str) -> str:
    """How reports show a cleanup rule (see the module docstring)."""
    tag_rule = _TAG_RULE.fullmatch(rule)
    if tag_rule and tag_rule.group(2).lower() not in _NOT_A_TAG:
        verb = "Extract from" if tag_rule.group(1).lower() == "extract-from" else "Remove"
        return f"{verb} <{tag_for_cleanup_display(tag_rule.group(2))}> tags"
    text = " ".join(_word(word) for word in rule.split("-"))
    return text[:1].upper() + text[1:]
