#!/usr/bin/env python3
"""Tests for issue_registry.py and quality_issues.json: kebab-case keys, labels for reports,
old keys (before 2026-11-16) translated for set_report.py and generate_report.py, and the
registry kept in step with the code that records issues.

Run (from experiments/AIOutputFormat):
    python -m unittest tests.test_issue_registry -v
"""

import re
import subprocess
import sys
import unittest
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

import generate_report  # noqa: E402
import issue_registry  # noqa: E402
import set_report  # noqa: E402
from data_models import QualityContext, TrialKey  # noqa: E402
from format_registry import inconsistency_issue_formats  # noqa: E402
from issue_registry import ISSUES, current_issue_key, issue_label, issue_level  # noqa: E402

# How detectors emit issue keys: quality_issues.append("..."), a (counts, quality_issues, "...")
# table row, an ('b', '...') tag table row, or appending to a trial's formatIssues.
EMIT_PATTERNS = [re.compile(r"""quality_issues\.append\(\s*["']([^"']+)["']"""),
                 re.compile(r"""\(counts\[[^]]+\],\s*quality_issues,\s*["']([^"']+)["']\)"""),
                 re.compile(r"""\(\s*'[a-z]+',\s*'([a-z-]+-tags)'\)"""),
                 re.compile(r"""["']formatIssues["'],\s*\[\]\)\.append\(\s*["']([^"']+)["']""")]

ENTRY = {"key": "x-y", "level": "file", "group": "general", "description": "d", "detected_by": "f"}


def source_text() -> str:
    """Every tracked non-test Python file and formats.json, concatenated."""
    names = subprocess.run(["git", "ls-files", "*.py"], cwd=PROJECT_DIR, capture_output=True, text=True).stdout.split()
    names = [n for n in names if not n.startswith("tests/") and n != "issue_registry.py"] + ["formats.json"]
    return "\n".join((PROJECT_DIR / n).read_text(encoding="utf-8") for n in names)


class RegistryTests(unittest.TestCase):

    def test_every_registered_issue_is_produced_somewhere(self):
        text = source_text()
        missing = [i.key for i in ISSUES if not i.retired and f'"{i.key}"' not in text and f"'{i.key}'" not in text]
        self.assertEqual([], missing, "registered issue types no code records (stale entries?)")

    def test_retired_issues_are_not_produced(self):
        text = source_text()
        self.assertEqual({"single-span-tag"}, set(issue_registry.RETIRED))
        produced = [k for k in issue_registry.RETIRED if f'"{k}"' in text or f"'{k}'" in text]
        self.assertEqual([], produced)
        self.assertNotIn("single-span-tag", issue_registry.ISSUE_TYPES)

    def test_every_issue_code_emits_is_registered(self):
        """The other direction: issue strings the detectors emit are all registered (and not
        retired). markdown-malformed-bold-and-italic was missing until 2026-11-17."""
        emitted = set()
        for pattern in EMIT_PATTERNS:
            emitted.update(pattern.findall(source_text()))
        self.assertGreater(len(emitted), 25)
        self.assertEqual(set(), emitted - set(issue_registry.ISSUE_TYPES))

    def test_markdown_malformed_line_is_recorded(self):
        from markdown_parser import parse_md
        _, _, issues = parse_md("***lion___\n- tiger\n")
        self.assertIn("markdown-malformed-bold-and-italic", issues)
        quality = QualityContext(issue_types=frozenset(issue_registry.ISSUE_TYPES))
        quality.record(TrialKey("m", "None", "markdown", "soft", "exp", "animals"), issues[0], "f", "f")

    def test_items_in_p_tags_raise_no_quality_issue(self):
        from html_parser import parse_html
        items, cleanups, issues = parse_html("<html><body><p>lion</p><p>tiger</p><p>zebra</p></body></html>")
        self.assertEqual(["lion", "tiger", "zebra"], items)
        self.assertIn("Extract-From-P-Tags", cleanups)
        self.assertEqual([], issues)

    def test_old_summaries_drop_retired_issues(self):
        entry = {"single-span-tag": [{"instance": "f"}], "preamble_leak": [], "formatIssues": {}}
        self.assertEqual({"preamble-leak": [], "formatIssues": {}}, issue_registry.normalize_issue_keys(entry))
        self.assertEqual(["html-no-markup"], issue_registry.normalize_issue_list(["single-span-tag", "html_no_markup"]))

    def test_old_keys_no_longer_in_code(self):
        text = source_text()
        left = [i.old_key for i in ISSUES if i.old_key and (f'"{i.old_key}"' in text or f"'{i.old_key}'" in text)]
        self.assertEqual([], left)

    def test_format_inconsistency_issues_are_set_level(self):
        for issue in inconsistency_issue_formats().values():
            self.assertEqual("set", issue_level(issue), issue)

    def test_malformed_entries_rejected(self):
        for entry, message in (({**ENTRY, "key": "x_y"}, "not kebab-case"),
                               ({**ENTRY, "level": "trial"}, "has level 'trial'"),
                               ({k: v for k, v in ENTRY.items() if k != "description"}, "missing description")):
            with self.assertRaisesRegex(ValueError, message):
                issue_registry.load_issue_types({"issues": [entry]})
        with self.assertRaisesRegex(ValueError, "'x-y' is used by both"):
            issue_registry.load_issue_types({"issues": [ENTRY, ENTRY]})

    def test_recording_an_old_key_is_rejected(self):
        quality = QualityContext(issue_types=frozenset(issue_registry.ISSUE_TYPES))
        with self.assertRaisesRegex(ValueError, "preamble_leak"):
            quality.record(TrialKey("m", "None", "JSON", "soft", "exp", "animals"), "preamble_leak", "x", "f")


class LabelTests(unittest.TestCase):

    def test_title_case_with_format_labels(self):
        expected = {"leading-punctuation": "Leading Punctuation", "single-span-tag": "Single Span Tag",
                    "inconsistent-json-format": "Inconsistent JSON Format",
                    "inconsistent-md-format": "Inconsistent Markdown Format",
                    "inconsistent-yaml-format": "Inconsistent YAML Format",
                    "inconsistent-csv-format": "Inconsistent CSV Format",
                    "txt1-no-numbers": "Numbered Text No Numbers", "single-span-tag": "Single Span Tag",
                    "markdown-cleanup-partially-bold-line": "Markdown Cleanup Partially Bold Line"}
        self.assertEqual(expected, {key: issue_label(key) for key in expected})

    def test_old_key_gets_the_same_label(self):
        self.assertEqual("HTML Only <b> Tags", issue_label("HTML_Only_Bold_Tags"))
        self.assertEqual("html-only-bold-tags", current_issue_key("HTML_Only_Bold_Tags"))
        self.assertEqual("single lines", current_issue_key("single lines"))  # not an issue key

    def test_tag_issues_name_the_tag(self):
        expected = {"items-not-in-li": "Items Not In <li> Tags", "html-only-bold-tags": "HTML Only <b> Tags",
                    "html-only-italic-tags": "HTML Only <i> Tags", "html-only-emphasis-tags": "HTML Only <em> Tags",
                    "html-only-underline-tags": "HTML Only <u> Tags", "html-only-pre-tags": "HTML Only <pre> Tags"}
        self.assertEqual(expected, {key: issue_label(key) for key in expected})

    def test_labels_escaped_in_both_reports(self):
        tooltip = generate_report._build_cleanup_indicator(
            {"m": {"None": {"HTML": {"soft": {"exp": {"animals": {
                "items-not-in-li": [{"instance": "f-01.html", "source": "f-01.html"}]}}}}}}},
            TrialKey("m", "None", "HTML", "soft", "exp", "animals"), 20)
        self.assertIn("Items Not In &amp;lt;li&amp;gt; Tags", tooltip)   # escaped twice: text, then attribute
        self.assertNotIn("&lt;li&gt; Tags", tooltip.replace("&amp;lt;li&amp;gt; Tags", ""))
        self.assertEqual("Items Not In &lt;li&gt; Tags", set_report.markdown_label("items-not-in-li"))


class CleanupDisplayTests(unittest.TestCase):
    """The HTML report's cleanup tooltip: rules in words, tags named, and a rule applied to
    only some of a set's trials shown as a quality problem."""

    def test_rule_labels(self):
        from cleanup_labels import cleanup_label
        expected = {"Extract-From-P-Tags": "Extract from <p> tags", "Extract-From-Bold-Tags": "Extract from <b> tags",
                    "Remove-BR-Tags": "Remove <br> tags", "Extract-From-Invalid-HTML-Tags": "Extract from invalid HTML tags",
                    "Markdown-Strip-Bold-Tags": "Markdown strip bold tags", "MD-Header-Removal": "Markdown header removal",
                    "Remove-Parenthetical": "Remove parenthetical"}
        self.assertEqual(expected, {rule: cleanup_label(rule) for rule in expected})

    def test_partial_rules_are_quality_problems(self):
        partial, full = generate_report.cleanup_lines(
            {"Extract-From-UL-Tags": 20, "Extract-From-P-Tags": 14, "Remove-BR-Tags": 20}, 20)
        self.assertEqual(["Extract from <p> tags (14 of 20)"], partial)
        self.assertEqual(["Extract from <ul> tags (20)", "Remove <br> tags (20)"], full)
        self.assertEqual(([], ["Lowercase"]), generate_report.cleanup_lines({"Lowercase": None}, 20))

    def test_indicator_red_for_a_partial_rule(self):
        quality = {"m": {"None": {"HTML": {"soft": {"exp": {"animals": {"cleanupRules": {"Extract-From-P-Tags": 14}}}}}}}}
        key = TrialKey("m", "None", "HTML", "soft", "exp", "animals")
        self.assertIn("color: red", generate_report._build_cleanup_indicator(quality, key, 20))
        self.assertIn("color: #555", generate_report._build_cleanup_indicator(quality, key, 14))


class OldSummaryTests(unittest.TestCase):
    """Reports read summaries written with the old keys."""

    def test_html_report_labels_old_keys(self):
        quality = {"m": {"None": {"JSON": {"soft": {"exp": {"animals": {
            "preamble_leak": [{"instance": "Here", "source": "x-01.json"}],
            "inconsistent_json_format": [{"instance": "Rule", "source": "x-01.json"}]}}}}}}}
        issues, _ = generate_report.get_cleanup_data_for_trial_key(quality, TrialKey("m", "None", "JSON", "soft", "exp", "animals"))
        self.assertIn("Inconsistent JSON Format", issues)
        self.assertTrue(any(label.startswith("Preamble Leak") for label in issues), issues)

    def test_set_report_translates_old_keys(self):
        results = {".html": [{"filename": "f", "metadata": {
            "model": "m", "temperature": None, "format": "HTML", "formatHardness": "soft", "experiment": "exp",
            "prompt": "animals", "formatIssues": ["HTML_Only_Bold_Tags"]}}]}
        quality = {"m": {"None": {"HTML": {"soft": {"exp": {"animals": {
            "html_no_markup": [{"instance": "f", "source": "f"}],
            "formatIssues": {"single lines": 1, "HTML_Only_Bold_Tags": 1}}}}}}}}
        only = next(iter(set_report.load_sets(results, quality, "exp").values()))
        self.assertIn("html-no-markup", only.quality)
        self.assertEqual({"single lines": 1, "html-only-bold-tags": 1}, only.quality["formatIssues"])
        self.assertEqual(["html-only-bold-tags"], only.trials[0]["metadata"]["formatIssues"])


if __name__ == "__main__":
    unittest.main()
