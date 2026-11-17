#!/usr/bin/env python3
"""Tests for issue_registry.py and quality_issues.json: kebab-case keys, labels for reports,
old keys (before 2026-11-16) translated for set_report.py and generate_report.py, and the
registry kept in step with the code that records issues.

Run (from experiments/AIOutputFormat):
    python -m unittest tests.test_issue_registry -v
"""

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

ENTRY = {"key": "x-y", "level": "file", "group": "general", "description": "d", "detected_by": "f"}


def source_text() -> str:
    """Every tracked non-test Python file and formats.json, concatenated."""
    names = subprocess.run(["git", "ls-files", "*.py"], cwd=PROJECT_DIR, capture_output=True, text=True).stdout.split()
    names = [n for n in names if not n.startswith("tests/") and n != "issue_registry.py"] + ["formats.json"]
    return "\n".join((PROJECT_DIR / n).read_text(encoding="utf-8") for n in names)


class RegistryTests(unittest.TestCase):

    def test_every_registered_issue_is_produced_somewhere(self):
        text = source_text()
        missing = [i.key for i in ISSUES if f'"{i.key}"' not in text and f"'{i.key}'" not in text]
        self.assertEqual([], missing, "registered issue types no code records (stale entries?)")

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
            TrialKey("m", "None", "HTML", "soft", "exp", "animals"))
        self.assertIn("Items Not In &amp;lt;li&amp;gt; Tags", tooltip)   # escaped twice: text, then attribute
        self.assertNotIn("&lt;li&gt; Tags", tooltip.replace("&amp;lt;li&amp;gt; Tags", ""))
        self.assertEqual("Items Not In &lt;li&gt; Tags", set_report.markdown_label("items-not-in-li"))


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
