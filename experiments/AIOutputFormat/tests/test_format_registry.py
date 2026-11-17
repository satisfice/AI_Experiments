#!/usr/bin/env python3
"""Tests for format_registry.py (every per-format fact from formats.json) and the code that
used to keep its own copies: summarize.py's format-consistency check, trial_loading.py's
--format filter and generate_report.py's extensions, labels and colours.

Run (from experiments/AIOutputFormat):
    python -m unittest tests.test_format_registry -v
"""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import format_registry  # noqa: E402
import generate_report  # noqa: E402
import set_report  # noqa: E402
import summarize  # noqa: E402
from data_models import TrialKey  # noqa: E402
from format_detection import _CODEFENCED_FORMATS, _FORMAT_VALIDATORS  # noqa: E402
from format_registry import FORMATS, format_name, matches_format  # noqa: E402
from process_single_file import PARSERS  # noqa: E402

ENTRY = {"extension": "x", "name": "X", "label": "X", "color": "#000000", "inconsistency_issue": None}


class FormatsJsonTests(unittest.TestCase):
    """formats.json is complete and agrees with the code that handles each format."""

    def test_every_format_has_a_parser_and_a_style_detector(self):
        for fmt in FORMATS.values():
            for ext in fmt.extensions:
                self.assertIn(f".{ext}", PARSERS, f"no parser for format '{fmt.key}' extension .{ext}")
            self.assertIn(fmt.name, _FORMAT_VALIDATORS, f"no style detector for format '{fmt.key}' ({fmt.name})")

    def test_every_parser_belongs_to_a_format(self):
        for ext in PARSERS:
            self.assertNotEqual("unknown", format_name(ext), f"parser for {ext} has no format in formats.json")

    def test_code_keyed_by_format_name_uses_real_names(self):
        """Behaviour tables keyed by format name stay in code; their names must exist."""
        names = {fmt.name for fmt in FORMATS.values()}
        self.assertLessEqual(set(_FORMAT_VALIDATORS), names)
        self.assertLessEqual(set(_CODEFENCED_FORMATS), names)
        self.assertLessEqual({fmt for _, fmt in set_report.FORMAT_EXCEPTIONS}, names)

    def test_alias_extension(self):
        self.assertEqual("YAML", format_registry.FORMAT_MAP[".yaml"])
        self.assertEqual("YAML", format_registry.FORMAT_MAP[".yml"])

    def test_missing_field_named(self):
        entry = dict(ENTRY)
        del entry["label"]
        with self.assertRaisesRegex(ValueError, "format 'x' is missing label"):
            format_registry.load_formats({"x": entry})

    def test_shared_extension_rejected(self):
        with self.assertRaisesRegex(ValueError, "formats 'x' and 'y' both use extension 'x'"):
            format_registry.load_formats({"x": ENTRY, "y": {**ENTRY, "name": "Y", "aliases": ["x"]}})


class LookupTests(unittest.TestCase):

    def test_format_name_ignores_case_and_has_one_fallback(self):
        self.assertEqual(("JSON", "JSON", "numberedText"), (format_name(".json"), format_name(".JSON"),
                                                            format_name("txt1")))
        self.assertEqual("unknown", format_name(".xml"))

    def test_format_filter_accepts_key_name_label_or_extension(self):
        for requested in ("yaml", "YAML", "yml", ".yml"):
            self.assertTrue(matches_format(".yml", requested), requested)
        for requested in ("numberedtext", "numberedText", "txt1", "Numbered Text"):
            self.assertTrue(matches_format(".txt1", requested), requested)
        self.assertTrue(matches_format(".json", None))
        self.assertFalse(matches_format(".txt1", "txt"))
        self.assertFalse(matches_format(".txt", "txt1"))
        self.assertFalse(matches_format(".json", "yaml"))

    def test_report_extension_label_and_colour(self):
        self.assertEqual(["txt1", "txt1", "yml", "md", "xml"],
                         [generate_report.get_file_extension(n) for n in ("numberedText", "NumberedText",
                                                                          "YAML", "markdown", "XML")])
        self.assertEqual(["Inconsistent Numbered Text Format"], generate_report._labels_for_issue_key("inconsistent-txt1-format", []))
        self.assertEqual(["Inconsistent YAML Format"], generate_report._labels_for_issue_key("inconsistent-yaml-format", []))
        self.assertEqual(["Inconsistent Case"], generate_report._labels_for_issue_key("inconsistent-case", []))
        self.assertEqual("#ff7f0e", format_registry.format_color("json"))
        self.assertEqual(format_registry.DEFAULT_FORMAT_COLOR, format_registry.format_color("xml"))


class ConsistentFormatTests(unittest.TestCase):
    """A trial set with a format-rule inconsistency is not consistent, for every checked
    format (before 2026-11-16, CSV and numberedText sets were always reported consistent)."""

    @staticmethod
    def consistent(format_name_, prompt_data):
        key = TrialKey("m", "None", format_name_, "soft", "exp", "animals")
        ctx = SimpleNamespace(format_consistency={}, treatment_fields=["formatStyle", "codeblock"])
        summarize._compute_format_consistency_for_prompt(key, prompt_data, ctx)
        return prompt_data["consistentFormat"]

    def test_inconsistency_counts_for_every_checked_format(self):
        for name, issue in format_registry.inconsistency_issue_formats().items():
            self.assertFalse(self.consistent(name, {issue: [{"instance": "rule", "source": "f"}]}), name)
            self.assertTrue(self.consistent(name, {}), name)

    def test_csv_and_numbered_text_are_checked(self):
        self.assertEqual({"inconsistent-csv-format", "inconsistent-txt1-format"},
                         {format_registry.inconsistency_issue_formats()[n] for n in ("CSV", "numberedText")})


if __name__ == "__main__":
    unittest.main()
