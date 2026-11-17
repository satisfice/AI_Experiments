#!/usr/bin/env python3
"""Tests for hard_spec.py: each format's hard specification (formats.json hard_spec), a
response that meets it, and responses breaching each requirement. Also: when the format is
missing altogether only capitalization and fences are judged, and soft trials are not
checked at all.

Run (from experiments/AIOutputFormat):
    python -m unittest tests.test_hard_spec -v
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import trial_loading  # noqa: E402
from hard_spec import CHECKS, HardSpecTrial, hard_spec_breaches, hard_spec_for  # noqa: E402

GOOD = {
    ".txt": ("lion\ntiger\nzebra", ["lion", "tiger", "zebra"], set()),
    ".txt1": ("1. lion\n2. tiger\n3. zebra", ["1. lion", "2. tiger", "3. zebra"], {"Strip-Leading-Numbers"}),
    ".md": ("- lion\n- tiger\n- zebra", ["lion", "tiger", "zebra"], set()),
    ".json": ('```json\n{\n  "items": [\n    "lion",\n    "tiger",\n    "zebra"\n  ]\n}\n```', ["lion", "tiger", "zebra"],
              {"Extract-from-Codefence-Markdown"}),
    ".yml": ("```yaml\n- lion\n- tiger\n- zebra\n```", ["lion", "tiger", "zebra"], {"Extract-from-Codefence-Markdown"}),
    ".csv": ("```csv\nlion,tiger,zebra\n```", ["lion", "tiger", "zebra"], {"Extract-from-Codefence-Markdown"}),
    ".html": ("```html\n<html>\n<body>\n<ul>\n<li>lion</li>\n<li>tiger</li>\n<li>zebra</li>\n</ul>\n</body>\n</html>\n```",
              ["lion", "tiger", "zebra"],
              {"Extract-from-Codefence-Markdown", "Extract-From-HTML-Tags", "Extract-From-Body-Tags",
               "Extract-From-UL-Tags", "Extract-From-LI-Tags"}),
}


def breaches(ext, content, items, cleanups=frozenset()):
    return hard_spec_breaches(HardSpecTrial(content, list(items), set(cleanups), set(), hard_spec_for(ext)))


class HardSpecTests(unittest.TestCase):

    def test_every_format_has_a_spec_and_good_output_passes(self):
        for ext, (content, items, cleanups) in GOOD.items():
            self.assertTrue(hard_spec_for(ext), ext)
            self.assertEqual([], breaches(ext, content, items, cleanups), ext)

    def test_capitalized(self):
        self.assertEqual(["hard-spec-capitalized"], breaches(".txt", "Lion\ntiger", ["Lion", "tiger"], {"Lowercase"}))

    def test_fences(self):
        self.assertEqual(["hard-spec-missing-fence"], breaches(".csv", "lion,tiger", ["lion", "tiger"]))
        self.assertIn("hard-spec-missing-fence", breaches(".json", '```\n{"items": ["lion"]}\n```', ["lion"]))  # no language
        self.assertEqual(["hard-spec-unwanted-fence"], breaches(".md", "```\n- lion\n- tiger\n```", ["lion", "tiger"]))

    def test_layout(self):
        self.assertIn("hard-spec-items-share-lines", breaches(".txt", "lion, tiger, zebra", ["lion", "tiger", "zebra"]))
        self.assertIn("hard-spec-items-share-lines",
                      breaches(".json", '```json\n{"items": ["lion", "tiger", "zebra"]}\n```', ["lion", "tiger", "zebra"]))
        self.assertIn("hard-spec-items-share-lines",
                      breaches(".html", "```html\n<html><body><ul>\n<li>lion</li><li>tiger</li>\n</ul></body></html>\n```",
                               ["lion", "tiger"], GOOD[".html"][2]))
        self.assertEqual(["hard-spec-multiple-lines"], breaches(".csv", "```csv\nlion\ntiger\n```", ["lion", "tiger"]))
        self.assertEqual(["hard-spec-trailing-comma"], breaches(".csv", "```csv\nlion,tiger,\n```", ["lion", "tiger"]))

    def test_markers(self):
        self.assertEqual(["hard-spec-unwanted-markers"], breaches(".txt", "1. lion\n2. tiger", ["1. lion", "2. tiger"]))
        self.assertEqual(["hard-spec-wrong-markers"], breaches(".txt1", "1) lion\n2) tiger", ["1) lion", "2) tiger"]))
        self.assertEqual(["hard-spec-wrong-markers"], breaches(".md", "* lion\n* tiger", ["lion", "tiger"]))
        self.assertEqual([], breaches(".yml", "```yaml\nanimals:\n- lion\n- tiger\n```", ["lion", "tiger"]))  # key line allowed
        html_numbered = GOOD[".html"][2] | {"HTML-Numbered-List-Stripping"}
        self.assertEqual(["hard-spec-unwanted-markers"], breaches(".html", GOOD[".html"][0], ["lion", "tiger", "zebra"], html_numbered))

    def test_structure_and_shape(self):
        ol = (GOOD[".html"][2] - {"Extract-From-UL-Tags"}) | {"Extract-From-OL-Tags"}
        self.assertEqual(["hard-spec-wrong-structure"], breaches(".html", GOOD[".html"][0], ["lion", "tiger", "zebra"], ol))
        self.assertEqual(["hard-spec-wrong-json-shape"],
                         breaches(".json", '```json\n[\n  "lion",\n  "tiger"\n]\n```', ["lion", "tiger"]))

    def test_missing_format_judges_only_capitals_and_fences(self):
        trial = HardSpecTrial("Lion\nTiger", ["Lion", "Tiger"], {"Lowercase", "HTML-PlainText-Fallback"},
                              {"html-no-markup"}, hard_spec_for(".html"))
        found = hard_spec_breaches(trial)
        self.assertEqual(["hard-spec-capitalized", "hard-spec-missing-fence"], found)

    def test_every_check_is_registered(self):
        from issue_registry import ISSUE_TYPES
        self.assertEqual(set(), set(CHECKS) - set(ISSUE_TYPES))


class TrialLoadingTests(unittest.TestCase):

    def test_only_hard_trials_are_checked(self):
        for hardness, expected in (("hard", ["hard-spec-missing-fence"]), ("soft", None)):
            metadata = {"formatHardness": hardness}
            trial_loading._add_hard_spec_issues(metadata, "lion,tiger", ".csv", ["lion", "tiger"])
            self.assertEqual(expected, metadata.get("formatIssues"), hardness)

    def test_yaml_without_markup_is_a_missing_format(self):
        from yaml_parser import parse_yaml
        items, cleanups, issues = parse_yaml("lion\ntiger\nzebra")
        self.assertEqual((["lion", "tiger", "zebra"], ["yaml-no-markup"]), (items, issues))
        self.assertIn("YAML-Plain-Text-Detection", cleanups)


if __name__ == "__main__":
    unittest.main()
