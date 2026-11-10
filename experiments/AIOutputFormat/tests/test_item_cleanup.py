#!/usr/bin/env python3
"""Tests for item_cleanup.clean_strip_invisible_chars (rule Strip-Invisible-Characters)
and its place in the general cleanup pipeline.

Real cases from results/: two VARIATION SELECTOR-1 (U+FE00) before 'dog' in a
claudeopus55 CSV, and 'croco' + SOFT HYPHEN (U+00AD) + 'dile' from gpt41nano.

Run (from experiments/AIOutputFormat):
    python -m unittest tests.test_item_cleanup -v
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from item_cleanup import clean_strip_invisible_chars  # noqa: E402
from process_single_file import process_and_track  # noqa: E402

VS1 = chr(0xFE00)
SOFT_HYPHEN = chr(0x00AD)
ZERO_WIDTH_SPACE = chr(0x200B)
BOM = chr(0xFEFF)


class StripInvisibleCharsTests(unittest.TestCase):
    """Invisible characters are removed wherever they occur, and reported."""

    def test_variation_selectors_before_item(self):
        items, cleanup = clean_strip_invisible_chars([VS1 + VS1 + "dog", "cat"])
        self.assertEqual(items, ["dog", "cat"])
        self.assertEqual(cleanup, "Strip-Invisible-Characters: 1 items (U+FE00)")

    def test_soft_hyphen_inside_item(self):
        items, _ = clean_strip_invisible_chars(["croco" + SOFT_HYPHEN + "dile"])
        self.assertEqual(items, ["crocodile"])

    def test_reports_every_code_point_removed(self):
        _, cleanup = clean_strip_invisible_chars([BOM + "eel", "ox" + ZERO_WIDTH_SPACE])
        self.assertEqual(cleanup, "Strip-Invisible-Characters: 2 items (U+200B U+FEFF)")

    def test_no_change_gives_no_cleanup(self):
        self.assertEqual(clean_strip_invisible_chars(["dog", "café"]), (["dog", "café"], None))


class PipelineTests(unittest.TestCase):
    """The rule runs in process_and_track for every format."""

    def test_csv_item_is_cleaned_and_recorded(self):
        items, _, metadata = process_and_track([VS1 + VS1 + "dog", "cat"], ".csv")
        self.assertEqual(items, ["dog", "cat"])
        self.assertIn("Strip-Invisible-Characters: 1 items (U+FE00)", metadata["processingCleanups"])


if __name__ == "__main__":
    unittest.main()
