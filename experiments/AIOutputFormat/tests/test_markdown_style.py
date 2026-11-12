#!/usr/bin/env python3
"""Tests for format_detection's markdown style detection (formatStyle for .md outputs).

Before 2026-11-12 every markdown output was "unknown". Styles now come from the kinds
of line in the response, so trials in a set that structure the list differently get
different styles and summarize.py's format-consistency check can see it.

Run (from experiments/AIOutputFormat):
    python -m unittest tests.test_markdown_style -v
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from format_detection import detect_format_style  # noqa: E402

FENCE = "```"


def md_style(content):
    return detect_format_style(content, ".md")


class SingleKindTests(unittest.TestCase):

    def test_bulleted_list(self):
        self.assertEqual(md_style("- Dog\n- Cat\n* Eel\n+ Ox"), "bulleted list")

    def test_numbered_list(self):
        self.assertEqual(md_style("1. Dog\n2. Cat\n10) Eel"), "numbered list")

    def test_plain_lines(self):
        self.assertEqual(md_style("Dog\nCat\n"), "plain lines")

    def test_bold_lines(self):
        self.assertEqual(md_style("**Dog**\n**Cat**"), "bold lines")

    def test_empty(self):
        self.assertEqual(md_style("  \n"), "empty")


class MixedAndFencedTests(unittest.TestCase):

    def test_preamble_before_list_is_mixed(self):
        self.assertEqual(md_style("Here is a list:\n\n1. Dog\n2. Cat"), "mixed (numbered, plain)")

    def test_header_and_list_is_mixed(self):
        self.assertEqual(md_style("# Animals\n- Dog\n- Cat"), "mixed (bulleted, header)")

    def test_fenced_list_reports_inner_style(self):
        self.assertEqual(md_style(f"{FENCE}markdown\n- Dog\n- Cat\n{FENCE}"), "bulleted list in markdown backticks")

    def test_unbalanced_fence_shows_as_fence_line(self):
        self.assertEqual(md_style(f"{FENCE}markdown\n- Dog\n- Cat"), "mixed (bulleted, fence)")


if __name__ == "__main__":
    unittest.main()
