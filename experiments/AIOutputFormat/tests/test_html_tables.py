#!/usr/bin/env python3
"""Tests for HTML table parsing (html_parser._try_table_cells) and for line-break
escaping in items files (file_io.escape_line_breaks).

Before the table path existed, <table>/<tr>/<td> were unrecognized tags: the
invalid-tag fallback made one multi-line item per <tr> plus one per <td>, so
every animal was counted twice and row items spilled over several lines of
_unique_items.txt.

Run (from experiments/AIOutputFormat):
    python -m unittest tests.test_html_tables -v
"""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from file_io import escape_line_breaks, write_unique_items_file  # noqa: E402
from html_parser import parse_html  # noqa: E402

# Shape of results/20261107104609-animals_2611-animals-fs-llama318b-t08-15.html
TABLE = """<table>
  <tr>
    <td>Lion</td>
    <td>Elephant</td>
  </tr>
  <tr>
    <td>Kangaroo</td>
    <td>Penguin</td>
  </tr>
</table>"""


class HtmlTableTests(unittest.TestCase):
    """One item per table cell, no row items, no invalid-tag issues."""

    def test_one_item_per_cell(self):
        items, cleanups, issues = parse_html(TABLE)
        self.assertEqual(items, ["Lion", "Elephant", "Kangaroo", "Penguin"])
        self.assertEqual(cleanups, ["Extract-From-Table-Tags", "Extract-From-TR-Tags",
                                    "Extract-From-TD-Tags"])
        self.assertEqual(issues, [])

    def test_header_cell_is_an_item(self):
        html = "<table><thead><tr><th>Animal</th></tr></thead>" \
               "<tbody><tr><td>Lion</td></tr></tbody></table>"
        items, cleanups, _ = parse_html(html)
        self.assertEqual(items, ["Animal", "Lion"])
        self.assertEqual(cleanups[-1], "Extract-From-TH-Tags")

    def test_bold_inside_cells_still_uses_table_path(self):
        items, cleanups, issues = parse_html("<table><tr><td><b>Lion</b></td><td><b>Tiger</b></td></tr></table>")
        self.assertEqual(items, ["Lion", "Tiger"])
        self.assertNotIn("HTML_Only_Bold_Tags", issues)

    def test_lists_still_take_priority(self):
        items, _, _ = parse_html("<ul><li>Lion</li></ul><table><tr><td>Tiger</td></tr></table>")
        self.assertEqual(items, ["Lion"])


class EscapeLineBreaksTests(unittest.TestCase):
    """Items files hold exactly one item per line."""

    def test_escapes_newline_and_carriage_return(self):
        self.assertEqual(escape_line_breaks("lion\r\n    tiger"), "lion\\r\\n    tiger")

    def test_unique_items_file_has_one_line_per_item(self):
        consolidated = {".html": [{"items": ["lion\n    tiger", "bear"]}]}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "x_unique_items.txt"
            write_unique_items_file(consolidated, path, verbose=False)
            lines = path.read_text(encoding="utf-8").splitlines()
        self.assertEqual(lines, ["bear", "lion\\n    tiger"])


if __name__ == "__main__":
    unittest.main()
