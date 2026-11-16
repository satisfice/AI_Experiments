#!/usr/bin/env python3
"""Summary output order does not depend on set iteration order: items whose sort keys tie
(same first word, or same text in another case) come out in one fixed order. Before
2026-11-16 ties came out in set order, which changes from run to run, so two summaries of
the same files could differ.

Run (from experiments/AIOutputFormat):
    python -m unittest tests.test_summary_order -v
"""

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import summarize  # noqa: E402
from data_models import TrialKey  # noqa: E402
from file_io import write_unique_source_items_file  # noqa: E402


class SourceItemsOrderTests(unittest.TestCase):

    def written(self, items):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "x_unique_source_items.txt"
            write_unique_source_items_file(items, path, verbose=False)
            return path.read_text(encoding="utf-8").splitlines()

    def test_same_first_word_sorted_by_whole_item(self):
        items = ["80. Aardvark", "Bat", "77. Aardvark", "aardvark"]
        expected = ["77. Aardvark", "80. Aardvark", "aardvark", "Bat"]
        self.assertEqual(expected, self.written(items))
        self.assertEqual(expected, self.written(list(reversed(items))))


class QualityInstanceOrderTests(unittest.TestCase):

    @staticmethod
    def instances(raw_items):
        key = TrialKey("m", "None", "JSON", "soft", "exp", "animals")
        issues = {"inconsistent_case": raw_items}
        path = [key.model, key.temperature, key.format, key.format_hardness, key.experiment, key.prompt]
        output, sources = issues, {"inconsistent_case": {}}
        for level in reversed(path):
            output, sources = {level: output}, {level: sources}
        ctx = SimpleNamespace(quality_issues_output=output, quality_issues_instances=sources,
                              issue_types=["inconsistent_case"])
        data = summarize._extract_quality_issues_for_prompt(key, ctx)
        return [entry["instance"] for entry in data["inconsistent_case"]]

    def test_case_variants_in_fixed_order(self):
        items = ["cat", "Dog", "Cat", "CAT"]
        expected = ["CAT", "Cat", "cat", "Dog"]
        self.assertEqual(expected, self.instances(items))
        self.assertEqual(expected, self.instances(list(reversed(items))))


if __name__ == "__main__":
    unittest.main()
