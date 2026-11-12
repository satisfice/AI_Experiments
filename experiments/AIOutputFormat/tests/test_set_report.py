#!/usr/bin/env python3
"""Tests for set_report.py: rule grouping, tallies, measures, ranking and report assembly.

Run (from experiments/AIOutputFormat):
    python -m unittest tests.test_set_report -v
"""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import set_report as sr  # noqa: E402


BASE_METADATA = {"itemCount": 20, "responseComplete": True, "format": "JSON", "time": "2026-11-08 10:00:00",
                 "model": "m", "temperature": None, "formatHardness": "soft", "prompt": "animals",
                 "experiment": "exp", "formatStyle": "multiple lines"}


def trial(cleanup=None, items=("cat", "dog"), **metadata):
    """A results.json entry with just the fields set_report reads; metadata keywords
    override BASE_METADATA (e.g. itemCount=0, responseComplete=False, formatIssues=[...])."""
    meta = {**BASE_METADATA, "cleanup": cleanup or {}, **metadata}
    return {"filename": "f", "metadata": meta, "items": list(items)}


def trial_set(trials, model="m", temperature="None", quality=None):
    return sr.TrialSet(sr.SetKey(model, temperature, "JSON", "soft", "animals"), list(trials), quality or {})


class RuleGroupTests(unittest.TestCase):

    def test_known_groups(self):
        self.assertEqual(sr.classify_rule("Extract-From-LI-Tags", "HTML"), sr.EXPECTED)
        self.assertEqual(sr.classify_rule("Lowercase", "JSON"), sr.COSMETIC)
        self.assertEqual(sr.classify_rule("JSON-Truncated-Recovery", "JSON"), sr.REPAIR)
        self.assertEqual(sr.classify_rule("Non-Western-Characters", "text"), sr.NOT_COUNTED)

    def test_leading_numbers_are_expected_only_for_numbered_text(self):
        self.assertEqual(sr.classify_rule("Strip-Leading-Numbers", "numberedText"), sr.EXPECTED)
        self.assertEqual(sr.classify_rule("Strip-Leading-Numbers", "text"), sr.COSMETIC)

    def test_unlisted_tag_extraction_is_repair_and_other_rules_unclassified(self):
        self.assertEqual(sr.classify_rule("Extract-From-Response-Tags", "HTML"), sr.REPAIR)
        self.assertEqual(sr.classify_rule("Brand-New-Rule", "HTML"), sr.UNCLASSIFIED)

    def test_rule_name_drops_character_annotation(self):
        self.assertEqual(sr.rule_name("Strip-Invisible-Characters (U+FE00)"), "Strip-Invisible-Characters")
        self.assertEqual(sr.rule_name("Lowercase"), "Lowercase")

    def test_every_grouped_rule_is_in_one_group_only(self):
        groups = [sr.EXPECTED_RULES, sr.COSMETIC_RULES, sr.REPAIR_RULES, sr.NOT_COUNTED_RULES]
        total = sum(len(g) for g in groups)
        self.assertEqual(len(set().union(*groups)), total)


class TallyTests(unittest.TestCase):

    def test_trials_and_items_counted(self):
        s = trial_set([trial({"Strip-Quotes": 3, "Lowercase": True}), trial({"Strip-Quotes": 2}),
                       trial({"Strip-Quotes (\")": 1})])
        tallies = s.rule_tallies()
        self.assertEqual((tallies["Strip-Quotes"].trials, tallies["Strip-Quotes"].items), (3, 6))
        self.assertEqual((tallies["Lowercase"].trials, tallies["Lowercase"].items), (1, None))

    def test_pre_fix_trials_only_for_labelled_temperatures(self):
        old = trial(time="2026-11-01 09:00:00")
        self.assertEqual(trial_set([old, trial()], temperature="0.8").pre_fix_trials(), 1)
        self.assertEqual(trial_set([old], temperature="None").pre_fix_trials(), 0)


class MeasureTests(unittest.TestCase):

    def test_clean_trial(self):
        self.assertTrue(sr.is_clean(trial({"Lowercase": True})))
        self.assertFalse(sr.is_clean(trial({"JSON-Truncated-Recovery": True})))
        self.assertFalse(sr.is_clean(trial(responseComplete=False)))
        self.assertFalse(sr.is_clean(trial(formatIssues=["repetition-loop"])))
        self.assertFalse(sr.is_clean(trial(itemCount=0)))

    def test_rank_ties_and_direction(self):
        values = {"a": 10.0, "b": 5.0, "c": 5.0, "d": None}
        self.assertEqual(sr.rank_values(values, higher_is_better=False), {"b": 1, "c": 1, "a": 3})
        self.assertEqual(sr.rank_values(values, higher_is_better=True), {"a": 1, "b": 2, "c": 2})

    def test_reference_match_and_issue_rate(self):
        s = trial_set([trial(items=("cat", "zzz"))], quality={"preamble_leak": [{"instance": "x"}],
                                                               "consistentFormat": False})
        self.assertEqual(sr._reference_match([s], {"reference": {"cat"}}), 50.0)
        self.assertEqual(sr._issues_per_trial([s], {}), 1.0)
        self.assertEqual(sr._inconsistent_format_sets([s], {}), 100.0)


class LoadingTests(unittest.TestCase):

    def test_find_experiments_skips_logs_and_summaries(self):
        with tempfile.TemporaryDirectory() as folder:
            for name in ("20261108140127-exp-animals-fs-m-txx-01.json",
                         "20261108150000-exp-animals-fs-m-txx-02.csv",
                         "20261108150000-exp.log", "exp_20261109000000_results.json"):
                (Path(folder) / name).write_text("x")
            found = sr.find_experiments(Path(folder))
        self.assertEqual(list(found), ["exp"])
        self.assertEqual(sorted(found["exp"]), ["20261108140127", "20261108150000"])

    def test_load_sets_attaches_quality(self):
        quality = {"m": {"None": {"JSON": {"soft": {"exp": {"animals": {"consistentFormat": True}}}}}}}
        sets = sr.load_sets({".json": [trial(), trial()]}, quality, "exp")
        (only,) = sets.values()
        self.assertEqual(only.size, 2)
        self.assertEqual(only.quality, {"consistentFormat": True})


class ReportTests(unittest.TestCase):

    def test_report_contains_comparison_and_set_sections(self):
        s = trial_set([trial({"Lowercase": True, "JSON-Truncated-Recovery": True}), trial()],
                      quality={"preamble_leak": [{"instance": "Here | is", "source": "f.json"}]})
        ctx = {"experiment": "exp", "stamp": "20261108140127", "results_path": "r", "quality_path": "q",
               "reference": None}
        report = sr.build_report([s], ctx)
        self.assertIn("### All sets, aggregated per model", report)
        self.assertIn("| JSON-Truncated-Recovery | 1 / 2 | whole output |", report)
        self.assertIn("`Here \\| is` (f.json)", report)
        self.assertNotIn("In reference list", report)


if __name__ == "__main__":
    unittest.main()
