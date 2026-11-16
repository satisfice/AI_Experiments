#!/usr/bin/env python3
"""summarize.py's aggregation tables are flat dicts keyed by TrialKey, built in one place
(TrialKey.from_metadata / of_trial). Before 2026-11-16 quality issues were recorded under
the unabbreviated model name and read under the abbreviated one, so a date-stamped model
(claudehaiku4520251001) lost every item-level and per-file format issue from _quality.json.

Run (from experiments/AIOutputFormat):
    python -m unittest tests.test_trial_keys -v
"""

import sys
import unittest
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import generate_report  # noqa: E402
import set_report  # noqa: E402
import summarize  # noqa: E402
from config import abbreviate_model_name, summary_model_keys  # noqa: E402
from data_models import ItemCountKey, QualityContext, Trial, TrialKey  # noqa: E402
from trial_loading import update_aggregations_from_trial  # noqa: E402

DATED_MODEL = "claudehaiku4520251001"


def trial(iteration, item_issues=None, format_issues=None):
    metadata = {"model": DATED_MODEL, "temperature": None, "formatHardness": "soft", "experiment": "exp",
                "prompt": "animals", "formatStyle": "single lines", "cleanup": {"Lowercase": 3}}
    if item_issues:
        metadata["itemIssues"] = item_issues
    if format_issues:
        metadata["formatIssues"] = format_issues
    return Trial(filename=f"x-exp-animals-fs-{DATED_MODEL}-txx-{iteration:02d}.json", format="JSON",
                 extension=".json", items=["cat", "dog"], metadata=metadata)


class TrialKeyTests(unittest.TestCase):

    def test_key_abbreviates_model_and_stringifies_temperature(self):
        key = TrialKey.of_trial(trial(1))
        self.assertEqual(TrialKey("claudehaiku45", "None", "JSON", "soft", "exp", "animals"), key)
        self.assertEqual(ItemCountKey("claudehaiku45", "None", "JSON", "soft", "exp"), ItemCountKey.of(key))


class DatedModelIssuesTests(unittest.TestCase):
    """Issues recorded while loading trials are found when the quality output is built."""

    def test_item_and_format_issues_reach_the_quality_output(self):
        issue_types, quality, style_counts, item_counts, cleanup = summarize._initialize_issue_types_and_aggregations()
        state = summarize._create_aggregation_state(defaultdict(list), quality, style_counts, item_counts, cleanup,
                                                    summarize._build_format_aggregations())
        trials = [trial(1, item_issues={"trailing_punctuation": "cat."}, format_issues=["non-western-characters"]),
                  trial(2)]
        for t in trials:
            update_aggregations_from_trial(t, state)
        sets = summarize._group_trials_into_sets(trials)
        output = summarize._build_quality_issues_dict(sets, {}, state.format_style_counts, state.quality,
                                                      state.cleanup_rules_agg, issue_types, ["formatStyle", "codeblock"])
        prompt = output["claudehaiku45"]["None"]["JSON"]["soft"]["exp"]["animals"]
        self.assertEqual([{"instance": "cat.", "source": trials[0].filename}], prompt["trailing_punctuation"])
        self.assertEqual([trials[0].filename], [e["instance"] for e in prompt["non-western-characters"]])
        self.assertEqual({"single lines": 2, "non-western-characters": 1}, prompt["formatIssues"])
        self.assertEqual({"Lowercase": 2}, prompt["cleanupRules"])
        self.assertEqual([2, 2], state.item_count_stats[ItemCountKey("claudehaiku45", "None", "JSON", "soft", "exp")])


class AbbreviationTests(unittest.TestCase):
    """Only the 8-digit release date is removed, so a version written before it survives;
    readers still find summaries keyed by the pre-2026-11-16 abbreviation."""

    def test_only_the_date_is_removed(self):
        cases = {"claudehaiku4520251001": "claudehaiku45", "gpt41nano20250414": "gpt41nano",
                 "claude-3-5-haiku-20241022": "claude-3-5-haiku", "claudehaiku3520241022": "claudehaiku35",
                 "llama318b": "llama318b", "qwen3_8b": "qwen3_8b", "model12345678": "model12345678"}
        self.assertEqual(cases, {name: abbreviate_model_name(name) for name in cases})

    def test_summary_keys_current_then_legacy(self):
        self.assertEqual(["claudehaiku45", "claudehaiku"], summary_model_keys("claudehaiku4520251001"))
        self.assertEqual(["gpt41nano"], summary_model_keys("gpt41nano20250414"))

    @staticmethod
    def quality_for(model_key):
        return {model_key: {"None": {"JSON": {"soft": {"exp": {"animals": {"preamble_leak": [{"instance": "Here"}]}}}}}}}

    def test_set_report_reads_old_and_new_summaries(self):
        results = {".json": [{"filename": "f", "metadata": {"model": DATED_MODEL, "temperature": None, "format": "JSON",
                                                            "formatHardness": "soft", "experiment": "exp",
                                                            "prompt": "animals"}}]}
        for model_key in ("claudehaiku45", "claudehaiku"):
            sets = set_report.load_sets(results, self.quality_for(model_key), "exp")
            only = next(iter(sets.values()))
            self.assertEqual("claudehaiku45", only.key.model)
            self.assertIn("preamble_leak", only.quality, model_key)

    def test_html_report_reads_old_and_new_summaries(self):
        key = TrialKey(DATED_MODEL, "None", "JSON", "soft", "exp", "animals")
        for model_key in ("claudehaiku45", "claudehaiku"):
            issues, _ = generate_report.get_cleanup_data_for_trial_key(self.quality_for(model_key), key)
            self.assertTrue(issues, model_key)


class QualityContextTests(unittest.TestCase):

    def test_reading_creates_no_entries(self):
        quality = QualityContext()
        key = TrialKey("m", "None", "JSON", "soft", "exp", "animals")
        self.assertEqual({}, quality.issues(key))
        self.assertEqual("unknown", quality.source(key, "preamble_leak", "x", "unknown"))
        self.assertEqual(({}, {}), (dict(quality.output), dict(quality.instances)))

    def test_first_source_kept(self):
        quality = QualityContext()
        key = TrialKey("m", "None", "JSON", "soft", "exp", "animals")
        quality.record(key, "preamble_leak", "Here is", "a.json")
        quality.record(key, "preamble_leak", "Here is", "b.json")
        self.assertEqual("a.json", quality.source(key, "preamble_leak", "Here is"))

    def test_unknown_issue_type_rejected(self):
        quality = QualityContext(issue_types=frozenset({"preamble_leak"}))
        with self.assertRaisesRegex(ValueError, "Unknown quality issue type 'preamble_leek'"):
            quality.record(TrialKey("m", "None", "JSON", "soft", "exp", "animals"), "preamble_leek", "x", "a.json")


if __name__ == "__main__":
    unittest.main()
