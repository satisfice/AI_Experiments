#!/usr/bin/env python3
"""summarize.py's temperature and experiment filters: the interactive menu lists every
temperature (model default included, values shown plainly) and its answers
are applied; several experiments and temperatures can be chosen, on the command line, in the
menu and in the web front end. Before 2026-11-17 the menu's temperature choice was ignored,
txx trials were not listed, and several experiments silently meant all.

Run (from experiments/AIOutputFormat):
    python -m unittest tests.test_temperature_filters -v
"""

import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from click.testing import CliRunner

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import summarize  # noqa: E402
import summarize_server  # noqa: E402
import trial_loading  # noqa: E402
from cli_helpers import normalize_temperature_filter, temperature_choices  # noqa: E402

FILES = ["20260228155420-expa-animals-fs-gpt41nano-t08-01.txt",     # before the temperature fix
         "20261110120000-expa-animals-fs-gpt41nano-t08-01.txt",
         "20261110120000-expb-animals-fs-gpt41nano-t01-01.txt",
         "20261110120000-expb-animals-fs-claudehaiku55-txx-01.txt"]


class FolderTestCase(unittest.TestCase):

    def setUp(self):
        self.folder = Path(tempfile.mkdtemp(prefix="temperature_test_"))
        for name in FILES:
            (self.folder / name).write_text("cat\n", encoding="utf-8")

    def tearDown(self):
        shutil.rmtree(self.folder)


class TemperatureValueTests(FolderTestCase):

    def test_spellings(self):
        cases = {"08": "0.8", "0.8": "0.8", "0.80": "0.8", "10": "1.0", "default": "default", "txx": "default",
                 "xx": "default", "None": "default"}
        self.assertEqual(cases, {text: normalize_temperature_filter(text) for text in cases})
        with self.assertRaises(ValueError):
            normalize_temperature_filter("warm")

    def test_choices_list_values_plainly_then_default(self):
        # 0.8 has a file from before 2026-11-05; the menu does not annotate it (set_report.py warns instead)
        choices = temperature_choices(self.folder)
        self.assertEqual(["0.1", "0.8", "default"], [c.value for c in choices])
        labels = {c.value: c.label for c in choices}
        self.assertEqual("0.1", labels["0.1"])
        self.assertEqual("0.8", labels["0.8"])
        self.assertIn("model default", labels["default"])


class FilterTests(unittest.TestCase):

    def test_temperature_filter(self):
        check = trial_loading._check_temperature_filter
        self.assertTrue(check({"temperature": None}, ("default",)))
        self.assertFalse(check({"temperature": 0.8}, ("default",)))
        self.assertTrue(check({"temperature": 0.8}, ("0.1", "0.8")))
        self.assertTrue(check({"temperature": 0.8}, ()))

    def test_several_experiments(self):
        check = trial_loading._check_experiment_filter
        self.assertTrue(check({"experiment": "expb"}, ("expa", "expb")))
        self.assertFalse(check({"experiment": "expc"}, ("expa", "expb")))
        self.assertTrue(check({"experiment": "expc"}, ()))


class InteractiveMenuTests(FolderTestCase):

    def test_answers_are_applied(self):
        # experiments 1 and 2, exclude nothing (Enter), temperature 3 (model default)
        with mock.patch.object(summarize.click, "prompt", side_effect=["1 2", "", "3"]), \
                mock.patch.object(summarize.click, "echo") as echo:
            filters = summarize._run_interactive_mode(self.folder)
        self.assertEqual({"experiments": ("expa", "expb"), "temperatures": ("default",)}, filters)
        shown = "\n".join(str(c.args[0]) for c in echo.call_args_list if c.args)
        self.assertIn("model default (txx", shown)
        self.assertIn("0. or Enter: include all temperatures", shown)
        self.assertNotIn("none/skip", shown)

    def test_bad_temperature_option(self):
        result = CliRunner().invoke(summarize.main, ["--temperature", "warm", "--no-prompt", "-t", str(self.folder)])
        self.assertEqual(2, result.exit_code)
        self.assertIn("'default'", result.output)


class SummarizeServerTests(unittest.TestCase):

    def test_command_passes_every_selection(self):
        run = mock.MagicMock(return_value=mock.Mock(returncode=0, stdout="", stderr=""))
        with mock.patch.object(summarize_server.subprocess, "run", run):
            summarize_server.app.test_client().post("/api/summarize", json={
                "experiments": ["expa", "expb"], "temperatures": ["0.8", "default"], "target": "results"})
        command = run.call_args.args[0]
        self.assertEqual(["expa", "expb"], [command[i + 1] for i, a in enumerate(command) if a == "--experiment"])
        self.assertEqual(["0.8", "default"], [command[i + 1] for i, a in enumerate(command) if a == "--temperature"])


if __name__ == "__main__":
    unittest.main()
