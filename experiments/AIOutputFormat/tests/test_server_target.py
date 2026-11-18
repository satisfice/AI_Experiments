#!/usr/bin/env python3
"""The target folder in the web front-ends: experiment_server.py passes it to experiment.py
as --target, lists existing experiments from it and rejects a file; both servers resolve it
with cli_helpers.resolve_target. No experiment is run.

Run (from experiments/AIOutputFormat):
    python -m unittest tests.test_server_target -v
"""

import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import experiment_server  # noqa: E402
import summarize_server  # noqa: E402
from cli_helpers import PROJECT_DIR, resolve_target  # noqa: E402

FORM = {"models": ["llama318b"], "formats": ["json"], "prompts": ["animals.prompt"], "experiments": ["exp"],
        "iterations": 1, "hardness": ["soft"]}


def command(**form):
    return experiment_server.build_command(experiment_server.normalize_params({**FORM, **form}))


class ResolveTargetTests(unittest.TestCase):

    def test_relative_absolute_and_default(self):
        self.assertEqual(PROJECT_DIR / "results", resolve_target(""))
        self.assertEqual(PROJECT_DIR / "results", resolve_target(None))
        self.assertEqual(PROJECT_DIR / ".scratch" / "checks", resolve_target(" .scratch/checks "))
        absolute = Path(tempfile.gettempdir()).resolve()
        self.assertEqual(absolute, resolve_target(str(absolute)))

    def test_both_servers_share_it(self):
        self.assertIs(resolve_target, experiment_server.resolve_target)
        self.assertIs(resolve_target, summarize_server.resolve_target)


class ExperimentServerTargetTests(unittest.TestCase):

    def test_command_carries_target_unless_default(self):
        self.assertEqual(["--target", "checks"], command(target="checks")[-2:])
        for default in ("", "results", "results/"):
            self.assertNotIn("--target", command(target=default), default)

    def test_target_that_is_a_file_is_rejected(self):
        error = experiment_server.validate_params(experiment_server.normalize_params({**FORM, "target": "README.md"}))
        self.assertIn("is a file", error or "")
        self.assertIsNone(experiment_server._validate_target("not-created-yet"))

    def test_options_list_experiments_from_the_target(self):
        folder = Path(tempfile.mkdtemp(prefix="target_test_"))
        try:
            (folder / "20260101000000-myexp-animals-fs-llama318b-t01-01.txt").write_text("cat\n", encoding="utf-8")
            client = experiment_server.app.test_client()
            data = client.get("/api/options", query_string={"target": str(folder)}).get_json()
            self.assertEqual(["myexp"], data["existing_experiments"])
            self.assertTrue(data["target_exists"])
            missing = client.get("/api/options", query_string={"target": str(folder / "new")}).get_json()
            self.assertEqual(([], False), (missing["existing_experiments"], missing["target_exists"]))
        finally:
            shutil.rmtree(folder)


if __name__ == "__main__":
    unittest.main()
