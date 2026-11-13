#!/usr/bin/env python3
"""Tests for run conditions (run_conditions.py), the temperature fields summarize.py adds to
trials (call_records.py), the set report's temperature note, and reading Modelfile defaults
(ollama_service.modelfile_parameters). No Ollama or MongoDB is used.

Run (from experiments/AIOutputFormat):
    python -m unittest tests.test_run_conditions -v
"""

import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import call_records  # noqa: E402
import run_conditions  # noqa: E402
import set_report  # noqa: E402
from ollama_service import modelfile_parameters  # noqa: E402

QWEN_SHOW = {"parameters": 'repeat_penalty 1\nstop "<|im_start|>"\nstop "<|im_end|>"\ntemperature 0.6\ntop_k 20\ntop_p 0.95',
             "details": {"family": "qwen3", "parameter_size": "8.2B", "quantization_level": "Q4_K_M"},
             "model_info": {"qwen3.context_length": 40960}, "capabilities": ["completion", "thinking"]}


class ConfigTests(unittest.TestCase):

    def test_temperature_errors_keep_their_messages(self):
        from config import parse_temperature
        self.assertEqual((0.8, "08"), parse_temperature("08"))
        for value, start in (("01 08", "Temperature '01 08' contains spaces"),
                             ("x", "Temperature 'x' must be numeric"), ("25", "Temperature must be 00-20")):
            with self.assertRaises(ValueError) as caught:
                parse_temperature(value)
            self.assertTrue(str(caught.exception).startswith(start), str(caught.exception))

    def test_frozen_models_file_ignores_later_edits(self):
        import config
        with mock.patch.object(config, "_read_models_file", side_effect=[{"settings": {"max_output_tokens": 1}},
                                                                         {"settings": {"max_output_tokens": 2}}]):
            config.freeze_models_file()
            try:
                self.assertEqual(1, config.get_max_output_tokens())
                self.assertEqual(1, config.get_max_output_tokens())  # not re-read
            finally:
                config._frozen_models_file = None


class ModelfileTests(unittest.TestCase):

    def test_parameters_parsed(self):
        params = modelfile_parameters(QWEN_SHOW)
        self.assertEqual((0.6, 20, 0.95, 1), (params["temperature"], params["top_k"], params["top_p"],
                                              params["repeat_penalty"]))
        self.assertEqual(["<|im_start|>", "<|im_end|>"], params["stop"])


class ConditionTests(unittest.TestCase):

    def ollama_conditions(self):
        with mock.patch.object(run_conditions, "ollama_show", return_value=QWEN_SHOW), \
                mock.patch.object(run_conditions, "preload_model", return_value=3.2), \
                mock.patch.object(run_conditions, "ollama_loaded",
                                  return_value={"size": 100, "size_vram": 66, "context_length": 8192}), \
                mock.patch.object(run_conditions, "ollama_version", return_value="0.34.0"), \
                mock.patch.object(run_conditions, "ollama_digest", return_value="500a1f067a9f7826"):
            return run_conditions.model_conditions(run_conditions.ModelInRun("qwen38b", "qwen3:8b", [None], True))

    def test_local_model_conditions(self):
        c = self.ollama_conditions()
        self.assertEqual(("ollama", 0.6, 0.66, 3.2, 8192), (c["provider"], c["defaultTemperature"], c["gpuShare"],
                                                            c["loadSeconds"], c["numCtx"]))
        self.assertNotIn("stop", c["modelfileParameters"])
        self.assertEqual([], c["temperaturesSent"])

    def test_temperature_lines(self):
        self.assertIn("model's default applies (0.6, from the Ollama Modelfile)",
                      run_conditions.temperature_line(self.ollama_conditions()))
        claude = run_conditions.model_conditions(run_conditions.ModelInRun("haiku55", "claude-haiku-5-5", ["default"], False))
        self.assertIn("accepts none (filenames use txx)", run_conditions.temperature_line(claude))
        llama = run_conditions.model_conditions(run_conditions.ModelInRun("gpt41mini", "gpt-4.1-mini-2025-04-14", ["01", "08"], True))
        self.assertEqual("  Temperature: sent 0.1, 0.8", run_conditions.temperature_line(llama))

    def test_condition_lines_name_gpu_share(self):
        lines = run_conditions.condition_lines(self.ollama_conditions())
        self.assertTrue(any("66% on the GPU" in line for line in lines), lines)
        self.assertEqual([], run_conditions.condition_lines({}))


class TrialTemperatureTests(unittest.TestCase):

    def test_sent_and_default(self):
        self.assertEqual({"temperatureSource": "sent", "temperatureSent": 0.8},
                         call_records._temperature_fields({"temperature": 0.8}, None))
        self.assertEqual({"temperatureSource": "model default", "defaultTemperature": 0.6},
                         call_records._temperature_fields({"temperature": None}, {"defaultTemperature": 0.6}))

    def test_set_report_note(self):
        trials = [{"metadata": {"temperatureSource": "model default", "defaultTemperature": 0.6}}] * 2 + \
                 [{"metadata": {"temperatureSource": "model default"}}]
        trial_set = set_report.TrialSet(set_report.SetKey("qwen38b", "None", "JSON", "soft", "animals"), trials, {})
        self.assertEqual("- Temperature applied (trials): model default (value not reported) (1), "
                         "model default 0.6 (Modelfile) (2)", set_report.temperature_note(trial_set))


if __name__ == "__main__":
    unittest.main()
