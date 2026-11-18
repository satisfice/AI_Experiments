#!/usr/bin/env python3
"""Characterization tests for experiment.py.

Each test runs the real experiment.py CLI end-to-end inside a temporary folder,
with model calls replaced by a deterministic fake (no network, no API cost).
The complete observable result -- console output, every file written under
results/, and the saved .experiment_last_run.json -- is compared against a
recorded snapshot in tests/snapshots/. Any behaviour change makes a test fail.

Run (from experiments/AIOutputFormat):
    python -m unittest discover -s tests -v

Re-record snapshots after an INTENDED behaviour change:
    UPDATE_SNAPSHOTS=1 python -m unittest discover -s tests
    (PowerShell: $env:UPDATE_SNAPSHOTS=1; python -m unittest discover -s tests)
"""

import json
import logging
import os
import re
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from click.testing import CliRunner

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

import experiment  # noqa: E402
from providers import ModelResponse, Usage  # noqa: E402
import run_manifest  # noqa: E402

SNAPSHOT_DIR = Path(__file__).resolve().parent / "snapshots"
UPDATE = os.environ.get("UPDATE_SNAPSHOTS") == "1"

# Patch targets, kept in one place so the refactor only has to update this table
# when a function moves to another module.
PATCH_GENERATE = "experiment.generate"
PATCH_TIMESTAMP = "experiment.get_first_iteration_timestamp"
PATCH_ACCESS = "model_checks.check_model_access_times"
PATCH_OLLAMA_START = "model_checks.ensure_ollama_running"
PATCH_REINIT = "experiment.reinitialize_ollama_model"
PATCH_CALL_LOG = "experiment.ensure_call_log"   # MongoDB check; the fake generate records nothing
PATCH_LOCAL_CHECK = "model_checks.check_local_models"  # asks Ollama about each local model
PATCH_CONDITIONS = "experiment.record_model_conditions"  # loads local models, writes to MongoDB

OLLAMA_MODEL = "llama318b"   # ollama provider, supports temperature
CLOUD_MODEL = "haiku"        # anthropic provider, no temperature support

# Volatile text in console output, replaced before comparing.
VOLATILE_PATTERNS = [
    (re.compile(r"\[\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\]"), "[<TIME>]"),             # utils.format_error
    (re.compile(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3}"), "<LOGTIME>"),           # logging asctime
    (re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d+"), "<ISOTIME>"),            # saved run-config timestamp
    (re.compile(r"runs/\d{14}(-\d+)?\."), "runs/<RUNID>."),                       # run manifest / progress log
    (re.compile(r"^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d ", re.M), "<TIME> "),           # progress log line time
]

def fake_output(model_name: str, prompt: str, temperature=None) -> str:
    """Deterministic model response recording the temperature actually received;
    non-ASCII for JSON prompts to exercise that path."""
    lines = ["cat", "dog", f"model={model_name}", f"prompt_chars={len(prompt)}", f"temperature={temperature!r}"]
    if "JSON" in prompt:
        lines.append("caf\u00e9")
    return "\n".join(lines)


class FakeModels:
    """Stand-in for providers.generate with scriptable failures."""

    def __init__(self, timeout_models=(), error_on_calls=(), interrupt_on_call=None, missing_models=()):
        self.timeout_models = set(timeout_models)
        self.missing_models = set(missing_models)  # models that answer 404 (not installed / misnamed)
        self.error_on_calls = set(error_on_calls)  # 1-based call numbers that raise ValueError
        self.interrupt_on_call = interrupt_on_call  # 1-based call number that raises KeyboardInterrupt (Ctrl-C)
        self.calls = 0
        self.log_metas = []  # options.log_meta of every call, in order (what the call log would record)

    def generate(self, model_name, prompt, provider=None, options=None):
        temperature = options.temperature if options else None
        self.log_metas.append(dict(options.log_meta) if options else {})
        self.calls += 1
        self.raise_scripted_failure(model_name)
        text = fake_output(model_name, prompt, temperature)
        return ModelResponse(text, usage=Usage(input_tokens=len(prompt), output_tokens=len(text)),
                             provider_usage={"fake_prompt_chars": len(prompt)})

    def raise_scripted_failure(self, model_name):
        """Raise this call's scripted failure, if any: Ctrl-C, timeout, 404, or another error
        (checked in that order)."""
        failure = self.call_failure() or self.model_failure(model_name)
        if failure:
            raise failure

    def call_failure(self):
        """The Ctrl-C scripted for this call number, if any."""
        if self.calls == self.interrupt_on_call:
            return KeyboardInterrupt()
        return None

    def model_failure(self, model_name):
        """The failure scripted for this model (timeout, then 404), else this call's ValueError."""
        resolved = {experiment.resolve_model_name(m) for m in self.timeout_models}
        if any(model_name.startswith(name) for name in resolved):
            return TimeoutError("fake timeout")
        if model_name in {experiment.resolve_model_name(m) for m in self.missing_models}:
            return experiment.ModelNotFound(f"Ollama returned HTTP 404 for {model_name}: model not found")
        if self.calls in self.error_on_calls:
            return ValueError(f"fake error on call {self.calls}")
        return None


class ExperimentCharacterizationTest(unittest.TestCase):
    """End-to-end snapshot tests for experiment.main."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="experiment_test_"))
        self.old_cwd = os.getcwd()
        os.chdir(self.tmp)
        (self.tmp / "results").mkdir()
        (self.tmp / "p1.prompt").write_text("List some animals.", encoding="utf-8")
        (self.tmp / "p2.prompt").write_text("List some random animals, please.", encoding="utf-8")
        self.ts_counter = 0

    def tearDown(self):
        root = logging.getLogger()
        for handler in list(root.handlers):  # release experiment_run.log so the folder can be deleted
            handler.close()
            root.removeHandler(handler)
        os.chdir(self.old_cwd)
        shutil.rmtree(self.tmp, ignore_errors=True)

    # ----- helpers -----

    def next_timestamp(self):
        self.ts_counter += 1
        return f"20260101{self.ts_counter:06d}"

    def run_cli(self, args, fake=None, unavailable=(), user_input=None):
        """Invoke experiment.main with all external effects faked; return console output."""
        fake = fake or FakeModels()

        def access_times(models):
            return {m: (None if m in unavailable else 0.1) for m in models}

        with mock.patch(PATCH_GENERATE, side_effect=fake.generate), \
                mock.patch(PATCH_TIMESTAMP, side_effect=self.next_timestamp), \
                mock.patch(PATCH_ACCESS, side_effect=access_times), \
                mock.patch(PATCH_OLLAMA_START, return_value=True), \
                mock.patch(PATCH_REINIT, return_value=True), \
                mock.patch(PATCH_CALL_LOG, return_value=None), \
                mock.patch(PATCH_LOCAL_CHECK, return_value=None), \
                mock.patch(PATCH_CONDITIONS, return_value={}):
            result = CliRunner().invoke(experiment.main, args, input=user_input, catch_exceptions=False)
        return f"exit={result.exit_code}\n{result.output}"

    def observed_state(self, outputs):
        """Everything a run leaves behind, normalized for comparison."""
        files = {}
        for path in sorted((self.tmp / "results").rglob("*")):
            if path.is_file():
                files[path.relative_to(self.tmp).as_posix()] = path.read_text(encoding="utf-8")
        return {"console": [self.normalize(o) for o in outputs], "files": files, "last_run": self.observed_last_run(),
                "runs": self.observed_runs()}

    def observed_last_run(self):
        """The saved .experiment_last_run.json without its start/finish times; manifest path normalized."""
        last_run_file = self.tmp / ".experiment_last_run.json"
        if not last_run_file.exists():
            return None
        last_run = json.loads(last_run_file.read_text(encoding="utf-8"))
        last_run.pop("timestamp", None)
        last_run.pop("finished", None)
        if last_run.get("manifest"):
            last_run["manifest"] = "\n".join(self.normalize(last_run["manifest"]))
        return last_run

    @staticmethod
    def run_order(manifest_path):
        """Sort key putting runs in start order. Runs started within one second are
        YYYYMMDDHHMMSS, YYYYMMDDHHMMSS-2, ... (run_manifest.new_run_id); a plain name sort
        would put "-2.manifest.json" before ".manifest.json"."""
        base, _, suffix = manifest_path.name.split(".")[0].partition("-")
        return base, int(suffix or 1)

    def observed_runs(self):
        """Each run's manifest items (id, present_at_start) and progress log, in start order."""
        runs = {}
        manifests = sorted((self.tmp / "runs").glob("*.manifest.json"), key=self.run_order)
        for n, manifest_path in enumerate(manifests, 1):
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            log_path = self.tmp / manifest["progress_log"]
            runs[f"run{n}"] = {
                "items": [[item["id"], item["present_at_start"]] for item in manifest["items"]],
                "progress_log": self.normalize(log_path.read_text(encoding="utf-8")),
            }
        return runs

    @staticmethod
    def normalize(text):
        text = text.replace("\\", "/").replace(str(Path.cwd()).replace("\\", "/"), "<TMP>")
        for pattern, replacement in VOLATILE_PATTERNS:
            text = pattern.sub(replacement, text)
        return ExperimentCharacterizationTest.collapse_tracebacks(text.splitlines())

    @staticmethod
    def collapse_tracebacks(lines):
        """Keep a traceback's header and final exception line; drop the frames.

        Frame lines carry source line numbers and code, which change whenever
        code is moved -- not an observable behaviour change.
        """
        kept, in_traceback = [], False
        for line in lines:
            if line.startswith("Traceback (most recent call last):"):
                in_traceback = True
                kept.append(line)
            elif in_traceback and ExperimentCharacterizationTest.is_frame_line(line):
                continue
            else:
                in_traceback = False
                kept.append(line)
        return kept

    @staticmethod
    def is_frame_line(line):
        """Traceback frame/code lines are indented (or blank)."""
        return line.startswith(" ") or not line.strip()

    def assert_snapshot(self, name, outputs):
        state = self.observed_state(outputs)
        snapshot = SNAPSHOT_DIR / f"{name}.json"
        if UPDATE or not snapshot.exists():
            SNAPSHOT_DIR.mkdir(exist_ok=True)
            snapshot.write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            if not UPDATE:
                self.fail(f"Snapshot {snapshot.name} did not exist; recorded it. Re-run to verify.")
            return
        expected = json.loads(snapshot.read_text(encoding="utf-8"))
        self.maxDiff = None
        self.assertEqual(expected["console"], state["console"], f"console output differs from {snapshot.name}")
        self.assertEqual(sorted(expected["files"]), sorted(state["files"]), f"set of files differs from {snapshot.name}")
        self.assertEqual(expected["files"], state["files"], f"file contents differ from {snapshot.name}")
        self.assertEqual(expected["last_run"], state["last_run"], f"saved run config differs from {snapshot.name}")
        self.assertEqual(expected.get("runs"), state["runs"], f"run manifest/progress log differ from {snapshot.name}")

    DEFAULT_ARGS = dict(models=(OLLAMA_MODEL, CLOUD_MODEL), formats=("json", "txt"),
                        prompts=("p1.prompt", "p2.prompt"), experiments=("e1",), temps=("01", "08"),
                        iterations=2, hardness="soft", extra=("--yes",))

    @classmethod
    def args(cls, **overrides):
        """experiment.py arguments: DEFAULT_ARGS with any keyword overridden."""
        a = {**cls.DEFAULT_ARGS, **overrides}
        out = []
        for flag, key in (("-m", "models"), ("-f", "formats"), ("-p", "prompts"), ("-e", "experiments"), ("-t", "temps")):
            for v in a[key]:
                out += [flag, v]
        out += ["-i", str(a["iterations"])]
        for hardness in ([a["hardness"]] if isinstance(a["hardness"], str) else a["hardness"]):
            out += ["--format-hardness", hardness]
        return out + list(a["extra"])

    # ----- scenarios -----

    def test_full_matrix(self):
        """2 models (one without temperature support) x 2 formats x 2 prompts x 2 temps x 2 iterations."""
        self.assert_snapshot("full_matrix", [self.run_cli(self.args())])

    def test_debug_logging(self):
        """--debug: locks the order and text of every log line, including a resume and a timeout."""
        first = self.run_cli(self.args(iterations=1, extra=("--yes", "--debug")))
        second = self.run_cli(self.args(iterations=2, extra=("--yes", "--debug")),
                              fake=FakeModels(timeout_models=[OLLAMA_MODEL]))
        self.assert_snapshot("debug_logging", [first, second])

    def test_two_experiments_hard_all_formats(self):
        out = self.run_cli(self.args(models=(OLLAMA_MODEL,), formats=("all",), prompts=("p1.prompt",),
                                     experiments=("e1", "e2"), temps=("05",), iterations=1, hardness="hard"))
        self.assert_snapshot("two_experiments_hard_all_formats", [out])

    def test_both_hardness_values(self):
        """--format-hardness given twice (hard first): one run makes fs and fh outputs, soft
        before hard for each prompt, saves both, and a repeat run resumes with nothing to do."""
        both = dict(models=(OLLAMA_MODEL,), formats=("json", "txt"), prompts=("p1.prompt", "p2.prompt"),
                    temps=("01",), iterations=1, hardness=("hard", "soft"))
        self.run_cli(self.args(**both))
        outputs = self.output_names()
        self.assertEqual(8, len(outputs), outputs)  # 2 prompts x 2 hardness x 2 formats
        self.assertEqual(4, len(self.output_names("-fs-")))
        self.assertEqual(4, len(self.output_names("-fh-")))
        last_run = json.loads((self.tmp / ".experiment_last_run.json").read_text(encoding="utf-8"))
        self.assertEqual(["soft", "hard"], last_run["format_hardness"])
        manifest = json.loads(next((self.tmp / "runs").glob("*.manifest.json")).read_text(encoding="utf-8"))
        codes = [item["hardness_code"] for item in manifest["items"]]
        self.assertEqual(["fs", "fs", "fh", "fh"] * 2, codes)  # per prompt: soft formats, then hard
        soft, hard = self.output_names("-p1-fs-")[0], self.output_names("-p1-fh-")[0]
        self.assertNotEqual(self.result_text(soft), self.result_text(hard), "soft and hard outputs got the same prompt")
        self.run_cli(self.args(**both))
        self.assertEqual(outputs, self.output_names(), "a repeat run should find nothing left to generate")

    def output_names(self, containing=""):
        """Sorted names of the output files in results/ (logs excluded) whose name contains the text."""
        return sorted(p.name for p in (self.tmp / "results").glob(f"*{containing}*.*") if p.suffix != ".log")

    def result_text(self, name):
        return (self.tmp / "results" / name).read_text(encoding="utf-8")

    def test_legacy_single_hardness_string(self):
        """A last-run file from before 2026-11-09 holds format_hardness as one string."""
        series = list(experiment.iter_series({"model": [CLOUD_MODEL], "experiments": ["e1"], "prompts": ["p1.prompt"],
                                              "format_type": ["json"], "format_hardness": "hard"}))
        self.assertEqual(["fh"], [s.key.hardness_code for s in series])

    def test_resume_incomplete_run(self):
        first = self.run_cli(self.args(iterations=1))
        second = self.run_cli(self.args(iterations=3))
        self.assert_snapshot("resume_incomplete_run", [first, second])

    def test_resume_check_is_per_temperature(self):
        """t01 has iterations 1-2, t08 only 1; a run of both at -i 2 must report t08 as incomplete."""
        one_model = dict(models=(OLLAMA_MODEL,), formats=("json",), prompts=("p1.prompt",))
        first = self.run_cli(self.args(**one_model, temps=("01",), iterations=2))
        second = self.run_cli(self.args(**one_model, temps=("08",), iterations=1))
        third = self.run_cli(self.args(**one_model, temps=("01", "08"), iterations=2))
        self.assertIn("incomplete experiment combination", third, "t08 series (1 of 2 iterations) not reported")
        self.assert_snapshot("resume_check_is_per_temperature", [first, second, third])

    def test_restart_flag(self):
        first = self.run_cli(self.args(iterations=1))
        second = self.run_cli(self.args(iterations=1, extra=("--yes", "--restart")))
        self.assert_snapshot("restart_flag", [first, second])

    def test_no_save_config_leaves_saved_settings(self):
        """--no-save-config: the run happens, but .experiment_last_run.json keeps the previous
        run's settings (neither the start nor the completed mark is written)."""
        self.run_cli(self.args(iterations=1))
        last_run = self.tmp / ".experiment_last_run.json"
        saved = last_run.read_text(encoding="utf-8")
        outputs_before = len(list((self.tmp / "results").glob("*")))
        result = self.run_cli(self.args(iterations=2, extra=("--yes", "--no-save-config")))
        self.assertTrue(result.startswith("exit=0"), result[:300])
        self.assertGreater(len(list((self.tmp / "results").glob("*"))), outputs_before, "the run produced nothing")
        self.assertEqual(saved, last_run.read_text(encoding="utf-8"))

    def test_target_folder(self):
        """--target: outputs and run logs go to the given folder (created), results/ stays empty,
        resume looks there, and the saved settings record the folder."""
        first = self.run_cli(self.args(iterations=1, extra=("--target", "checks")))
        self.assertTrue(first.startswith("exit=0"), first[:300])
        self.assertIn("Output folder: checks", first)
        written = sorted(p.name for p in (self.tmp / "checks").iterdir())
        self.assertTrue(any(name.endswith(".log") for name in written), written)
        self.assertGreater(len(written), 1, written)
        self.assertEqual([], list((self.tmp / "results").iterdir()))
        self.assertEqual("checks", json.loads((self.tmp / ".experiment_last_run.json").read_text(encoding="utf-8"))["target"])
        second = self.run_cli(self.args(iterations=2, extra=("--yes", "--target", "checks")))
        self.assertIn("incomplete experiment combination", second, "resume did not find the outputs in checks/")

    def test_default_target_not_saved(self):
        self.run_cli(self.args(iterations=1))
        self.assertNotIn("target", json.loads((self.tmp / ".experiment_last_run.json").read_text(encoding="utf-8")))

    def test_calls_carry_trial_metadata(self):
        """Every model call is sent with call-log metadata naming its output file, run and
        attempt, so summarize.py can find a trial's calls; a retry keeps the output file."""
        fake = FakeModels(timeout_models=[OLLAMA_MODEL])
        self.run_cli(self.args(models=(OLLAMA_MODEL,), formats=("json",), prompts=("p1.prompt",), temps=("01",),
                               iterations=1), fake=fake)
        attempts = [m["attempt"] for m in fake.log_metas]
        self.assertEqual([1, 2, 3, 4], attempts)  # initial attempt plus MAX_GENERATION_RETRIES
        first = fake.log_metas[0]
        self.assertEqual("20260101000001-e1-p1-fs-llama31_8b-t01-01", first["outputFile"])
        self.assertEqual({"trial"}, {m["purpose"] for m in fake.log_metas})
        self.assertEqual(1, len({m["outputFile"] for m in fake.log_metas}))
        manifest = next((self.tmp / "runs").glob("*.manifest.json"))
        self.assertEqual(manifest.name.split(".")[0], first["testRunId"])
        self.assertEqual(("e1", "p1", "json", "soft", 1),
                         (first["experiment"], first["prompt"], first["format"], first["formatHardness"],
                          first["iteration"]))

    def test_unavailable_call_log_runs_nothing(self):
        """If MongoDB cannot be reached, experiment.py stops before calling any model."""
        fake = FakeModels()
        with mock.patch(PATCH_CALL_LOG, side_effect=experiment.CallLogUnavailable("MongoDB is not available")), \
                mock.patch(PATCH_GENERATE, side_effect=fake.generate):
            result = CliRunner().invoke(experiment.main, self.args(iterations=1), catch_exceptions=False)
        self.assertEqual(1, result.exit_code)
        self.assertIn("Call log unavailable; stopping: MongoDB is not available", result.output)
        self.assertEqual(0, fake.calls)
        self.assertEqual([], self.output_names())

    def test_call_log_failure_mid_run_stops_and_saves_reply(self):
        """A record that cannot be written mid-run stops the run, marks it interrupted, and
        saves the reply that arrived to runs/unlogged-<output stem>-<time>.json."""
        reply = mock.Mock(url="http://localhost:11434/api/generate", status_code=200, text='{"response": "cat"}')
        fake = FakeModels()
        original = fake.generate

        def failing_generate(model_name, prompt, provider=None, options=None):
            if fake.calls == 1:  # second call
                fake.calls += 1
                raise experiment.CallLogUnavailable("insert failed", dict(options.log_meta), reply)
            return original(model_name, prompt, provider, options)

        fake.generate = failing_generate
        out = self.run_cli(self.args(models=(OLLAMA_MODEL,), iterations=1), fake=fake)
        self.assertIn("exit=1", out)
        last_run, status = self.last_run_status()
        self.assertFalse(last_run["completed"])
        log_lines = (self.tmp / status["progress_log"]).read_text(encoding="utf-8").splitlines()
        self.assertIn("RUN INTERRUPTED", log_lines[-1])
        self.assertIn("CallLogUnavailable", log_lines[-1])
        saved = list((self.tmp / "runs").glob("unlogged-*.json"))
        self.assertEqual(1, len(saved))
        record = json.loads(saved[0].read_text(encoding="utf-8"))
        self.assertEqual('{"response": "cat"}', record["content"])
        self.assertTrue(saved[0].name.startswith(f"unlogged-{record['meta']['outputFile']}-"))

    def test_missing_model_is_skipped(self):
        """A 404 (model not installed or misnamed) skips the model for the rest of the run after
        one call, instead of failing every trial; the other model still runs."""
        fake = FakeModels(missing_models=[OLLAMA_MODEL])
        out = self.run_cli(self.args(iterations=2), fake=fake)
        ollama_calls = [m for m in fake.log_metas if "llama" in m["outputFile"]]
        self.assertEqual(1, len(ollama_calls))
        self.assertIn("SKIPPING MODEL: llama3.1:8b model not found", out)
        self.assertEqual(8, len(self.output_names("claudehaiku")))  # 2 formats x 2 prompts x 2 iterations
        log = next((self.tmp / "runs").glob("*.progress.log")).read_text(encoding="utf-8")
        self.assertIn("models skipped: llama3.1:8b (model not found", log)

    def test_timeout_skips_model(self):
        out = self.run_cli(self.args(iterations=1), fake=FakeModels(timeout_models=[OLLAMA_MODEL]))
        self.assert_snapshot("timeout_skips_model", [out])

    def test_generation_error_skips_iteration(self):
        out = self.run_cli(self.args(models=(CLOUD_MODEL,), prompts=("p1.prompt",), iterations=3),
                           fake=FakeModels(error_on_calls=[2, 4]))
        self.assert_snapshot("generation_error_skips_iteration", [out])

    def test_unavailable_model_continues_with_yes(self):
        out = self.run_cli(self.args(iterations=1), unavailable=[OLLAMA_MODEL])
        self.assert_snapshot("unavailable_model_continues_with_yes", [out])

    def test_unavailable_model_declined(self):
        out = self.run_cli(self.args(iterations=1, extra=()), unavailable=[OLLAMA_MODEL], user_input="n\n")
        self.assert_snapshot("unavailable_model_declined", [out])

    def test_no_temperature_with_yes(self):
        out = self.run_cli(self.args(temps=(), iterations=1))
        self.assert_snapshot("no_temperature_with_yes", [out])

    def test_invalid_temperature(self):
        out = self.run_cli(self.args(models=(OLLAMA_MODEL,), temps=("25",), iterations=1))
        self.assert_snapshot("invalid_temperature", [out])

    def test_interactive_prompts_then_previous_config(self):
        """All parameters typed interactively; second run reuses them via option 0."""
        typed = "\n".join([
            OLLAMA_MODEL, "nosuchmodel", "", # models (one rejected), finish
            "json", "bogus", "json", "",      # formats: add, reject unknown, duplicate, finish
            "hard",                           # hardness
            "missing.prompt", "p1.prompt", "",  # prompt files (one missing), finish
            "e1", "",                         # experiments
            "1",                              # iterations
            "07", "",                         # temperatures
        ]) + "\n"
        first = self.run_cli([], user_input=typed)
        reuse = "\n".join(["0", "0", "", "0", "0", "", "0"]) + "\n"
        second = self.run_cli([], user_input=reuse)
        self.assert_snapshot("interactive_prompts_then_previous_config", [first, second])

    def test_interactive_edge_cases(self):
        """No previous config: '0' is rejected; Enter with nothing selected; 'all' formats."""
        typed = "\n".join([
            "0", CLOUD_MODEL, "",             # models: '0' with no previous run is rejected
            "", "0", "all",                   # formats: empty rejected, '0' rejected, then all
            "",                               # hardness: default (soft)
            "0", "p1.prompt", "",             # prompt files
            "e1", "",                         # experiments
            "1",                              # iterations
            "",                               # temperatures: none (model default)
        ]) + "\n"
        self.assert_snapshot("interactive_edge_cases", [self.run_cli([], user_input=typed)])

    # ----- unfinished-run detection (run_manifest.manifest_status) -----

    def last_run_status(self):
        last_run = json.loads((self.tmp / ".experiment_last_run.json").read_text(encoding="utf-8"))
        return last_run, run_manifest.manifest_status(last_run, self.tmp)

    def test_interrupted_run_is_unfinished(self):
        """Ctrl-C on the 3rd output: saved as not completed, log ends RUN INTERRUPTED, 2 of 8 present."""
        out = self.run_cli(self.args(models=(OLLAMA_MODEL,)), fake=FakeModels(interrupt_on_call=3))
        self.assertIn("exit=1", out)
        last_run, status = self.last_run_status()
        self.assertFalse(last_run["completed"])
        self.assertEqual((status["total"], status["done"], status["missing"]), (16, 2, 14))
        self.assertTrue(status["unfinished"])
        log_lines = (self.tmp / status["progress_log"]).read_text(encoding="utf-8").splitlines()
        self.assertIn("RUN INTERRUPTED 2/16 items done: SystemExit", log_lines[-1])
        self.assertEqual([g["done"] for g in status["series"]][0], [True, True])

    def test_status_of_a_run_with_target_counts_its_folder(self):
        """The last run's status counts the outputs in the folder that run wrote to (--target)."""
        self.run_cli(self.args(models=(OLLAMA_MODEL,), iterations=1, extra=("--target", "checks")))
        _, status = self.last_run_status()
        self.assertEqual((status["total"], status["done"], status["missing"]), (8, 8, 0))

    def test_killed_run_detected_from_files(self):
        """A run killed outright leaves no closing line; status comes from the manifest and results/."""
        self.run_cli(self.args(models=(OLLAMA_MODEL,), iterations=1))
        for path in sorted((self.tmp / "results").glob("*-p2-*.txt")):  # pretend the last outputs never got written
            path.unlink()
        last_run_file = self.tmp / ".experiment_last_run.json"
        last_run = json.loads(last_run_file.read_text(encoding="utf-8"))
        last_run["completed"] = False  # as save_run_config leaves it until the run ends normally
        last_run_file.write_text(json.dumps(last_run), encoding="utf-8")
        _, status = self.last_run_status()
        self.assertEqual((status["total"], status["done"], status["missing"]), (8, 6, 2))
        self.assertIn("UNFINISHED: did not finish (6 of 8 outputs present, 2 missing)",
                      run_manifest.status_summary(status))

    def test_legacy_last_run_without_manifest(self):
        """A last-run file from before manifests: items rebuilt from its settings; no flag means finished."""
        self.run_cli(self.args(models=(CLOUD_MODEL,), iterations=1))
        last_run_file = self.tmp / ".experiment_last_run.json"
        last_run = json.loads(last_run_file.read_text(encoding="utf-8"))
        for key in ("manifest", "completed", "finished"):
            last_run.pop(key, None)
        last_run["iterations"] = 2  # files exist only for iteration 1
        last_run_file.write_text(json.dumps(last_run), encoding="utf-8")
        _, status = self.last_run_status()
        self.assertIsNone(status["manifest"])
        self.assertTrue(status["completed"])
        self.assertEqual((status["total"], status["done"]), (8, 4))
        self.assertIn("finished with outputs missing", run_manifest.status_summary(status))


if __name__ == "__main__":
    unittest.main()
