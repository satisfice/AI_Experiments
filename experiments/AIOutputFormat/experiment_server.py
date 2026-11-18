#!/usr/bin/env python3
"""Flask server for the Experiment Runner web front-end.

Serves experiment_frontend.html and a small JSON API that builds an
experiment.py command line from form selections, runs it as a subprocess,
and buffers its output so the browser can poll for progress.

Only one experiment runs at a time. Output is held in server memory, so
closing and reopening the browser tab reattaches to a run in progress.

Usage:
    python experiment_server.py [--port 5001] [--host 127.0.0.1]
"""

import argparse
import json
import os
import re
import subprocess
import sys
import threading
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Tuple

PROJECT_DIR = Path(__file__).resolve().parent
VENV_PYTHON = PROJECT_DIR.parents[1] / ".venv" / "Scripts" / "python.exe"  # repo-root .venv (Windows)

RELAUNCH_GUARD = "EXPERIMENT_SERVER_RELAUNCHED"  # set in the child to prevent relaunch loops


def _relaunch_in_venv() -> None:
    """Re-run this script under the repo .venv Python, then exit with its return code.

    Called when Flask is missing. Typing `.\\experiment_server.py` lets py.exe pick
    the newest installed Python, which usually lacks the project's packages.
    Returns without relaunching if .venv is absent or this already is a relaunch.
    """
    if not VENV_PYTHON.exists() or os.environ.get(RELAUNCH_GUARD):
        return
    print(f"experiment_server.py: Flask not found for {sys.executable}\n"
          f"Relaunching with the project virtual environment: {VENV_PYTHON}", file=sys.stderr)
    child = subprocess.Popen([str(VENV_PYTHON), str(Path(__file__).resolve()), *sys.argv[1:]],
                             env=dict(os.environ, **{RELAUNCH_GUARD: "1"}))
    while True:
        try:
            sys.exit(child.wait())
        except KeyboardInterrupt:
            pass  # Ctrl+C reaches the child too; keep waiting so it can shut down cleanly


try:
    from flask import Flask, jsonify, request
except ImportError:
    _relaunch_in_venv()
    # Still here: no .venv, or the .venv itself lacks Flask.
    sys.exit(
        f"experiment_server.py: the Flask package is not installed for this Python:\n"
        f"    {sys.executable}\n\n"
        f"Run it with the project's virtual environment instead:\n"
        f"    {VENV_PYTHON} {Path(__file__).name}\n"
        f"or activate it first (PowerShell: ..\\..\\.venv\\Scripts\\Activate.ps1), then: python {Path(__file__).name}\n\n"
        f"Or install the dependencies into this Python:\n"
        f"    \"{sys.executable}\" -m pip install flask click plotly pyyaml python-dotenv openai anthropic"
    )

sys.path.insert(0, str(PROJECT_DIR))

from cli_helpers import DEFAULT_RESULTS_DIR, collect_available_values, resolve_target  # noqa: E402
from config import VALID_FORMATS, get_available_models, get_format_instruction, load_models_config  # noqa: E402
from run_manifest import manifest_status  # noqa: E402

FRONTEND_FILE = PROJECT_DIR / "experiment_frontend.html"
LAST_RUN_FILE = PROJECT_DIR / ".experiment_last_run.json"  # written by experiment.py

# Experiment names become a '-'-delimited filename segment, so hyphens are not allowed.
EXPERIMENT_NAME_RE = re.compile(r"^[A-Za-z0-9_]+$")
TEMPERATURE_RE = re.compile(r"^\d{2}$")  # 2-digit format, 00-20 (see config.parse_temperature)

app = Flask(__name__, static_folder=None)

# Windows consoles default to cp1252; don't let a non-ASCII character in a log line crash a request.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(errors="replace")


# ---------------------------------------------------------------------------
# Option discovery
# ---------------------------------------------------------------------------

def list_models() -> List[dict]:
    """Return configured models with provider and temperature support, from models.json."""
    providers_config = load_models_config()
    models = []
    for provider, shortcuts in get_available_models().items():
        supports_temp = providers_config.get(provider, {}).get("supports_temperature", True)
        for shortcut, details in shortcuts.items():
            details = details if isinstance(details, dict) else {"name": details}
            models.append({
                "shortcut": shortcut,
                "name": details.get("name", shortcut),
                "provider": provider,
                "color": details.get("color", "#999999"),
                "supports_temperature": supports_temp,
            })
    return models


def list_formats() -> List[dict]:
    """Return each format with its soft and hard instruction text, from formats.json."""
    return [{
        "name": fmt,
        "soft": get_format_instruction(fmt, "soft"),
        "hard": get_format_instruction(fmt, "hard"),
    } for fmt in VALID_FORMATS]


def list_prompt_files() -> List[dict]:
    """Return every *.prompt file in the project folder with its text."""
    prompts = []
    for path in sorted(PROJECT_DIR.glob("*.prompt")):
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as e:
            text = f"(could not read {path.name}: {e})"
        prompts.append({"file": path.name, "text": text})
    return prompts


def load_last_run() -> Optional[dict]:
    """Return the most recent run's settings from .experiment_last_run.json, or None.

    experiment.py writes the file when a run starts, so this is the most recently
    started run, whether it finished, was stopped, crashed or was killed.
    """
    if not LAST_RUN_FILE.exists():
        return None
    try:
        return json.loads(LAST_RUN_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        print(f"Warning: could not read {LAST_RUN_FILE.name}: {e}", file=sys.stderr)
        return None


def last_run_status(last_run: Optional[dict]) -> Optional[dict]:
    """run_manifest.manifest_status for the most recent run, plus running_here: whether this
    server is running an experiment right now. None if there is no last run or it can't be checked."""
    if not last_run:
        return None
    try:
        status = manifest_status(last_run, PROJECT_DIR)
    except Exception as e:  # a damaged manifest must not break the page
        print(f"Warning: could not check the most recent run from {LAST_RUN_FILE.name}: {e}", file=sys.stderr)
        return None
    status["running_here"] = bool(_current_run and _current_run.running)
    return status


# ---------------------------------------------------------------------------
# Command construction and validation
# ---------------------------------------------------------------------------

def _require_subset(label: str, chosen: List[str], allowed: List[str]) -> Optional[str]:
    """Return an error message if chosen is empty or contains values not in allowed."""
    if not chosen:
        return f"Select at least one {label}"
    unknown = [c for c in chosen if c not in allowed]
    if unknown:
        return f"Unknown {label}(s): {', '.join(unknown)}"
    return None


def _validate_experiments(experiments: List[str]) -> Optional[str]:
    """Experiment names must be non-empty and contain only letters, digits, underscore."""
    if not experiments:
        return "Enter at least one experiment name"
    bad = [e for e in experiments if not EXPERIMENT_NAME_RE.match(e)]
    if bad:
        return f"Invalid experiment name(s) {bad}: use letters, digits and underscore only (no hyphens or spaces)"
    return None


def _validate_numbers(iterations, temperatures: List[str]) -> Optional[str]:
    """Iterations must be 1-99; temperatures must be 2-digit values 00-20."""
    if not isinstance(iterations, int) or not 1 <= iterations <= 99:
        return f"Iterations must be a whole number 1-99, got {iterations!r}"
    bad = [t for t in temperatures if not TEMPERATURE_RE.match(t) or int(t) > 20]
    if bad:
        return f"Invalid temperature(s) {bad}: use 2-digit values 00-20 (08 = 0.8)"
    return None


def validate_params(params: dict) -> Optional[str]:
    """Check run parameters from the browser; return an error message or None."""
    checks = [
        _require_subset("model", params["models"], [m["shortcut"] for m in list_models()]),
        _require_subset("format", params["formats"], VALID_FORMATS),
        _require_subset("prompt file", params["prompts"], [p["file"] for p in list_prompt_files()]),
        _validate_experiments(params["experiments"]),
        _validate_numbers(params["iterations"], params["temperatures"]),
        _require_subset("format hardness", params["hardness"], ["soft", "hard"]),
        _validate_target(params["target"]),
    ]
    return next((c for c in checks if c), None)


def _validate_target(target: str) -> Optional[str]:
    """The target folder may not exist yet (experiment.py creates it), but must not be a file."""
    path = resolve_target(target, PROJECT_DIR)
    return f"Target folder {target!r} is a file, not a folder" if path.is_file() else None


def _as_list(value) -> List[str]:
    """A request value as a list of strings: one string (older pages sent hardness that
    way) becomes a one-item list."""
    return [value] if isinstance(value, str) else [str(v) for v in value or []]


def normalize_params(raw: dict) -> dict:
    """Pull run parameters out of the request body, with defaults and whitespace trimmed."""
    def str_list(key):
        return [str(v).strip() for v in raw.get(key, []) if str(v).strip()]

    return {
        "models": str_list("models"),
        "formats": str_list("formats"),
        "prompts": str_list("prompts"),
        "experiments": str_list("experiments"),
        "temperatures": str_list("temperatures"),
        "iterations": raw.get("iterations", 1),
        "hardness": _as_list(raw.get("hardness", ["soft"])),
        "restart": bool(raw.get("restart")),
        "debug": bool(raw.get("debug")),
        "target": str(raw.get("target") or "").strip(),   # experiment.py --target; empty = results/
    }


def build_command(params: dict) -> List[str]:
    """Build the experiment.py argument list (excluding the Python executable)."""
    args = ["experiment.py"]
    for flag, key in (("-m", "models"), ("-f", "formats"), ("-p", "prompts"),
                      ("-e", "experiments"), ("-t", "temperatures")):
        for value in params[key]:
            args += [flag, value]
    args += ["-i", str(params["iterations"])]
    for hardness in params["hardness"]:
        args += ["--format-hardness", hardness]
    args.append("--yes")
    if params["restart"]:
        args.append("--restart")
    if params["debug"]:
        args.append("--debug")
    if params["target"] and Path(params["target"]) != DEFAULT_RESULTS_DIR:
        args += ["--target", params["target"]]   # as typed: experiment.py runs in the project folder
    return args


# ---------------------------------------------------------------------------
# Run management
# ---------------------------------------------------------------------------

class ExperimentRun:
    """One experiment.py subprocess plus its buffered, line-by-line output."""

    def __init__(self, args: List[str]):
        self.args = args
        self.lines: List[str] = []
        self.started = datetime.now().isoformat(timespec="seconds")
        self.stopped_by_user = False
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
        self.process = subprocess.Popen(
            [sys.executable, *args],
            cwd=PROJECT_DIR,
            stdin=subprocess.DEVNULL,  # any unexpected prompt aborts instead of hanging
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
        )
        threading.Thread(target=self._pump_output, daemon=True).start()

    def _pump_output(self):
        """Copy subprocess output into the line buffer until the process exits."""
        for line in self.process.stdout:
            self.lines.append(line.rstrip("\n"))
        self.process.wait()
        self.lines.append(f"--- experiment.py exited with code {self.process.returncode} ---")

    @property
    def running(self) -> bool:
        return self.process.poll() is None

    def stop(self):
        """Terminate the subprocess (files already written are kept)."""
        if self.running:
            self.stopped_by_user = True
            self.lines.append("--- Stop requested: terminating experiment.py ---")
            self.process.terminate()

    def status(self, since: int) -> dict:
        """Return run state and output lines from index `since` onward."""
        return {
            "active": True,
            "running": self.running,
            "returncode": self.process.poll(),
            "stopped_by_user": self.stopped_by_user,
            "started": self.started,
            "command": "python " + " ".join(quote_arg(a) for a in self.args),
            "lines": self.lines[since:],
            "next": len(self.lines),
        }


def quote_arg(arg: str) -> str:
    """Quote an argument for display if it contains spaces."""
    return f'"{arg}"' if " " in arg else arg


_current_run: Optional[ExperimentRun] = None
_run_lock = threading.Lock()


def start_run(params: dict) -> Tuple[bool, str]:
    """Start a run unless one is already in progress. Returns (ok, message)."""
    global _current_run
    with _run_lock:
        if _current_run and _current_run.running:
            return False, "An experiment is already running; stop it or wait for it to finish"
        _current_run = ExperimentRun(build_command(params))
        print(f"Started run: python {' '.join(_current_run.args)}")
        return True, "Started"


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    """Serve the front-end page."""
    return FRONTEND_FILE.read_text(encoding="utf-8")


@app.route("/api/options")
def options():
    """Everything the form needs to populate itself. Existing experiments are listed from the
    target folder (?target=FOLDER, default results)."""
    target_dir = resolve_target(request.args.get("target"), PROJECT_DIR)
    experiments, _models, _temps = collect_available_values(target_dir)
    last_run = load_last_run()
    return jsonify({
        "models": list_models(),
        "formats": list_formats(),
        "prompts": list_prompt_files(),
        "existing_experiments": experiments,
        "target": str(target_dir),
        "target_exists": target_dir.is_dir(),
        "last_run": last_run,
        "last_run_status": last_run_status(last_run),
    })


@app.route("/api/run", methods=["POST"])
def run():
    """Validate parameters and start experiment.py."""
    params = normalize_params(request.get_json(force=True) or {})
    error = validate_params(params)
    if error:
        return jsonify({"success": False, "error": error}), 400
    ok, message = start_run(params)
    return jsonify({"success": ok, "error": None if ok else message}), (200 if ok else 409)


@app.route("/api/preview", methods=["POST"])
def preview():
    """Return the command line the current selections would run (no validation)."""
    params = normalize_params(request.get_json(force=True) or {})
    return jsonify({"command": "python " + " ".join(quote_arg(a) for a in build_command(params))})


@app.route("/api/status")
def status():
    """Return current run state and output lines after index `since`."""
    since = request.args.get("since", default=0, type=int)
    if _current_run is None:
        return jsonify({"active": False, "running": False, "lines": [], "next": 0})
    return jsonify(_current_run.status(since))


@app.route("/api/stop", methods=["POST"])
def stop():
    """Stop the current run, if any."""
    if _current_run and _current_run.running:
        _current_run.stop()
        return jsonify({"success": True})
    return jsonify({"success": False, "error": "No experiment is running"}), 409


def parse_args():
    """Command-line arguments for the server."""
    parser = argparse.ArgumentParser(
        description="Web front-end for experiment.py. Open the printed URL in a browser.")
    parser.add_argument("--port", type=int, default=5001, help="Port to listen on (default 5001)")
    parser.add_argument("--host", default="127.0.0.1",
                        help="Interface to bind (default 127.0.0.1, local only; there is no authentication)")
    return parser.parse_args()


if __name__ == "__main__":
    cli = parse_args()
    print(f"Starting Experiment Runner at http://{cli.host}:{cli.port}")
    print(f"Project folder: {PROJECT_DIR}")
    print("Press Ctrl+C to stop the server (a running experiment is also terminated)")
    try:
        app.run(host=cli.host, port=cli.port, debug=False, use_reloader=False, threaded=True)
    finally:
        if _current_run and _current_run.running:
            print("Terminating running experiment.py")
            _current_run.process.terminate()
