#!/usr/bin/env python3
"""Flask server for Summarize Results frontend."""

import json
import subprocess
import sys
from pathlib import Path
from flask import Flask, jsonify, request, send_file

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from cli_helpers import collect_available_values
from data_models import DEFAULT_TARGET_DIR

app = Flask(__name__, static_folder=None)
PROJECT_DIR = Path(__file__).parent
# The front-end's saved settings (including its target folder) always live in results/.
CONFIG_FILE = PROJECT_DIR / DEFAULT_TARGET_DIR / "summarize_config.json"


def resolve_target(value) -> Path:
    """The target folder named by the front-end (summarize.py -t), relative to the project folder.

    Empty or missing means results/."""
    target = Path(value) if value else DEFAULT_TARGET_DIR
    return target if target.is_absolute() else PROJECT_DIR / target


def load_config():
    """Load summarize_config.json or return empty config."""
    if CONFIG_FILE.exists():
        try:
            with open(CONFIG_FILE, 'r') as f:
                return json.load(f)
        except Exception:
            pass
    return {"experiments": [], "exclude_model": [], "temperatures": [], "prompts": [], "hardness_values": []}


def save_config(config):
    """Save config to summarize_config.json."""
    CONFIG_FILE.parent.mkdir(exist_ok=True)
    with open(CONFIG_FILE, 'w') as f:
        json.dump(config, f, indent=2)


@app.route('/')
def index():
    """Serve the frontend HTML."""
    with open(PROJECT_DIR / "summarize_frontend.html", 'r') as f:
        return f.read()


def _filename_metadata(file_path: Path) -> dict:
    """Metadata parsed from a result file's name, or {} for other files."""
    from process_single_file import parse_filename_metadata

    if not file_path.is_file() or file_path.name.startswith('.'):
        return {}
    try:
        return parse_filename_metadata(file_path.name) or {}
    except Exception:
        return {}


def get_format_prompts_and_hardness(target_dir: Path):
    """Extract available prompts and format hardness values from the result files in target_dir.
    Returns: (prompts, hardness_values), each a sorted list of unique values."""
    if not target_dir.is_dir():
        return [], []
    metadata_list = [_filename_metadata(file_path) for file_path in target_dir.iterdir()]
    prompts = {m["prompt"] for m in metadata_list if m.get("prompt")}
    hardness_values = {m["formatHardness"] for m in metadata_list if m.get("formatHardness")}
    return sorted(prompts), sorted(hardness_values)


@app.route('/api/available-values')
def available_values():
    """Get available experiments, models, temperatures, prompts, and format hardness values
    from the result files in the target folder (?target=FOLDER, default results)."""
    target_dir = resolve_target(request.args.get("target"))
    experiments, models, temperatures = collect_available_values(target_dir)
    prompts, hardness_values = get_format_prompts_and_hardness(target_dir)
    return jsonify({
        "target": str(target_dir),
        "target_exists": target_dir.is_dir(),
        "experiments": experiments,
        "models": models,
        "temperatures": [str(t) for t in temperatures],
        "prompts": prompts,
        "hardness_values": hardness_values
    })


@app.route('/api/config', methods=['GET'])
def get_config():
    """Get saved configuration."""
    return jsonify(load_config())


@app.route('/api/config', methods=['POST'])
def post_config():
    """Save configuration."""
    config = request.json
    save_config(config)
    return jsonify({"success": True})


@app.route('/api/summarize', methods=['POST'])
def summarize():
    """Run summarize with the given parameters."""
    params = request.json

    # Build command
    cmd = [sys.executable, "summarize.py"]

    # Add experiments filter
    if params.get("experiments"):
        cmd.extend(["--experiment", params["experiments"][0]])

    # Add model exclusions
    for model in params.get("exclude_model", []):
        cmd.extend(["--exclude-model", model])

    # Add temperature filter (use first selected)
    if params.get("temperatures"):
        try:
            temp = float(params["temperatures"][0]) if params["temperatures"][0] != "xx" else None
            if temp is not None:
                cmd.extend(["--temperature", str(temp)])
        except (ValueError, IndexError):
            pass

    cmd.extend(["--target", str(resolve_target(params.get("target")))])
    cmd.append("--no-prompt")
    cmd.append("-v")

    try:
        result = subprocess.run(
            cmd,
            cwd=PROJECT_DIR,
            capture_output=True,
            text=True,
            timeout=120
        )
        output = result.stdout + result.stderr
        return jsonify({
            "success": result.returncode == 0,
            "output": output
        })
    except subprocess.TimeoutExpired:
        return jsonify({
            "success": False,
            "output": "Error: Summarize command timed out after 120 seconds"
        })
    except Exception as e:
        return jsonify({
            "success": False,
            "output": f"Error: {str(e)}"
        })


if __name__ == "__main__":
    print("Starting Summarize Results server at http://localhost:5000")
    print("Press Ctrl+C to stop")
    app.run(debug=True, port=5000, use_reloader=False)
