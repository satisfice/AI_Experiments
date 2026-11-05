#!/usr/bin/env python3
"""Output-file naming, resume scanning, and run-configuration persistence for experiment.py.

Output files are named TIMESTAMP-EXPERIMENT-PROMPT-HARDNESS-MODEL-tNN-II.EXT and live in
results/. The previous run's parameters are kept in .experiment_last_run.json (also read
by experiment_server.py).
"""

import json
import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Tuple

from config import FORMAT_EXTENSIONS, sanitize_model_name

# Shared with experiment.py so every log line carries the same logger name.
logger = logging.getLogger("experiment")

LAST_RUN_FILE = Path(".experiment_last_run.json")


def hardness_code_for(format_hardness: str) -> str:
    """Filename code for a format hardness: 'fs' (soft) or 'fh' (hard)."""
    return 'fs' if format_hardness == 'soft' else 'fh'


@dataclass(frozen=True)
class OutputKey:
    """The filename identity of a series of output files, minus timestamp, temperature and iteration.

    Files are named TIMESTAMP-EXPERIMENT-PROMPT-HARDNESS-MODEL-tNN-II.EXT.
    """
    model: str           # resolved (full) model name; sanitized when used in a filename
    experiment: str
    prompt_name: str     # prompt file name without extension
    format_type: str
    hardness_code: str   # 'fs' or 'fh'


@dataclass
class RunSettings:
    """All experiment.py command-line parameters (field names match the click options).

    Missing values are filled in interactively by fill_missing_settings. Every field
    except restart, assume_yes and start_ollama is saved to .experiment_last_run.json.
    """
    models: Tuple[str, ...]
    formats: List[str]
    prompts: Tuple[str, ...]
    experiments: Tuple[str, ...]
    iterations: Optional[int]
    temperatures: Tuple[str, ...]
    batch_file: Optional[str]
    debug: bool
    format_hardness: Optional[str]
    restart: bool = False
    assume_yes: bool = False
    start_ollama: bool = True


def temperature_tag(supports_temp: bool, temp_component: Optional[str]) -> str:
    """Filename temperature component: 't' + 2 digits, or 'txx' when no temperature applies."""
    return f"t{temp_component}" if (supports_temp and temp_component is not None) else "txx"


def find_completed_iterations(key: OutputKey, temp_filter: Optional[str] = None) -> dict:
    """
    Scan results folder to find which iterations exist for this output key and temperature.
    Returns dict: {iteration_num: (filepath, timestamp), ...}
    Used to detect incomplete experiments and support resuming.

    temp_filter: temperature glob component to match exactly (e.g. 't01', 'txx').
                 None matches any temperature — use for existence checks, not resume.
    """
    completed = {}
    results_dir = Path("results")

    if not results_dir.exists():
        return completed

    ext = FORMAT_EXTENSIONS.get(key.format_type, key.format_type)
    model_name = sanitize_model_name(key.model)
    temp_glob = temp_filter if temp_filter is not None else "*"

    # Search for files matching pattern: TIMESTAMP-EXPERIMENT-PROMPT-HARDNESS-MODEL-tNN-NN.FORMAT
    pattern = f"*-{key.experiment}-{key.prompt_name}-{key.hardness_code}-{model_name}-{temp_glob}-*.{ext}"
    for filepath in results_dir.glob(pattern):
        try:
            stem = filepath.stem
            parts = stem.split('-')
            # iteration is last part; timestamp is first part (14 digits)
            iteration_str = parts[-1]
            iteration = int(iteration_str)
            timestamp = parts[0]
            completed[iteration] = (filepath, timestamp)
        except (ValueError, IndexError):
            pass

    return completed


def save_run_config(settings: RunSettings):
    """Save experiment configuration to file for quick re-run.

    Key names ('model', 'format_type') are kept for compatibility with existing
    files and with experiment_server.py, which reads this file.
    """
    config = {
        "model": list(settings.models or []),
        "format_type": list(settings.formats or []),
        "prompts": list(settings.prompts or []),
        "experiments": list(settings.experiments or []),
        "iterations": settings.iterations,
        "temperatures": list(settings.temperatures or []),
        "batch_file": settings.batch_file,
        "debug": settings.debug,
        "format_hardness": settings.format_hardness,
        "timestamp": datetime.now().isoformat()
    }
    try:
        with open(LAST_RUN_FILE, 'w') as f:
            json.dump(config, f, indent=2)
        logger.debug(f"Saved run configuration to {LAST_RUN_FILE}")
    except Exception as e:
        logger.warning(f"Could not save run configuration: {e}")


def load_run_config():
    """Load previous experiment configuration from file."""
    if not LAST_RUN_FILE.exists():
        return None
    try:
        with open(LAST_RUN_FILE, 'r') as f:
            config = json.load(f)
        logger.debug(f"Loaded run configuration from {LAST_RUN_FILE}")
        return config
    except Exception as e:
        logger.warning(f"Could not load run configuration: {e}")
        return None


def generate_filename(timestamp: str, key: OutputKey, temp_tag: str, index: int) -> str:
    """
    Generate output filename: YYYYMMDDHHMMSS-experimentname-promptname-hardnessf-modelname-tNN-nn.ext
    where hardnessf is 'fs' (soft) or 'fh' (hard), and tNN is temp_tag (two digits or "xx").
    """
    ext = FORMAT_EXTENSIONS[key.format_type]
    sanitized_model = sanitize_model_name(key.model)
    return f"{timestamp}-{key.experiment}-{key.prompt_name}-{key.hardness_code}-{sanitized_model}-{temp_tag}-{index:02d}.{ext}"


def get_first_iteration_timestamp() -> str:
    """Return current timestamp for output files (YYYYMMDDHHmmss)."""
    return datetime.now().strftime("%Y%m%d%H%M%S")
