#!/usr/bin/env python3
"""Output-file naming, meta sidecars, resume scanning, and run-configuration persistence for experiment.py.

Output files are named TIMESTAMP-EXPERIMENT-PROMPT-HARDNESS-MODEL-tNN-II.EXT and live in
results/. The most recent run's parameters are kept in .experiment_last_run.json (also read
by experiment_server.py). The file is written when a run starts, with "completed": false, and
marked "completed": true when the run ends normally, so a stopped, crashed or killed run is
still recorded and can be recognised as unfinished (see run_manifest.py).
"""

import json
import logging
from dataclasses import dataclass
from datetime import datetime
from itertools import product
from pathlib import Path
from typing import Iterator, List, Optional, Tuple

from config import (FORMAT_EXTENSIONS, VALID_FORMATS, get_max_output_tokens, model_supports_temperature, parse_temperature,
                    resolve_model_name, sanitize_model_name)

# Shared with experiment.py so every log line carries the same logger name.
logger = logging.getLogger("experiment")

LAST_RUN_FILE = Path(".experiment_last_run.json")
RESULTS_DIR = Path("results")  # relative to the project folder, experiment.py's working directory


VALID_HARDNESS = ('soft', 'hard')  # format hardness values, in the order a run loops over them


def hardness_code_for(format_hardness: str) -> str:
    """Filename code for a format hardness: 'fs' (soft) or 'fh' (hard)."""
    return 'fs' if format_hardness == 'soft' else 'fh'


def hardness_for_code(hardness_code: str) -> str:
    """Format hardness for a filename code: 'soft' for 'fs', otherwise 'hard'."""
    return 'soft' if hardness_code == 'fs' else 'hard'


def normalize_hardness(value) -> List[str]:
    """Format hardness value(s) as a list in VALID_HARDNESS order, duplicates and unknown
    values dropped. Accepts one string (the form .experiment_last_run.json used before
    2026-11-09), a list/tuple (the repeatable --format-hardness option), or nothing ([])."""
    values = [value] if isinstance(value, str) else list(value or [])
    return [h for h in VALID_HARDNESS if h in values]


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
    debug: bool
    format_hardness: Tuple[str, ...]   # one or both of VALID_HARDNESS
    restart: bool = False
    assume_yes: bool = False
    start_ollama: bool = True


def temperature_tag(supports_temp: bool, temp_component: Optional[str]) -> str:
    """Filename temperature component: 't' + 2 digits, or 'txx' when no temperature applies."""
    return f"t{temp_component}" if (supports_temp and temp_component is not None) else "txx"


def temperature_tags_for(actual_model: str, temperatures) -> List[str]:
    """Filename temperature tags a run uses for a model ('txx' if it ignores temperature).

    Invalid values are skipped here; the run loop reports them and exits.
    """
    if not model_supports_temperature(actual_model):
        return ['txx']
    tags = []
    for temperature in (temperatures or [None]):
        try:
            tags.append(temperature_tag(True, parse_temperature(temperature)[1]))
        except ValueError:
            continue
    return list(dict.fromkeys(tags))


def normalize_formats(format_type) -> List[str]:
    """
    Convert the -f/--format value(s) into an ordered, de-duplicated list of formats.

    Accepts a string, a tuple/list (from the repeatable -f option or
    prompt_for_format), or an empty value. 'all' anywhere, or no value at all,
    expands to every format in VALID_FORMATS.
    """
    if not format_type:
        return list(VALID_FORMATS)
    values = [format_type] if isinstance(format_type, str) else list(format_type)
    if 'all' in values:
        return list(VALID_FORMATS)
    return list(dict.fromkeys(values))


@dataclass(frozen=True)
class Series:
    """One output series of a run: a model/experiment/prompt/format at one temperature tag."""
    model: str          # model shortcut as given to the run
    prompt_file: str
    key: OutputKey
    temp_tag: str


def iter_series(config: dict) -> Iterator[Series]:
    """Every output series for a run, each temperature tag separately.

    config holds the run parameters in .experiment_last_run.json form (see run_config_dict).
    """
    models = config.get("model", [])
    hardness_codes = [hardness_code_for(h) for h in normalize_hardness(config.get("format_hardness")) or ['soft']]
    tags = {m: temperature_tags_for(resolve_model_name(m), config.get("temperatures", [])) for m in models}
    for m, exp, prompt_file, hardness_code, fmt in product(models, config.get("experiments", []),
                                                           config.get("prompts", []), hardness_codes,
                                                           normalize_formats(config.get("format_type"))):
        key = OutputKey(resolve_model_name(m), exp, Path(prompt_file).stem, fmt, hardness_code)
        for tag in tags[m]:
            yield Series(m, prompt_file, key, tag)


def find_completed_iterations(key: OutputKey, temp_filter: Optional[str] = None,
                              results_dir: Path = RESULTS_DIR) -> dict:
    """
    Scan results folder to find which iterations exist for this output key and temperature.
    Returns dict: {iteration_num: (filepath, timestamp), ...}
    Used to detect incomplete experiments and support resuming.

    temp_filter: temperature glob component to match exactly (e.g. 't01', 'txx').
                 None matches any temperature — use for existence checks, not resume.
    results_dir: folder to scan (experiment_server.py passes an absolute path).
    """
    completed = {}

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


def _write_run_config(config: dict) -> None:
    """Write .experiment_last_run.json; a failure is logged, never fatal."""
    try:
        with open(LAST_RUN_FILE, 'w') as f:
            json.dump(config, f, indent=2)
        logger.debug(f"Saved run configuration to {LAST_RUN_FILE}")
    except Exception as e:
        logger.warning(f"Could not save run configuration to {LAST_RUN_FILE}: {e}")


def mark_run_completed() -> None:
    """Record in .experiment_last_run.json that the run saved by save_run_config ended normally."""
    config = load_run_config()
    if config is None:
        return
    config["completed"] = True
    config["finished"] = datetime.now().isoformat()
    _write_run_config(config)


def run_config_dict(settings: RunSettings) -> dict:
    """The run parameters as saved in .experiment_last_run.json and in the run manifest.

    Key names ('model', 'format_type') are kept for compatibility with existing
    files and with experiment_server.py, which reads this file.
    """
    return {
        "model": list(settings.models or []),
        "format_type": list(settings.formats or []),
        "prompts": list(settings.prompts or []),
        "experiments": list(settings.experiments or []),
        "iterations": settings.iterations,
        "temperatures": list(settings.temperatures or []),
        "debug": settings.debug,
        "format_hardness": normalize_hardness(settings.format_hardness),
    }


def save_run_config(settings: RunSettings, manifest: Optional[str] = None):
    """Save the run's parameters when it starts, marked "completed": false.

    "timestamp" is the start time and "manifest" the run manifest's path (run_manifest.py).
    mark_run_completed() sets "completed": true and "finished" when the run ends normally.
    """
    config = run_config_dict(settings)
    config.update({"timestamp": datetime.now().isoformat(), "completed": False, "manifest": manifest})
    _write_run_config(config)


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
        logger.warning(f"Could not load run configuration from {LAST_RUN_FILE}: {e}")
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


def write_meta_sidecar(filename: str, generation, effort: Optional[str]) -> None:
    """Write results/meta/<stem>.meta.json: whether the response was complete, the output-token
    cap sent (settings.max_output_tokens), the thinking effort sent (only for models with
    an "effort" setting in models.json), normalized token usage and timing for the trial, and
    every attempt with the provider's own usage and timing figures (summarize.py copies all
    but "attempts" into results.json). generation is experiment.Generation."""
    meta_dir = Path("results") / "meta"
    meta_dir.mkdir(exist_ok=True)
    meta = {"responseComplete": generation.response_complete, "maxOutputTokens": get_max_output_tokens()}
    if not generation.response_complete and generation.incomplete_reason:
        meta["incompleteReason"] = generation.incomplete_reason
    if effort:
        meta["effort"] = effort
    meta["usage"] = {**generation.usage.to_dict(), "outputChars": len(generation.output)}
    meta["timing"] = generation.timing_dict()
    meta["attempts"] = [attempt.to_dict() for attempt in generation.attempts]
    with open(meta_dir / (Path(filename).stem + ".meta.json"), 'w', encoding='utf-8') as f:
        json.dump(meta, f)
