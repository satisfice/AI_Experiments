#!/usr/bin/env python3
"""User interaction helpers: data collection and selection logic (platform-agnostic).

Designed for both CLI and HTML frontends. Pure functions return data structures;
IO (click, HTML rendering) is kept in the presentation layer."""

import argparse
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple, Set, Optional
from fnmatch import fnmatch

from process_single_file import parse_filename_metadata, is_standard_filename
from file_io import find_results_file, is_summary_file
from config import TEMPERATURE_FIX_DATE

# Default results directory; can be overridden for testing or alternate paths
DEFAULT_RESULTS_DIR = Path("results")
PROJECT_DIR = Path(__file__).resolve().parent


def resolve_target(value, project_dir: Path = PROJECT_DIR) -> Path:
    """A target folder typed into a web front-end (summarize.py -t, experiment.py --target),
    relative to the project folder unless absolute. Empty or missing means results/."""
    target = Path(str(value).strip()) if value and str(value).strip() else DEFAULT_RESULTS_DIR
    return target if target.is_absolute() else project_dir / target

# Skip patterns when scanning for metadata (summary files are skipped via file_io.is_summary_file)
SKIP_PATTERNS = {"spreadsheet.csv"}


@dataclass
class SelectionRequest:
    """Platform-agnostic representation of a selection prompt.
    Can be rendered by CLI (via click.prompt) or HTML (via form). choices are shown;
    values (same order) are what a selection returns, when they differ from the labels.
    skip_label says what choosing nothing means."""
    title: str
    choices: List[str]
    allow_none: bool = True
    allow_multiple: bool = False
    description: Optional[str] = None
    values: Optional[List[str]] = None
    skip_label: str = "skip"

    def selected(self, indices: List[int]) -> List[str]:
        """The values (or, without values, the choices) at the given indices."""
        source = self.values if self.values is not None else self.choices
        return [source[i] for i in indices]


# -- Temperature filter values --------------------------------------------------------
# A trial's temperature for filtering is its value as text ("0.8"), or DEFAULT_TEMPERATURE
# for txx files, where no temperature was sent and the model's default applied.

DEFAULT_TEMPERATURE = "default"
_DEFAULT_WORDS = {"default", "txx", "xx", "none"}


def temperature_key(temperature) -> str:
    """The filter value for a file's parsed temperature: "0.8", or "default" for None (txx)."""
    return DEFAULT_TEMPERATURE if temperature is None else str(float(temperature))


def normalize_temperature_filter(text) -> str:
    """A temperature typed as a filter: "0.8", "0.80" or the 2-digit filename form "08" give
    "0.8"; "default", "txx", "xx" or "none" give "default". ValueError for anything else."""
    value = str(text).strip().lower()
    if value in _DEFAULT_WORDS:
        return DEFAULT_TEMPERATURE
    if re.fullmatch(r"\d{2}", value):
        return str(int(value) / 10)
    return str(float(value))


@dataclass(frozen=True)
class TemperatureChoice:
    """One temperature found among the result files: its filter value and how menus show it."""
    value: str
    label: str


def _temperature_label(value: str, earliest_time: str) -> str:
    if value == DEFAULT_TEMPERATURE:
        return "model default (txx: no temperature sent)"
    if earliest_time < TEMPERATURE_FIX_DATE:
        return f"{value} (includes trials from before {TEMPERATURE_FIX_DATE}, which ran at the model default)"
    return value


def _earliest_time_by_temperature(results_dir: Path) -> dict:
    """{temperature filter value: earliest output-file time} for the output files in results_dir."""
    earliest = {}
    for file_path in results_dir.iterdir() if results_dir.exists() else []:
        if not should_collect_from_file(file_path):
            continue
        try:
            metadata = parse_filename_metadata(file_path.name)
        except Exception:
            continue
        if "model" in metadata:
            key, time = temperature_key(metadata.get("temperature")), metadata.get("time", "")
            earliest[key] = min(earliest.get(key, time), time)
    return earliest


def temperature_choices(results_dir: Path = None) -> List[TemperatureChoice]:
    """Every temperature among the output files in results_dir, numbers ascending, then the
    model default (txx files), each labelled; values with files written before the
    temperature fix are marked."""
    earliest = _earliest_time_by_temperature(results_dir or DEFAULT_RESULTS_DIR)
    order = sorted((k for k in earliest if k != DEFAULT_TEMPERATURE), key=float)
    order += [DEFAULT_TEMPERATURE] if DEFAULT_TEMPERATURE in earliest else []
    return [TemperatureChoice(k, _temperature_label(k, earliest[k])) for k in order]


def matches_model_pattern(model_name: str, pattern: str) -> bool:
    """Check if model name matches pattern.
    Supports:
    - Exact matches: haiku matches claudehaiku4520251001
    - Wildcards: gpt*, *llama*, t0*
    - Case-insensitive matching"""
    model_lower = model_name.lower()
    pattern_lower = pattern.lower()

    if '*' in pattern_lower or '?' in pattern_lower:
        return fnmatch(model_lower, pattern_lower)

    return pattern_lower in model_lower


def parse_selection_input(selection_input: str, num_choices: int) -> Tuple[bool, List[int]]:
    """Parse user input into selected indices.
    Returns (success, indices_or_empty_list).
    Input '0' or '' means no selection."""
    if selection_input == '0' or selection_input == '':
        return True, []
    try:
        indices = [int(x) - 1 for x in selection_input.split()]
        return True, indices
    except ValueError:
        return False, []


def validate_selection_indices(indices: List[int], num_choices: int) -> Tuple[bool, Optional[str]]:
    """Validate selected indices are within range.
    Returns (valid, error_message_or_None)."""
    if any(idx < 0 or idx >= num_choices for idx in indices):
        return False, "Invalid selection. Please enter valid numbers."
    return True, None


def extract_selection_from_indices(choices: List[str], indices: List[int]) -> List[str]:
    """Extract selected items from choices by indices.
    Assumes indices are already validated."""
    return [choices[idx] for idx in indices]


def extract_metadata_values(
    metadata: dict,
    experiments: Set[str],
    models: Set[str],
    temperatures: Set[float]
) -> None:
    """Extract experiment, model, and temperature values from parsed filename metadata.
    Mutates the three sets in place."""
    if metadata.get("experiment"):
        experiments.add(metadata["experiment"])
    if metadata.get("model"):
        models.add(metadata["model"])
    if metadata.get("temperature") is not None:
        temperatures.add(metadata["temperature"])


def should_collect_from_file(file_path: Path) -> bool:
    """Check if file should be processed for metadata value collection."""
    if not file_path.is_file():
        return False
    if file_path.name in SKIP_PATTERNS or is_summary_file(file_path.name):
        return False
    if not is_standard_filename(file_path.name):
        return False
    return True


def collect_available_values(results_dir: Path = None) -> Tuple[List[str], List[str], List[float]]:
    """Scan results directory and collect available experiments, models, temperatures.

    Args:
        results_dir: Path to results directory. Defaults to DEFAULT_RESULTS_DIR.

    Returns:
        (sorted_experiments, sorted_models, sorted_temperatures)"""
    if results_dir is None:
        results_dir = DEFAULT_RESULTS_DIR

    experiments = set()
    models = set()
    temperatures = set()

    if not results_dir.exists():
        return [], [], []

    for file_path in results_dir.iterdir():
        if not should_collect_from_file(file_path):
            continue

        try:
            metadata = parse_filename_metadata(file_path.name)
            extract_metadata_values(metadata, experiments, models, temperatures)
        except Exception:
            pass

    return sorted(experiments), sorted(models), sorted(temperatures)


def build_selection_requests(
    experiments: List[str],
    models: List[str],
    temperatures: List[TemperatureChoice]
) -> List[SelectionRequest]:
    """Build SelectionRequest objects for interactive mode.

    Returns list of requests (for experiments, models-to-exclude, temperatures) in that order."""
    requests = []

    if experiments:
        requests.append(SelectionRequest(
            title="Available Experiments",
            choices=experiments,
            allow_multiple=True,
            description="Select experiments to include (one or more)",
            skip_label="include all experiments",
        ))

    if models:
        requests.append(SelectionRequest(
            title="Available Models to Exclude",
            choices=models,
            allow_multiple=True,
            description="Select models to exclude from analysis",
            skip_label="exclude none",
        ))

    if temperatures:
        requests.append(SelectionRequest(
            title="Available Temperatures",
            choices=[t.label for t in temperatures],
            values=[t.value for t in temperatures],
            allow_multiple=True,
            description="Select temperatures to include",
            skip_label="include all temperatures, model default included",
        ))

    return requests


def results_json_from_args(description: str) -> str:
    """
    Command-line handling shared by the results_to_*.py scripts.

    Accepts either a results file path (positional) or a folder to look in: -t/--target
    FOLDER (the folder summarize.py -t wrote to; default the current folder), optionally
    with -e/--experiment NAME. In a folder, the newest <experiment>_<stamp>_results.json
    is used (for NAME if given), falling back to a legacy results.json; the chosen file is
    printed. Exits with a usage error naming the file or folder if nothing is found.
    -h/--help is provided.

    Returns the results file path; each script writes its output next to it.
    """
    parser = _results_args_parser(description)
    args = parser.parse_args()
    if args.results_file:
        if args.experiment:
            parser.error("-e/--experiment selects a file in a folder; it cannot be combined with RESULTS_FILE")
        results_file = Path(args.results_file)
    else:
        results_file = _find_in_folder(parser, Path(args.target or "."), args.experiment)
    if not results_file.is_file():
        parser.error(f"results file not found: {results_file}")
    return str(results_file)


def _find_in_folder(parser: argparse.ArgumentParser, folder: Path, experiment: Optional[str]) -> Path:
    """The newest results file in folder (for experiment if given), announced; usage error if none."""
    results_file = find_results_file(folder, experiment)
    if results_file is None:
        wanted = f"{experiment}_*_results.json" if experiment else "*_results.json or results.json"
        parser.error(f"no results file ({wanted}) found in {folder}")
    print(f"Using results file: {results_file}")
    return results_file


def _results_args_parser(description: str) -> argparse.ArgumentParser:
    """Argument parser for results_json_from_args: RESULTS_FILE or -t/--target (not both), and -e."""
    parser = argparse.ArgumentParser(description=description)
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("results_file", nargs="?", default=None,
                        help="path to a results file (default: the newest *_results.json in the current folder, "
                             "else results.json)")
    choice.add_argument("-t", "--target",
                        help="folder holding summarize.py's results files (e.g. results); output is written there")
    parser.add_argument("-e", "--experiment",
                        help="use the newest results file for this experiment (<experiment>_<stamp>_results.json)")
    return parser
