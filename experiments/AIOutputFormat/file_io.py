#!/usr/bin/env python3
"""File I/O operations: reading, writing, and managing result files.

Handles JSON output, unique items files, skip summaries, and the naming and lookup of
summary files.

Each summarize.py run writes its summary files with one shared prefix,
<experiment>_<YYYYMMDDHHMMSS>_ (or all_<YYYYMMDDHHMMSS>_ when the trials span several
experiments), e.g. animals_2611_20261109181500_results.json and ..._quality.json.
Files from before this naming (plain results.json, quality.json, ...) are still read."""

import json
import re
import click
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set

from process_single_file import extract_first_alpha_string

# Summary file kinds, written to the target folder (results/ unless summarize.py -t is given)
# as <prefix>_<kind>; see summary_prefix(). The bare names are the pre-prefix (legacy) files.
RESULTS_FILENAME = "results.json"
QUALITY_FILENAME = "quality.json"
UNIQUE_ITEMS_FILENAME = "unique_items.txt"
UNIQUE_SOURCE_ITEMS_FILENAME = "unique_source_items.txt"
SUMMARY_KINDS = (RESULTS_FILENAME, QUALITY_FILENAME, UNIQUE_ITEMS_FILENAME, UNIQUE_SOURCE_ITEMS_FILENAME)
ALL_EXPERIMENTS = "all"  # prefix name when the summarized trials span several experiments
STAMPED_RESULTS_RE = re.compile(r"^(?P<experiment>.+)_(?P<stamp>\d{14})_results\.json$")


def experiments_in(consolidated_dict: Dict) -> Set[str]:
    """The experiment names of all entries in a consolidated results dict."""
    return {entry.get("metadata", {}).get("experiment", "unknown")
            for entries in consolidated_dict.values() for entry in entries}


def summary_prefix(experiments: Iterable[str], stamp: Optional[str] = None) -> str:
    """<experiment>_<stamp> for a single experiment, all_<stamp> otherwise. stamp defaults
    to now as YYYYMMDDHHMMSS (the output-file timestamp form)."""
    names = set(experiments)
    name = next(iter(names)) if len(names) == 1 else ALL_EXPERIMENTS
    return f"{name}_{stamp or datetime.now().strftime('%Y%m%d%H%M%S')}"


def summary_path(folder: Path, prefix: str, kind: str) -> Path:
    """folder/<prefix>_<kind>, e.g. results/animals_2611_20261109181500_quality.json."""
    return folder / f"{prefix}_{kind}"


def companion_path(results_path: Path, kind: str) -> Path:
    """The file of another kind from the same summarize run as results_path
    (..._results.json -> ..._quality.json; legacy results.json -> quality.json)."""
    prefix = results_path.name[:-len(RESULTS_FILENAME)]
    return results_path.with_name(prefix + kind)


def is_summary_file(name: str) -> bool:
    """True for a summary file name, prefixed or legacy (never a model output file)."""
    return any(name == kind or name.endswith("_" + kind) for kind in SUMMARY_KINDS)


def find_results_file(folder: Path, experiment: Optional[str] = None) -> Optional[Path]:
    """The newest (by stamp) prefixed results file in folder, for experiment if given (an
    all_ file counts only when no experiment is given); else the legacy results.json if
    present; else None."""
    matches = []
    for path in Path(folder).glob("*_" + RESULTS_FILENAME):
        match = STAMPED_RESULTS_RE.match(path.name)
        if match and experiment in (None, match["experiment"]):
            matches.append((match["stamp"], path.name, path))
    if matches:
        return max(matches)[2]
    legacy = Path(folder) / RESULTS_FILENAME
    return legacy if legacy.is_file() else None


def _write_json(data: Dict, path: Path) -> None:
    """Write data as indented UTF-8 JSON."""
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def _print_consolidation_stats(consolidated_dict: Dict) -> None:
    """Print files and items per format, and the total item count."""
    total_items = 0
    for ext in sorted(consolidated_dict):
        items = consolidated_dict[ext]
        item_count = sum(len(entry['items']) for entry in items)
        total_items += item_count
        click.echo(f"  {ext}: {len(items)} files, {item_count} items")
    click.echo(f"Total items: {total_items}")


def write_results_and_quality_json(consolidated_dict: Dict, quality_issues_dict: Dict, options) -> None:
    """Write <prefix>_results.json (always) and <prefix>_quality.json (if any issues exist)
    to options.target_dir.

    options is a data_models.ReportOptions (file_count, verbose, target_dir, prefix).
    Prints summary stats if options.verbose is set."""
    results_file = summary_path(options.target_dir, options.prefix, RESULTS_FILENAME)
    quality_file = summary_path(options.target_dir, options.prefix, QUALITY_FILENAME)
    _write_json(consolidated_dict, results_file)
    click.echo(f"Wrote {results_file}")
    if options.verbose:
        click.echo(f"\nConsolidated {options.file_count} files into {results_file}")
        click.echo(f"File types: {', '.join(sorted(consolidated_dict))}")
    if quality_issues_dict:
        _write_json(quality_issues_dict, quality_file)
        if options.verbose:
            click.echo(f"Wrote quality issues to {quality_file}")
    if options.verbose:
        _print_consolidation_stats(consolidated_dict)


def print_skip_summary(skipped_trials: List[str], zero_item_files: List[str]) -> None:
    """Print the skipped-trials and zero-item-files summaries, if any."""
    if skipped_trials:
        click.echo(f"Skipped {len(skipped_trials)} trials:")
        for trial_name in sorted(skipped_trials):
            click.echo(f"  {trial_name}")

    if zero_item_files:
        click.echo(f"Files with 0 items ({len(zero_item_files)}):")
        for filename in sorted(zero_item_files):
            click.echo(f"  {filename}")


def collect_unique_items_from_consolidated(consolidated_dict: Dict) -> Set[str]:
    """Collect all unique non-empty items from consolidated dict."""
    unique_set = set()
    for ext_key in consolidated_dict:
        for entry in consolidated_dict[ext_key]:
            for item in entry.get("items", []):
                if item:
                    unique_set.add(item)
    return unique_set


def write_items_to_file(sorted_items: List[str], file_path: Path) -> None:
    """Write sorted items to file, one per line."""
    with open(file_path, 'w', encoding='utf-8') as f:
        for item in sorted_items:
            f.write(item + '\n')


def escape_line_breaks(item: str) -> str:
    """Write a line break inside an item as the two characters \\n (and \\r), so that
    each line of an items file is exactly one item."""
    return item.replace("\r", "\\r").replace("\n", "\\n")


def write_unique_items_file(consolidated_dict: Dict, unique_items_file: Path, verbose: bool) -> None:
    """Write unique_items_file (<prefix>_unique_items.txt): all non-empty items across
    entries, deduplicated and sorted. Line breaks inside an item are escaped
    (escape_line_breaks) so each line is exactly one item."""
    unique_set = collect_unique_items_from_consolidated(consolidated_dict)
    sorted_items = sorted(unique_set)
    write_items_to_file([escape_line_breaks(item) for item in sorted_items], unique_items_file)
    if verbose:
        click.echo(f"Wrote {len(sorted_items)} unique items to {unique_items_file}")


def write_unique_source_items_file(source_items: Set[str], source_items_file: Path, verbose: bool) -> None:
    """Write raw parsed source items (before processing) to source_items_file
    (<prefix>_unique_source_items.txt), sorted by first alphabetical string
    (case-insensitive), then by the whole item, preserving original case. The second key
    breaks ties ("77. Aardvark", "80. Aardvark"), which otherwise came out in set order and
    changed from run to run. Line breaks inside an item are escaped (escape_line_breaks)
    so that each line is exactly one item."""
    sorted_source_items = sorted(source_items, key=lambda item: (extract_first_alpha_string(item), item))
    write_items_to_file([escape_line_breaks(item) for item in sorted_source_items], source_items_file)
    if verbose:
        click.echo(f"Wrote {len(sorted_source_items)} unique source items to {source_items_file}")
