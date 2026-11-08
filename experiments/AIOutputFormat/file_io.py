#!/usr/bin/env python3
"""File I/O operations: reading, writing, and managing result files.

Handles JSON output, unique items files, and skip summaries."""

import json
import click
from pathlib import Path
from typing import Dict, List, Set

from process_single_file import extract_first_alpha_string

# Summary file names, written to the target folder (results/ unless summarize.py -t is given)
RESULTS_FILENAME = "results.json"
QUALITY_FILENAME = "quality.json"
UNIQUE_ITEMS_FILENAME = "unique_items.txt"
UNIQUE_SOURCE_ITEMS_FILENAME = "unique_source_items.txt"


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
    """Write results.json (always) and quality.json (if any issues exist) to options.target_dir.

    options is a data_models.ReportOptions (file_count, verbose, target_dir).
    Prints summary stats if options.verbose is set."""
    results_file = options.target_dir / RESULTS_FILENAME
    quality_file = options.target_dir / QUALITY_FILENAME
    _write_json(consolidated_dict, results_file)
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


def write_unique_items_file(consolidated_dict: Dict, target_dir: Path, verbose: bool) -> None:
    """Write target_dir/unique_items.txt: all non-empty items across entries,
    deduplicated and sorted."""
    unique_set = collect_unique_items_from_consolidated(consolidated_dict)
    sorted_items = sorted(unique_set)
    unique_items_file = target_dir / UNIQUE_ITEMS_FILENAME
    write_items_to_file(sorted_items, unique_items_file)
    if verbose:
        click.echo(f"Wrote {len(sorted_items)} unique items to {unique_items_file}")


def write_unique_source_items_file(source_items: Set[str], target_dir: Path, verbose: bool) -> None:
    """Write raw parsed source items (before processing) to target_dir/unique_source_items.txt,
    sorted by first alphabetical string (case-insensitive), preserving original case."""
    sorted_source_items = sorted(source_items, key=extract_first_alpha_string)
    source_items_file = target_dir / UNIQUE_SOURCE_ITEMS_FILENAME
    write_items_to_file(sorted_source_items, source_items_file)
    if verbose:
        click.echo(f"Wrote {len(sorted_source_items)} unique source items to {source_items_file}")
