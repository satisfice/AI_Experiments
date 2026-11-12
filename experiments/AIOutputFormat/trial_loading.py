#!/usr/bin/env python3
"""Trial loading and metadata parsing: reading and processing result files.

Handles file loading, parsing, metadata extraction, and trial aggregation. Each trial's
completion status, token usage and timing come from the call log (MongoDB, call_records.py),
matched to the output file by its stem."""

import re
import click
import traceback
from pathlib import Path
from collections import Counter
from typing import Optional, Tuple, List

from call_records import trial_call_metadata
from config import abbreviate_model_name
from process_single_file import (
    extract_code_block, parse_filename_metadata, parse_cleanup_keys,
    detect_format_style, reorder_metadata, FORMAT_MAP, PARSERS, process_and_track,
    is_standard_filename
)
from parsing_common import strip_unbalanced_codefence
from data_models import Trial, QualityContext, AggregationState, TrialKey
from cli_helpers import matches_model_pattern
from file_io import is_summary_file

# Result files are read from options.target_dir (results/ unless summarize.py -t is given).
SKIP_EXTENSIONS = {".xlsx", ".log"}
SKIP_PATTERNS = {"spreadsheet.csv"}  # besides summary files (file_io.is_summary_file)


def _matches_format_type(ext, format_type):
    """Check if file extension matches requested format type."""
    if not format_type:
        return True
    if ext.lstrip('.').lower() == format_type.lower():
        return True
    if FORMAT_MAP.get(ext) == format_type:
        return True
    return False


def _is_output_file_name(name):
    """True for a model output file name: not a summary or other skipped file, and in the
    standard TIMESTAMP-EXPERIMENT-... form."""
    return name not in SKIP_PATTERNS and not is_summary_file(name) and is_standard_filename(name)


def _should_attempt_result_file(file_path, filename_filter, format_type):
    """Pre-filter for result-file scan: return lowercase extension or None if should skip."""
    if not file_path.is_file() or not _is_output_file_name(file_path.name):
        return None
    if filename_filter and filename_filter not in file_path.name:
        return None
    ext = file_path.suffix.lower()
    if not ext or not _matches_format_type(ext, format_type):
        return None
    return ext


def _read_result_file_content(file_path):
    """Read result file content, trying utf-8 then utf-16. Returns None on failure."""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return f.read()
    except UnicodeDecodeError:
        try:
            with open(file_path, 'r', encoding='utf-16') as f:
                return f.read()
        except UnicodeDecodeError:
            return None


def _check_experiment_filter(filename_metadata, experiment):
    """Check if file's experiment matches filter."""
    if experiment and filename_metadata.get("experiment") != experiment:
        return False
    return True


def _check_model_filters(filename_metadata, model, exclude_model):
    """Check if file's model passes inclusion and exclusion filters."""
    file_model = filename_metadata.get("model")
    if model and file_model != model:
        return False
    if exclude_model and any(matches_model_pattern(file_model, pattern) for pattern in exclude_model):
        return False
    return True


def _check_temperature_filter(filename_metadata, temperature):
    """Check if file's temperature matches filter."""
    if temperature is None:
        return True
    file_temp = filename_metadata.get("temperature")
    try:
        temp_filter = float(temperature)
    except (ValueError, TypeError):
        return False
    return file_temp == temp_filter


def _check_timestamp_filter(file_name, timestamp):
    """Check if file's timestamp matches filter."""
    if not timestamp:
        return True
    file_timestamp = Path(file_name).stem.split('-')[0]
    return file_timestamp == timestamp


def _passes_metadata_filters(filename_metadata, file_name, experiment, model, exclude_model, temperature, timestamp):
    """Check whether a file's parsed filename metadata passes all active filters."""
    return (
        _check_experiment_filter(filename_metadata, experiment) and
        _check_model_filters(filename_metadata, model, exclude_model) and
        _check_temperature_filter(filename_metadata, temperature) and
        _check_timestamp_filter(file_name, timestamp)
    )


def _is_txt1_leading_number_exception(issue_type, ext, instance):
    """Check if this is txt1 file with leading number (expected, not a quality issue)."""
    if issue_type != "leading_punctuation" or ext != '.txt1':
        return False
    return bool(re.match(r'^\d+[\.\)\-\s]', instance))


def _trial_key(trial):
    """Build the TrialKey identifying a Trial from its metadata."""
    return TrialKey(
        trial.metadata.get("model", "unknown"),
        str(trial.metadata.get("temperature", "unknown")),
        trial.format,
        trial.metadata.get("formatHardness", "unknown"),
        trial.metadata.get("experiment", "unknown"),
        trial.metadata.get("prompt", "unknown")
    )


def _track_item_level_issues(item_issues, issue_type, trial, quality_ctx):
    """Track a single item-level quality issue."""
    trial_key = _trial_key(trial)
    instance = item_issues.get(issue_type)
    if not instance or _is_txt1_leading_number_exception(issue_type, trial.extension, instance):
        return
    quality_ctx.output[trial_key.model][trial_key.temperature][trial_key.format][trial_key.format_hardness][trial_key.experiment][trial_key.prompt][issue_type].add(instance)
    if instance not in quality_ctx.instances[trial_key.model][trial_key.temperature][trial_key.format][trial_key.format_hardness][trial_key.experiment][trial_key.prompt][issue_type]:
        quality_ctx.instances[trial_key.model][trial_key.temperature][trial_key.format][trial_key.format_hardness][trial_key.experiment][trial_key.prompt][issue_type][instance] = trial.filename


def _track_repeated_sequence_issue(item_issues, trial, quality_ctx):
    """Track repeated_sequence issue using filename as instance."""
    trial_key = _trial_key(trial)
    if item_issues.get("repeated_sequence"):
        quality_ctx.output[trial_key.model][trial_key.temperature][trial_key.format][trial_key.format_hardness][trial_key.experiment][trial_key.prompt]["repeated_sequence"].add(trial.filename)
        if trial.filename not in quality_ctx.instances[trial_key.model][trial_key.temperature][trial_key.format][trial_key.format_hardness][trial_key.experiment][trial_key.prompt]["repeated_sequence"]:
            quality_ctx.instances[trial_key.model][trial_key.temperature][trial_key.format][trial_key.format_hardness][trial_key.experiment][trial_key.prompt]["repeated_sequence"][trial.filename] = trial.filename


def _track_format_level_issues(format_issues, trial, quality_ctx):
    """Track format-level quality issues from metadata."""
    trial_key = _trial_key(trial)
    for fs_label in format_issues:
        quality_ctx.output[trial_key.model][trial_key.temperature][trial_key.format][trial_key.format_hardness][trial_key.experiment][trial_key.prompt][fs_label].add(trial.filename)
        if trial.filename not in quality_ctx.instances[trial_key.model][trial_key.temperature][trial_key.format][trial_key.format_hardness][trial_key.experiment][trial_key.prompt][fs_label]:
            quality_ctx.instances[trial_key.model][trial_key.temperature][trial_key.format][trial_key.format_hardness][trial_key.experiment][trial_key.prompt][fs_label][trial.filename] = trial.filename


def _track_item_quality_issues(trial, quality_ctx):
    """Track item-level and format-level quality issues into quality_ctx."""
    if "itemIssues" in trial.metadata:
        item_issues = trial.metadata["itemIssues"]
        for issue_type in ["leading_punctuation", "trailing_punctuation", "internal_punctuation",
                           "exceeds_max_length", "preamble_leak", "markup_artifact", "repeated_chars"]:
            _track_item_level_issues(item_issues, issue_type, trial, quality_ctx)
        _track_repeated_sequence_issue(item_issues, trial, quality_ctx)
    if "formatIssues" in trial.metadata:
        _track_format_level_issues(trial.metadata["formatIssues"], trial, quality_ctx)


def create_trial_from_file(
    file_path: Path,
    max_item_length: int,
    options,
    call_metadata: Optional[dict] = None
) -> Tuple[Optional[Trial], Optional[str]]:
    """Attempt to create a Trial from a file. call_metadata is this file's call-log fields
    (call_records.trial_metadata), or None if it has no call-log records.

    Returns (Trial, skip_reason) where skip_reason is None if successful,
    or a string explaining why the file was skipped."""
    ext = _should_attempt_result_file(file_path, options.filename_filter, options.format_type)
    if ext is None:
        return None, None  # Silent skip (doesn't match filters)

    if ext in SKIP_EXTENSIONS:
        return None, f"extension {ext} skipped"

    content = _read_result_file_content(file_path)
    if content is None:
        return None, f"encoding error"

    if ext not in PARSERS:
        return None, f"no parser for {ext}"

    items, metadata, source_items = _parse_and_build_file_metadata(file_path, content, ext, max_item_length, options)
    if items is None:
        return None, None  # Filtered by metadata
    metadata = _finish_metadata(metadata, call_metadata, content)

    format_type = FORMAT_MAP.get(ext, ext)
    trial = Trial(
        filename=file_path.name,
        format=format_type,
        extension=ext,
        items=items,
        metadata=metadata,
        source_items=source_items
    )
    return trial, None


def _merge_cleanup_metadata(metadata: dict, codeblock_cleanups: List[str], parser_cleanups: List[str]) -> None:
    """Merge cleanup information from multiple sources into metadata."""
    all_cleanups = codeblock_cleanups + parser_cleanups
    if metadata.get("processingCleanups"):
        all_cleanups.extend(metadata.pop("processingCleanups"))
    if all_cleanups:
        cleanup_dict = parse_cleanup_keys(all_cleanups)
        if cleanup_dict:
            metadata["cleanup"] = cleanup_dict


def _merge_format_issues(metadata: dict, parser_quality_issues: List[str]) -> None:
    """Merge format-level issues from multiple sources into metadata."""
    format_issues = []
    if parser_quality_issues:
        format_issues.extend(parser_quality_issues)
    if metadata.get("processingQualityIssues"):
        format_issues.extend(metadata.pop("processingQualityIssues"))
    if format_issues:
        metadata["formatIssues"] = format_issues


def _merge_call_metadata(metadata: dict, call_metadata: Optional[dict], content: str) -> None:
    """Merge the trial's call-log fields (responseComplete, incompleteReason, maxOutputTokens,
    effort, servedModel, usage, timing) into metadata, adding usage.outputChars (the length
    of the saved text). Nothing is added for a file with no call-log records."""
    if not call_metadata:
        return
    metadata.update(call_metadata)
    metadata["usage"] = {**call_metadata.get("usage", {}), "outputChars": len(content)}


def _flag_incomplete_response(metadata: dict) -> None:
    """Report a response the model did not finish (call log: responseComplete false, e.g.
    cut off at the output-token cap) as the "incomplete-response" quality issue."""
    if metadata.get("responseComplete") is False:
        metadata.setdefault("formatIssues", []).append("incomplete-response")


def _parse_content(content: str, ext: str):
    """Extract a complete code block if there is one, else strip a lone opening or
    closing fence ("unbalanced-codefence"), then run the format's parser.

    Returns (items, had_codeblock, codeblock_cleanups, parser_cleanups, parser_quality_issues)."""
    cleaned_content, had_codeblock, codeblock_cleanups = extract_code_block(content)
    lone_fence = False
    if not had_codeblock:
        cleaned_content, lone_fence = strip_unbalanced_codefence(cleaned_content)
    items, parser_cleanups, parser_quality_issues = PARSERS[ext](cleaned_content)
    if lone_fence:
        codeblock_cleanups.append("Strip-Unbalanced-Codefence")
        parser_quality_issues.append("unbalanced-codefence")
    return items, had_codeblock, codeblock_cleanups, parser_cleanups, parser_quality_issues


def _duplicate_counts(items: List[str]) -> dict:
    """Duplicate counts for one trial's (cleaned) items:
    duplicatedItems = how many distinct items occur more than once;
    totalDuplicates = every occurrence beyond each item's first.
    E.g. [cat, cat, cat, dog, dog, eel] -> duplicatedItems 2, totalDuplicates 3."""
    repeated = [count for count in Counter(items).values() if count > 1]
    return {"duplicatedItems": len(repeated), "totalDuplicates": sum(count - 1 for count in repeated)}


def _parse_and_build_file_metadata(
    file_path: Path,
    content: str,
    ext: str,
    max_item_length: int,
    options
) -> Tuple[Optional[List[str]], Optional[dict], Optional[list]]:
    """Parse file content and build its metadata from the content and the filename (the
    call-log fields are added afterwards by _finish_metadata).

    Returns (items, metadata, source_items) or (None, None, None) if filtered out.
    source_items is a copy of the parser's items taken before cleanup (process_and_track)."""
    items, had_codeblock, codeblock_cleanups, parser_cleanups, parser_quality_issues = _parse_content(content, ext)

    filename_metadata = parse_filename_metadata(file_path.name)

    if not _passes_metadata_filters(filename_metadata, file_path.name, options.experiment,
                                     options.model, options.exclude_model, options.temperature, options.timestamp):
        return None, None, None

    source_items = list(items)  # raw parser output, kept for unique_source_items.txt
    # Process and track normalization
    items, processing, metadata = process_and_track(items, ext, max_item_length)

    # Merge all metadata sources
    metadata.update(processing)
    if had_codeblock:
        metadata["codeblock"] = True
    metadata["format"] = FORMAT_MAP.get(ext, "unknown")
    metadata["formatStyle"] = detect_format_style(content, ext)

    # Merge cleanup and quality issue metadata
    _merge_cleanup_metadata(metadata, codeblock_cleanups, parser_cleanups)
    _merge_format_issues(metadata, parser_quality_issues)

    # Merge filename metadata
    metadata.update(filename_metadata)
    metadata.update(_duplicate_counts(items))
    return items, metadata, source_items


def _finish_metadata(metadata: dict, call_metadata: Optional[dict], content: str) -> dict:
    """Add the trial's call-log fields (see _merge_call_metadata), flag an incomplete
    response, and return the metadata in its standard key order."""
    _merge_call_metadata(metadata, call_metadata, content)
    _flag_incomplete_response(metadata)
    return reorder_metadata(metadata)


def update_aggregations_from_trial(trial: Trial, state: AggregationState) -> None:
    """Update all aggregation dicts from a Trial."""
    model_name = abbreviate_model_name(trial.metadata.get("model", "unknown"))
    temp_value = trial.metadata.get("temperature", "unknown")
    prompt_name = trial.metadata.get("prompt", "unknown")
    hardness_value = trial.metadata.get("formatHardness", "unknown")
    experiment_value = trial.metadata.get("experiment", "unknown")

    # Track cleanup rules
    for rule_name in trial.metadata.get("cleanup", {}).keys():
        state.cleanup_rules_agg[model_name][str(temp_value)][trial.format][hardness_value][experiment_value][prompt_name][rule_name] += 1

    # Note: "case" is deliberately left in trial.metadata here, not stripped --
    # TrialSet.detect_case_inconsistencies() reads it later, after every trial in
    # every set has been through this function. It (and "consistentCase") is
    # stripped from metadata afterward, in _compute_quality_and_consistency,
    # once detection no longer needs it.

    # Track format styles
    state.format_style_counts[model_name][str(temp_value)][trial.format][hardness_value][experiment_value][prompt_name][trial.metadata.get("formatStyle", "unknown")] += 1
    for fs_label in trial.metadata.get("formatIssues", []):
        state.format_style_counts[model_name][str(temp_value)][trial.format][hardness_value][experiment_value][prompt_name][fs_label] += 1

    # Track quality issues
    quality_ctx = QualityContext(output=state.quality_issues_output, instances=state.quality_issues_instances)
    _track_item_quality_issues(trial, quality_ctx)

    # Track item counts
    state.item_count_stats[model_name][str(temp_value)][trial.format][hardness_value][experiment_value].append(len(trial.items))

    # Add to consolidated
    state.consolidated[trial.extension].append({
        "filename": trial.filename,
        "metadata": trial.metadata,
        "items": trial.items
    })


def _track_trial_items(trial: Trial, state: AggregationState) -> None:
    """Track a trial's source items: the parser's items before cleanup, as written
    (non-strings, which some parsers return, as their string form)."""
    for item in trial.source_items:
        if item:
            state.source_items.add(item if isinstance(item, str) else str(item))


def _track_zero_item_file(trial: Trial, state: AggregationState) -> None:
    """Track files with zero items."""
    if trial.metadata.get("itemCount") == 0:
        state.zero_item_files.append(trial.filename)


def _handle_trial_load_error(file_path: Path, error: Exception, verbose: bool, state: AggregationState) -> None:
    """Handle errors during trial loading."""
    click.echo(f"Error loading {file_path.name}: {error}")
    if verbose:
        click.echo(traceback.format_exc())
    state.skipped_trials.append(file_path.name)


def _process_loaded_trial(trial: Trial, state: AggregationState) -> None:
    """Process a successfully loaded trial."""
    _track_trial_items(trial, state)
    _track_zero_item_file(trial, state)
    click.echo(f"Loaded: {trial.filename} ({len(trial.items)} items)")


def _load_call_metadata(file_paths: List[Path]) -> dict:
    """Call-log fields for every output file among file_paths: stem -> trial metadata."""
    stems = [p.stem for p in file_paths if _is_output_file_name(p.name)]
    click.echo(f"Reading the call log for {len(stems)} output files...")
    call_metadata = trial_call_metadata(stems)
    click.echo(f"Call log: records found for {len(call_metadata)} of {len(stems)} output files "
               f"(outputs made before the call log have none)")
    return call_metadata


def collect_trials(
    max_item_length: int,
    verbose: bool,
    options,
    state: AggregationState
) -> Tuple[List[Trial], int]:
    """Scan the result files in options.target_dir and load them as Trial objects, with each
    one's call-log fields (read from MongoDB in one pass before the files are parsed).

    Returns (trials, file_count).
    Tracks skipped files and reports progress.
    Raises call_log.CallLogUnavailable if MongoDB cannot be read."""
    trials = []
    file_count = 0
    file_paths = sorted(options.target_dir.iterdir())
    call_metadata = _load_call_metadata(file_paths)

    for file_path in file_paths:
        try:
            trial, skip_reason = create_trial_from_file(file_path, max_item_length, options,
                                                        call_metadata.get(file_path.stem))

            if trial is None:
                if skip_reason:
                    click.echo(f"Skipping ({skip_reason}): {file_path.name}")
                    state.skipped_trials.append(file_path.name)
                continue

            _process_loaded_trial(trial, state)
            trials.append(trial)
            file_count += 1

        except Exception as e:
            _handle_trial_load_error(file_path, e, verbose, state)
            continue

    return trials, file_count


def process_trial_set(trial_set, state: AggregationState) -> None:
    """Process all trials in a set: update consolidated data and aggregations."""
    for trial in trial_set.trials:
        update_aggregations_from_trial(trial, state)
