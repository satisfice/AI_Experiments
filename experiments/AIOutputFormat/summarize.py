#!/usr/bin/env python3

import json
import click
from dataclasses import dataclass
from pathlib import Path

from call_log import CallLogUnavailable
from utils import format_error
from format_registry import format_name, inconsistency_issue_formats
from issue_registry import ISSUE_TYPES
from cli_helpers import (
    parse_selection_input, validate_selection_indices, collect_available_values,
    build_selection_requests, normalize_temperature_filter, temperature_choices
)
from reporting import (
    print_analysis_report
)
from file_io import (
    write_results_and_quality_json, print_skip_summary,
    write_unique_items_file, write_unique_source_items_file,
    experiments_in, summary_prefix, summary_path, UNIQUE_ITEMS_FILENAME, UNIQUE_SOURCE_ITEMS_FILENAME
)
from trial_loading import collect_trials, process_trial_set
from data_models import (
    TrialKey, QualityContext, TrialSet, AggregationState,
    QualityAnalysisResults, ReportOptions, ReportContext, SummarizeFilters, DEFAULT_TARGET_DIR
)


def _record_case_inconsistencies_for_set(trial_set, inconsistencies, quality_ctx):
    """Record case inconsistencies detected in a trial set into quality_ctx."""
    for case_val, instance_filename in inconsistencies.items():
        quality_ctx.record(trial_set.key, "inconsistent-case", case_val, instance_filename)


def _flag_case_inconsistencies(trial_sets, quality_ctx):
    """Detect and record case inconsistencies across all trial sets."""
    for trial_set in trial_sets.values():
        inconsistencies = trial_set.detect_case_inconsistencies()
        _record_case_inconsistencies_for_set(trial_set, inconsistencies, quality_ctx)


def _record_format_rule_inconsistencies_for_set(trial_set, inconsistencies, quality_ctx, issue_key):
    """Record format rule inconsistencies detected in a trial set into quality_ctx."""
    for rule, instance_filename in inconsistencies.items():
        quality_ctx.record(trial_set.key, issue_key, rule, instance_filename)


def _flag_format_inconsistencies(trial_sets, quality_ctx, format_label, issue_key):
    """Detect and record format rule inconsistencies for a specific format across all trial sets."""
    for trial_set in trial_sets.values():
        if trial_set.format != format_label:
            continue
        inconsistencies = trial_set.detect_format_rule_inconsistencies()
        _record_format_rule_inconsistencies_for_set(trial_set, inconsistencies, quality_ctx, issue_key)


def _describe_active_filters(options):
    """Build a list of human-readable descriptions of which filters are active,
    for the startup echo line."""
    filters_applied = []
    if options.filename_filter:
        filters_applied.append(f"filename: {options.filename_filter}")
    if options.experiments:
        filters_applied.append(f"experiment: {', '.join(options.experiments)}")
    if options.model:
        filters_applied.append(f"model: {options.model} (include only)")
    if options.exclude_model:
        filters_applied.append(f"exclude-model: {', '.join(options.exclude_model)}")
    if options.format_type:
        filters_applied.append(f"format: {options.format_type}")
    if options.timestamp:
        filters_applied.append(f"timestamp: {options.timestamp}")
    if options.temperatures:
        filters_applied.append(f"temperature: {', '.join(options.temperatures)}")
    return filters_applied


def _compute_format_consistency(consolidated_dict, treatment_fields):
    """Detect treatment consistency for each trial set: tracks all fields that
    indicate how output was structured or cleaned up, grouped by TrialKey.
    Returns {TrialKey: {field: [values]}}."""
    format_consistency = {}
    for ext, entries in consolidated_dict.items():
        format_type = format_name(ext)
        for entry in entries:
            metadata = entry["metadata"]
            key = TrialKey.from_metadata(metadata, format_type)
            if key not in format_consistency:
                format_consistency[key] = {field: [] for field in treatment_fields}

            for field in treatment_fields:
                # codeblock is absent when False; treat absence as False
                format_consistency[key][field].append(metadata.get(field, False))
    return format_consistency


# Per-trial fields that describe how output was structured or cleaned up; a trial set whose
# trials differ in any of them is inconsistent (consistentFormat false).
TREATMENT_FIELDS = ["formatStyle", "codeblock"]


@dataclass
class _QualityDataContext:
    """Context for building prompt data sections (tables keyed by TrialKey)."""
    quality: QualityContext
    format_consistency: dict
    format_style_counts: dict
    cleanup_rules_agg: dict
    issue_types: list
    treatment_fields: list


def _extract_quality_issues_for_prompt(trial_key, ctx):
    """Extract quality issues with sources for a prompt."""
    prompt_data = {}
    issues = ctx.quality.issues(trial_key)
    for issue_type in ctx.issue_types:
        raw_items = issues.get(issue_type, set())
        if raw_items:
            items_with_source = [{"instance": item, "source": ctx.quality.source(trial_key, issue_type, item, "unknown")}
                                 for item in raw_items]
            # Case-insensitive, then by exact text so instances differing only in case
            # ("Cat", "cat") come out in the same order on every run (raw_items is a set).
            items_with_source.sort(key=lambda x: (x["instance"].lower(), x["instance"]))
            prompt_data[issue_type] = items_with_source
    return prompt_data


def _compute_format_consistency_for_prompt(trial_key, prompt_data, ctx):
    """Compute format consistency for a prompt."""
    fc = ctx.format_consistency.get(trial_key, {})
    has_format_inconsistency = False

    # Every format with an inconsistency_issue in formats.json (before 2026-11-16 this table
    # was typed here and left out CSV and numberedText, so their sets were always "consistent").
    inconsistency_issue_types = inconsistency_issue_formats()
    if trial_key.format in inconsistency_issue_types:
        inconsistency_type = inconsistency_issue_types[trial_key.format]
        has_format_inconsistency = inconsistency_type in prompt_data and bool(prompt_data[inconsistency_type])

    if fc:
        varying = [f for f in ctx.treatment_fields if len(set(fc[f])) > 1]
        prompt_data["consistentFormat"] = len(varying) == 0 and not has_format_inconsistency
    else:
        prompt_data["consistentFormat"] = not has_format_inconsistency


def _extract_format_issues_for_prompt(trial_key, prompt_data, ctx):
    """Extract format style issues for a prompt."""
    style_counts = ctx.format_style_counts.get(trial_key, {})
    if style_counts:
        prompt_data["formatIssues"] = dict(style_counts)


def _extract_cleanup_rules_for_prompt(trial_key, prompt_data, ctx):
    """Extract cleanup rules for a prompt."""
    rules_counter = ctx.cleanup_rules_agg.get(trial_key, {})
    if rules_counter:
        prompt_data["cleanupRules"] = dict(sorted(rules_counter.items()))


def _build_prompt_data_section(trial_key, ctx):
    """Build quality issues, consistency, formatIssues, and cleanupRules for one prompt."""
    prompt_data = _extract_quality_issues_for_prompt(trial_key, ctx)
    _compute_format_consistency_for_prompt(trial_key, prompt_data, ctx)
    _extract_format_issues_for_prompt(trial_key, prompt_data, ctx)
    _extract_cleanup_rules_for_prompt(trial_key, prompt_data, ctx)
    return prompt_data


def _build_quality_issues_dict(trial_sets, format_consistency, state):
    """Build quality_issues_dict from trial sets and the aggregated state. Issue types are
    listed in quality_issues.json order (issue_registry)."""
    ctx = _QualityDataContext(
        quality=state.quality,
        format_consistency=format_consistency,
        format_style_counts=state.format_style_counts,
        cleanup_rules_agg=state.cleanup_rules_agg,
        issue_types=ISSUE_TYPES,
        treatment_fields=TREATMENT_FIELDS
    )

    quality_issues_dict = {}

    # Iterate through trial sets, one TrialKey at a time
    for trial_set in trial_sets.values():
        tk = trial_set.key
        prompt_data = _build_prompt_data_section(tk, ctx)
        quality_issues_dict \
            .setdefault(trial_set.model, {}) \
            .setdefault(trial_set.temperature, {}) \
            .setdefault(trial_set.format, {}) \
            .setdefault(trial_set.format_hardness, {}) \
            .setdefault(trial_set.experiment, {})[trial_set.prompt] = prompt_data

    return quality_issues_dict


def _group_trials_into_sets(trials):
    """Group trials by TrialKey (model, temperature, format, format_hardness, experiment, prompt).

    Returns a dict: {TrialKey: TrialSet}
    """
    sets_dict = {}
    for trial in trials:
        key = TrialKey.of_trial(trial)
        if key not in sets_dict:
            sets_dict[key] = TrialSet(key=key, trials=[])
        sets_dict[key].trials.append(trial)

    return sets_dict


def summarize_results(options):
    """
    Read all result files in options.target_dir by type, parse items, and summarize into a
    single JSON (<prefix>_results.json) plus <prefix>_quality.json and the unique-items files, written to the
    same folder. <prefix> is <experiment>_<YYYYMMDDHHMMSS>, or all_<YYYYMMDDHHMMSS> (file_io.summary_prefix).
    Structure: {filetype: [{filename: str, items: [...]}, ...], ...}

    Args:
        options: SummarizeFilters instance (see its field comments for details).
    """
    target_dir = options.target_dir
    if not target_dir.is_dir():
        click.echo(format_error("summarize", f"Target folder not found: {target_dir}"), err=True)
        return False
    click.echo(f"Target folder: {target_dir} (reading result files, writing summary files)")

    state = AggregationState()   # every table starts empty

    # Display filter parameters
    filters_applied = _describe_active_filters(options)
    if filters_applied:
        click.echo(f"Filters: {', '.join(filters_applied)}\n")

    # Collect and process trials (each trial's usage, timing and completion come from the call log)
    try:
        trials, file_count = collect_trials(options.max_item_length, options.verbose, options, state)
    except CallLogUnavailable as e:
        click.echo(format_error("summarize", f"{e}. Start MongoDB and run summarize.py again."), err=True)
        return False
    trial_sets = _group_trials_into_sets(trials)
    for trial_set in trial_sets.values():
        process_trial_set(trial_set, state)

    # Compute quality and consistency
    format_consistency, quality_issues_dict = _compute_quality_and_consistency(trial_sets, state)

    # Write results and reports
    quality_results = QualityAnalysisResults(
        quality_issues_dict=quality_issues_dict,
        format_consistency=format_consistency
    )
    report_options = ReportOptions(file_count=file_count, analysis=options.analysis, verbose=options.verbose,
                                   target_dir=target_dir, prefix=summary_prefix(experiments_in(state.consolidated)))
    return _write_results_and_reports(state, quality_results, report_options)


def _compute_quality_and_consistency(trial_sets, state):
    """Compute cross-trial consistency flags and build quality issues dict.
    Returns (format_consistency, quality_issues_dict)."""
    # Detect treatment consistency for each trial set.
    format_consistency = _compute_format_consistency(dict(state.consolidated), TREATMENT_FIELDS)

    # Compute cross-trial case inconsistency using trial sets.
    _flag_case_inconsistencies(trial_sets, state.quality)

    # Case-consistency detection is done with "case"/"consistentCase" now --
    # strip them so they don't clutter the final results.json metadata.
    for trial_set in trial_sets.values():
        for trial in trial_set.trials:
            trial.metadata.pop("case", None)
            trial.metadata.pop("consistentCase", None)

    # Detect format rule inconsistencies, one format at a time (formats.json inconsistency_issue).
    for format_name, issue_key in inconsistency_issue_formats().items():
        _flag_format_inconsistencies(trial_sets, state.quality, format_name, issue_key)

    quality_issues_dict = _build_quality_issues_dict(trial_sets, format_consistency, state)

    return format_consistency, quality_issues_dict


def _write_results_and_reports(state, quality_results, options):
    """Write all result files and reports. Returns True on success, False on error."""
    consolidated_dict = dict(state.consolidated)
    try:
        write_results_and_quality_json(consolidated_dict, quality_results.quality_issues_dict, options)
        print_skip_summary(state.skipped_trials, state.zero_item_files)

        # Print analysis report for all formats per model and temperature
        if options.analysis and options.verbose:
            try:
                report_ctx = ReportContext(state.quality, quality_results.format_consistency, TREATMENT_FIELDS)
                print_analysis_report(state.item_count_stats, quality_results.quality_issues_dict, report_ctx)
            except Exception as report_err:
                click.echo(f"Warning: Could not generate full analysis report ({report_err})")

        folder, prefix = options.target_dir, options.prefix
        write_unique_items_file(consolidated_dict, summary_path(folder, prefix, UNIQUE_ITEMS_FILENAME), options.verbose)
        write_unique_source_items_file(state.source_items, summary_path(folder, prefix, UNIQUE_SOURCE_ITEMS_FILENAME),
                                       options.verbose)
        click.echo(f"Summary files: {prefix}_* in {folder}")

        return True

    except Exception as e:
        click.echo(format_error("summarize", f"Error writing summary files to {options.target_dir}: {e}"), err=True)
        return False


def _prompt_for_selection_request(request):
    """CLI-specific: prompt user for a SelectionRequest.
    Returns the selected values, or [] if the user selects none (request.skip_label)."""
    click.echo(f"\n{request.title}:")
    if request.description:
        click.echo(f"  {request.description}")
    for idx, choice in enumerate(request.choices, 1):
        click.echo(f"  {idx:2d}. {choice}")
    if request.allow_none:
        click.echo(f"   0. or Enter: {request.skip_label}")

    while True:
        selection = click.prompt("Enter number(s) separated by spaces", default='0').strip()
        success, indices = parse_selection_input(selection, len(request.choices))
        if not success:
            click.echo("Invalid input. Please enter space-separated numbers.")
            continue

        if not indices:
            return []

        valid, error_msg = validate_selection_indices(indices, len(request.choices))
        if not valid:
            click.echo(error_msg)
            continue

        return request.selected(indices)


def _run_interactive_mode(target_dir):
    """Run interactive filter selection mode over the files in target_dir. Returns dict of selected filters."""
    click.echo("No filters specified. Starting interactive mode...\n")
    experiments, models, _temperatures = collect_available_values(target_dir)
    requests = build_selection_requests(experiments, models, temperature_choices(target_dir))

    selected_filters = {}
    for request in requests:
        selected = _prompt_for_selection_request(request)
        if not selected:
            continue
        if "Experiment" in request.title:
            selected_filters["experiments"] = tuple(selected)
        elif "Exclude" in request.title:
            selected_filters["exclude_model"] = tuple(selected)
        elif "Temperature" in request.title:
            selected_filters["temperatures"] = tuple(selected)

    return selected_filters


def _normalize_temperatures(_ctx, _param, values):
    """--temperature values as filter values ("0.8", "default"); an error names a bad one."""
    try:
        return tuple(dict.fromkeys(normalize_temperature_filter(v) for v in values))
    except ValueError:
        raise click.BadParameter(f"{', '.join(values)}: give a number (0.8, or 08 as in filenames) "
                                 f"or 'default' for model-default (txx) trials")


@click.command(context_settings={"help_option_names": ["-h", "--help"]})
@click.option('--filter', type=str, default=None,
              help='Filter files by string in filename (legacy, e.g., "experiment1")')
@click.option('-e', '--experiment', 'experiments', type=str, multiple=True,
              help='Include only this experiment (repeat for several, e.g. -e animals_100 -e animals_30)')
@click.option('-x', '--exclude-model', type=str, multiple=True, default=None,
              help='Exclude models by pattern (supports wildcards: gpt*, *llama*, etc.)')
@click.option('--model', type=str, default=None,
              help='Filter to include ONLY this model (e.g., "gpt4", "llama318b")')
@click.option('--format', 'format_type', type=str, default=None,
              help='Filter by file format (e.g., "json", "txt", "md")')
@click.option('--timestamp', type=str, default=None,
              help='Filter by timestamp (e.g., "202602061922")')
@click.option('--temperature', 'temperatures', type=str, multiple=True, callback=_normalize_temperatures,
              help='Include only this temperature (repeat for several): 0.8, 08 as in filenames, or "default" '
                   'for trials where no temperature was sent (txx files)')
@click.option('--max-item-length', type=int, default=25,
              help='Maximum allowed item length in characters (items longer are flagged)')
@click.option('-a', '--analysis', is_flag=True, default=True,
              help='Generate data analysis report by model and temperature')
@click.option('--no-prompt', is_flag=True, default=False,
              help='Skip interactive prompting (use defaults or cli args only)')
@click.option('-v', '--verbose', is_flag=True, default=False,
              help='Show detailed summary output')
@click.option('-t', '--target', type=click.Path(file_okay=False, path_type=Path),
              default=DEFAULT_TARGET_DIR, show_default=True,
              help='Folder to read result files from (their call-log records come from MongoDB), and to write the summary files to: '
                   '<experiment>_<YYYYMMDDHHMMSS>_results.json (all_... for several experiments), _quality.json, '
                   '_unique_items.txt and _unique_source_items.txt')
def main(filter, experiments, exclude_model, model, format_type, timestamp, temperatures, max_item_length, analysis,
         no_prompt, verbose, target):
    """Summarize result files into a single JSON by type and parsed items."""
    # If no filters specified and not in --no-prompt mode, offer interactive selection
    if not no_prompt and not any([filter, experiments, exclude_model, model, format_type, timestamp, temperatures]):
        interactive_filters = _run_interactive_mode(target)
        experiments = interactive_filters.get("experiments", experiments)
        exclude_model = interactive_filters.get("exclude_model", exclude_model)
        temperatures = interactive_filters.get("temperatures", temperatures)

    success = summarize_results(SummarizeFilters(
        filename_filter=filter, model=model, format_type=format_type, experiments=tuple(experiments),
        timestamp=timestamp, temperatures=tuple(temperatures), max_item_length=max_item_length,
        analysis=analysis, exclude_model=exclude_model, verbose=verbose, target_dir=target,
    ))
    raise SystemExit(0 if success else 1)


if __name__ == '__main__':
    main()
