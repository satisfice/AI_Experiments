#!/usr/bin/env python3
"""Analysis and quality reporting: formatted output for summarize results.

Handles printing analysis reports, quality issue breakdowns, and format consistency status."""

import sys
from typing import List, Dict, Any

from data_models import TrialKey, ItemCountKey, PromptAnalysisContext, ReportContext, IssueDisplaySpec
from utils import calculate_statistics
from issue_registry import issue_label


def _safe_write(text: str) -> None:
    """Write text to stdout with error handling for encoding issues."""
    sys.stdout.write(text + '\n')
    sys.stdout.flush()


def print_format_consistency_status(prompt_data: dict, ctx: PromptAnalysisContext) -> None:
    """Print format consistency status for a prompt."""
    is_consistent = prompt_data.get("consistentFormat", True)
    if is_consistent:
        _safe_write(f"        Format: [OK] consistent")
    else:
        fc = ctx.format_consistency.get(ctx.trial_key, {})
        varying = [f for f in ctx.treatment_fields if len(set(fc.get(f, []))) > 1]
        parts = []
        if "formatStyle" in varying:
            parts.extend(sorted(set(fc.get("formatStyle", []))))
        if "codeblock" in varying:
            parts.append("codeblock")
        _safe_write(f"        Format: [ERROR] inconsistent ({', '.join(parts)})")


def print_format_issues_breakdown(prompt_data: dict) -> None:
    """Print format issues summary for a prompt."""
    format_issue_counts = prompt_data.get("formatIssues", {})
    if format_issue_counts:
        issues_str = ", ".join(f"{i}: {c}" for i, c in sorted(format_issue_counts.items()))
        _safe_write(f"        Format Issues: {issues_str}")


def print_issue_instance_items(items: List[str], issue_key: str, with_instance: bool, ctx: PromptAnalysisContext) -> None:
    """Print instance items for an issue type."""
    trial_key = ctx.trial_key
    for item in items[:5]:
        suffix = ""
        if with_instance:
            instance_file = ctx.quality_ctx.source(trial_key, issue_key, item)
            suffix = f" Instance: {instance_file}" if instance_file else ""
        _safe_write(f"          - {ascii(item)}{suffix}")


def print_single_issue_type(spec: IssueDisplaySpec, prompt_data: dict, ctx: PromptAnalysisContext) -> None:
    """Print breakdown for a single issue type."""
    items = [e["instance"] for e in prompt_data.get(spec.key, [])]
    if not items:
        return
    _safe_write(f"        {spec.label} ({len(items)} unique):")
    print_issue_instance_items(items, spec.key, spec.with_instance, ctx)
    if len(items) > 5:
        _safe_write(f"          ... and {len(items) - 5} more")


def print_issue_type_breakdown(prompt_data: dict, ctx: PromptAnalysisContext) -> None:
    """Print per-issue-type breakdown for a prompt."""
    issue_display = [
        IssueDisplaySpec("leading-punctuation", issue_label("leading-punctuation"), True),
        IssueDisplaySpec("trailing-punctuation", issue_label("trailing-punctuation"), True),
        IssueDisplaySpec("internal-punctuation", issue_label("internal-punctuation"), True),
        IssueDisplaySpec("exceeds-max-length", issue_label("exceeds-max-length"), False),
        IssueDisplaySpec("preamble-leak", issue_label("preamble-leak"), False),
        IssueDisplaySpec("markup-artifact", issue_label("markup-artifact"), False),
        IssueDisplaySpec("repeated-chars", issue_label("repeated-chars"), False),
    ]
    for spec in issue_display:
        print_single_issue_type(spec, prompt_data, ctx)


def print_prompt_analysis(prompt_data: dict, ctx: PromptAnalysisContext) -> None:
    """Print one prompt's quality-issue breakdown within the analysis report."""
    _safe_write(f"      {ctx.trial_key.prompt}:")
    print_format_consistency_status(prompt_data, ctx)
    print_format_issues_breakdown(prompt_data)
    print_issue_type_breakdown(prompt_data, ctx)


def _sorted_item_count_groups(item_count_stats):
    """item_count_stats ({ItemCountKey: counts}) as a sorted list of
    (model, temperature, format, format_hardness, experiment, counts) tuples."""
    groups = [tuple(key) + (counts,) for key, counts in item_count_stats.items()]
    groups.sort(key=lambda g: (g[0], g[1] == "unknown", g[1], g[2].casefold(), g[3], g[4]))
    return groups


def print_analysis_report(
    item_count_stats: Dict[ItemCountKey, List[int]],
    quality_issues_dict: Dict[str, Dict[str, Dict[str, Dict[str, Dict[str, Dict[str, Any]]]]]],
    report_ctx: ReportContext
) -> None:
    """Print the verbose per-model/temperature/format/format-hardness/experiment analysis report."""
    _safe_write("\n" + "="*70)
    _safe_write("DATA ANALYSIS REPORT BY MODEL, TEMPERATURE, AND FORMAT")
    _safe_write("="*70)

    last_model, last_temp = None, None
    for model_name, temp_value, format_type, hardness, experiment, counts in _sorted_item_count_groups(item_count_stats):
        if model_name != last_model:
            _safe_write(f"\n{model_name}:")
            last_model, last_temp = model_name, None
        if temp_value != last_temp:
            _safe_write(f"  Temperature {temp_value}:")
            last_temp = temp_value

        stats = calculate_statistics(counts)
        _safe_write(f"    {format_type} ({hardness}) [{experiment}] ({len(counts)} files):")
        _safe_write(f"      Items: max={stats['max']}, min={stats['min']}, avg={stats['avg']}, var={stats['var']}, mode={stats['mode']}")

        prompts_data = quality_issues_dict.get(model_name, {}).get(str(temp_value), {}).get(format_type, {}).get(hardness, {}).get(experiment, {})
        for prompt_name in sorted(prompts_data.keys()):
            tk = TrialKey(model_name, temp_value, format_type, hardness, experiment, prompt_name)
            print_prompt_analysis(prompts_data[prompt_name], report_ctx.for_trial(tk))
