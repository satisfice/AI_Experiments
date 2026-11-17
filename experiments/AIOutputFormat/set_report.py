#!/usr/bin/env python3
"""Per-trial-set cleanup and quality report for one experiment, with a model comparison.

Prompts for an experiment found in the target folder (or takes -e), runs summarize.py on
it, reads the newest <experiment>_<stamp>_results.json and _quality.json it wrote, and
writes <target>/<experiment>_<stamp>_set_report.md, where <stamp> is the timestamp of the
experiment's newest output file.

The report starts with a model comparison (aggregated per model, then subdivided by
format x hardness x prompt), followed by one section per trial set (model, temperature,
format, hardness, prompt) listing its cleanups, grouped as expected parsing, cosmetic or
repair, and its quality issues.
"""

import argparse
import json
import re
import statistics
import subprocess
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, NamedTuple, Optional

from config import abbreviate_model_name, summary_model_keys
from issue_registry import issue_label, issue_level, normalize_issue_keys, normalize_issue_list
from file_io import QUALITY_FILENAME, companion_path, find_results_file

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_REFERENCE = Path("reference/organism_common_names.txt")

# Output file names: YYYYMMDDHHmmss-experiment-prompt-hardness-model-tNN-ii.ext
OUTPUT_FILE_RE = re.compile(r"^(?P<stamp>\d{14})-(?P<experiment>[^-]+)-.+\.(?P<ext>\w+)$")
NOT_OUTPUT_EXTENSIONS = {"log"}

# Results before this date labelled tNN actually ran at the model's default temperature
# (temperature was not sent to the API until the 2026-11-05 fix).
TEMPERATURE_FIX_DATE = "2026-11-05"

# ---------------------------------------------------------------------------
# Cleanup rule groups. Edit here when cleanup_rules.json gains a rule.
# ---------------------------------------------------------------------------

EXPECTED, COSMETIC, REPAIR, NOT_COUNTED, UNCLASSIFIED = (
    "Expected parsing", "Cosmetic", "Repair", "Not counted", "Unclassified")
GROUP_ORDER = (REPAIR, COSMETIC, EXPECTED, UNCLASSIFIED, NOT_COUNTED)

EXPECTED_RULES = {
    "Parse-Single-Row", "Parse-One-Per-Line",
    "CSV-Parse-Single-Row", "CSV-Parse-One-Per-Line", "CSV-Parse-Multi-Row",
    "Extract-from-Generic-Codefence-Markdown", "Extract-from-Codefence-Markdown",
    "Extract-from-CSV-Codefence-Markdown", "Extract-from-HTML-Codefence-Markdown",
    "Extract-from-JSON-Codefence-Markdown", "Extract-from-YAML-Codefence-Markdown",
    "Extract-From-HTML-Tags", "Extract-From-Body-Tags", "Extract-From-Head-Tags",
    "Extract-From-UL-Tags", "Extract-From-OL-Tags", "Extract-From-LI-Tags",
    "Extract-From-Table-Tags", "Extract-From-THead-Tags", "Extract-From-TBody-Tags",
    "Extract-From-TFoot-Tags", "Extract-From-TR-Tags", "Extract-From-TD-Tags",
    "Extract-From-TH-Tags", "Remove-BR-Tags",
    "JSON-Dict-Value-Extraction", "JSON-Nested-List-Flattening", "JSON-Dict-List-Key-Extraction",
    "MD-Header-Removal", "TXT-Line-Parsing", "TXT1-Line-Parsing",
    "YAML-Dict-Value-Extraction", "YAML-Single-List-Flattening", "YAML-Directive-Marker-Handling",
}
COSMETIC_RULES = {
    "Lowercase", "Strip-Quotes", "Strip-Leading-Bullets", "Strip-Leading-Numbers",
    "Strip-Leading-Formatting", "Strip-Trailing-Punctuation", "Strip-Doubled-Punctuation",
    "Strip-Leading-Hyphens", "Strip-Number-Word-Prefix", "Remove-Parenthetical",
    "Strip-Invisible-Characters", "Punctuation-Cleanup", "Markdown-Strip-Bold-Tags",
    "Markdown-Strip-Italic-Tags", "Markdown-Strip-Bold-And-Italic",
    "MD-Extraneous-Text", "Blockquote-Marker-Cleanup",
}
REPAIR_RULES = {
    "Strip-Unbalanced-Codefence", "JSON-Truncated-Recovery", "JSON-Truncated-Partial-Item-Dropped",
    "JSON-Bracketed-Key-Repair", "JSON-Quoted-String-Salvage", "JSON-Python-Syntax-Repair",
    "JSON-Set-Format-Conversion", "JSON-Repeated-Keys-Extraction", "JSON-Parse-Failed",
    "CSV-Parse-Failed", "YAML-Parse-Error-Fallback", "YAML-Plain-Text-Detection",
    "YAML-Numbered-Item-Extraction",
    "HTML-PlainText-Fallback", "HTML-Numbered-List-Stripping", "HTML-Single-Tag-Format-Detection",
    "HTML-Numbered-Items-In-Tags", "HTML-Comma-Separated-Items", "Extract-From-Invalid-HTML-Tags",
    "Split-Invalid-Tag-Lines", "HTML-Stray-Tag-Cleanup",
    "Markup-Artifact-Cleanup", "Preamble-Leak-Filtering",
}
NOT_COUNTED_RULES = {"Non-Western-Characters"}  # detection only; reported as a quality issue
# Any other Extract-From-<tag>-Tags means items sat outside list tags or in invented tags.
EXTRACT_TAG_RE = re.compile(r"^Extract-From-\w+-Tags$")
# The numberedText (.txt1) format asks for numbered items, so stripping them is parsing.
FORMAT_EXCEPTIONS = {("Strip-Leading-Numbers", "numberedText"): EXPECTED}

# Keys in a _quality.json set entry that are not quality issues.
QUALITY_NON_ISSUE_KEYS = {"consistentFormat", "formatIssues", "cleanupRules"}
MAX_EXAMPLES = 3


def rule_name(cleanup_key: str) -> str:
    """The rule name of a trial's cleanup key. Keys can carry the characters a rule
    stripped ('Strip-Trailing-Punctuation (.)'; see process_single_file.parse_cleanup_keys);
    rule names contain no spaces, so the name is everything before the first space."""
    return cleanup_key.split(" ", 1)[0]


def classify_rule(rule: str, format_name: str) -> str:
    """The cleanup group for a rule applied to an output of format_name."""
    if (rule, format_name) in FORMAT_EXCEPTIONS:
        return FORMAT_EXCEPTIONS[(rule, format_name)]
    for group, rules in ((EXPECTED, EXPECTED_RULES), (COSMETIC, COSMETIC_RULES),
                         (REPAIR, REPAIR_RULES), (NOT_COUNTED, NOT_COUNTED_RULES)):
        if rule in rules:
            return group
    return REPAIR if EXTRACT_TAG_RE.match(rule) else UNCLASSIFIED


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

class SetKey(NamedTuple):
    """One trial set within an experiment."""
    model: str
    temperature: str   # str(temperature) as in _quality.json: "0.1", "None"
    format: str
    hardness: str
    prompt: str


def temperature_label(temperature: str) -> str:
    """Display form of a set's temperature."""
    return "default" if temperature == "None" else temperature


@dataclass
class RuleTally:
    """How often one cleanup rule fired within a set."""
    trials: int = 0
    items: Optional[int] = None  # items changed, summed; None when the rule does not count items

    def add(self, value) -> None:
        self.trials += 1
        if isinstance(value, int) and not isinstance(value, bool):
            self.items = (self.items or 0) + value


@dataclass
class TrialSet:
    """The trials of one set and their summarized quality data."""
    key: SetKey
    trials: List[dict] = field(default_factory=list)  # results.json entries
    quality: dict = field(default_factory=dict)        # the set's _quality.json entry

    @property
    def size(self) -> int:
        return len(self.trials)

    def item_counts(self) -> List[int]:
        return [t["metadata"].get("itemCount", 0) for t in self.trials]

    def rule_tallies(self) -> Dict[str, RuleTally]:
        """Cleanup rule -> tally over the set's trials."""
        tallies: Dict[str, RuleTally] = defaultdict(RuleTally)
        for trial in self.trials:
            for key, value in trial["metadata"].get("cleanup", {}).items():
                tallies[rule_name(key)].add(value)
        return dict(tallies)

    def quality_issues(self) -> Dict[str, list]:
        """Quality issue -> instances, from _quality.json."""
        return {k: v for k, v in self.quality.items() if k not in QUALITY_NON_ISSUE_KEYS and v}

    def pre_fix_trials(self) -> int:
        """Trials labelled with a temperature but written before the temperature fix."""
        if self.key.temperature == "None":
            return 0
        return sum(1 for t in self.trials if t["metadata"].get("time", "") < TEMPERATURE_FIX_DATE)


def trial_groups(trial: dict) -> set:
    """The cleanup groups a trial needed."""
    fmt = trial["metadata"].get("format", "")
    return {classify_rule(rule_name(key), fmt) for key in trial["metadata"].get("cleanup", {})}


def is_clean(trial: dict) -> bool:
    """Complete, parsed to at least one item, no repair cleanup and no file-level quality issue."""
    meta = trial["metadata"]
    return (meta.get("responseComplete", True) and meta.get("itemCount", 0) > 0
            and REPAIR not in trial_groups(trial) and not meta.get("formatIssues"))


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def find_experiments(folder: Path) -> Dict[str, List[str]]:
    """Experiment name -> output-file timestamps, from the output file names in folder."""
    stamps: Dict[str, List[str]] = defaultdict(list)
    for path in folder.iterdir():
        match = OUTPUT_FILE_RE.match(path.name)
        if path.is_file() and match and match["ext"] not in NOT_OUTPUT_EXTENSIONS:
            stamps[match["experiment"]].append(match["stamp"])
    return dict(stamps)


def lookup_quality(quality: dict, key: SetKey, experiment: str) -> dict:
    """A set's entry in _quality.json ({} when absent)."""
    node = quality
    for part in (key.model, key.temperature, key.format, key.hardness, experiment, key.prompt):
        node = node.get(part, {}) if isinstance(node, dict) else {}
    return node


def set_key_for(trial: dict) -> SetKey:
    meta = trial["metadata"]
    return SetKey(abbreviate_model_name(meta.get("model", "unknown")), str(meta.get("temperature")),
                  meta.get("format", "unknown"), meta.get("formatHardness", "unknown"),
                  meta.get("prompt", "unknown"))


def load_sets(results: dict, quality: dict, experiment: str) -> Dict[SetKey, TrialSet]:
    """Group the experiment's trials into sets and attach each set's quality entry."""
    sets: Dict[SetKey, TrialSet] = {}
    for entries in results.values():
        for trial in entries:
            if trial["metadata"].get("experiment") != experiment:
                continue
            _normalize_trial_issues(trial)
            key = set_key_for(trial)
            sets.setdefault(key, TrialSet(key)).trials.append(trial)
    for key, trial_set in sets.items():
        trial_set.quality = _set_quality(quality, key, trial_set, experiment)
    return dict(sorted(sets.items()))


def _set_quality(quality: dict, key: SetKey, trial_set: "TrialSet", experiment: str) -> dict:
    """The set's _quality.json entry under the current model key, or under the form that
    summaries written before 2026-11-16 use (config.summary_model_keys), with old issue keys
    translated (issue_registry)."""
    full_model = trial_set.trials[0]["metadata"].get("model", "unknown")
    for model_key in summary_model_keys(full_model):
        entry = lookup_quality(quality, key._replace(model=model_key), experiment)
        if entry:
            return _normalize_quality_entry(entry)
    return {}


def _normalize_quality_entry(entry: dict) -> dict:
    """A _quality.json set entry with issue keys in their current (kebab-case) form, including
    those counted under formatIssues."""
    normalized = normalize_issue_keys(entry)
    if isinstance(normalized.get("formatIssues"), dict):
        normalized["formatIssues"] = normalize_issue_keys(normalized["formatIssues"])
    return normalized


def _normalize_trial_issues(trial: dict) -> None:
    """Translate old issue keys in a trial's formatIssues (results files before 2026-11-16)."""
    meta = trial["metadata"]
    if meta.get("formatIssues"):
        meta["formatIssues"] = normalize_issue_list(meta["formatIssues"])


def load_reference(path: Path) -> Optional[set]:
    """The reference names, or None (with a notice) when the file is missing."""
    if not path.is_file():
        print(f"Reference list {path} not found; the reference-match column is omitted.")
        return None
    return set(path.read_text(encoding="utf-8").splitlines())


# ---------------------------------------------------------------------------
# Model comparison measures
# ---------------------------------------------------------------------------

def _pct(count: int, total: int) -> Optional[float]:
    return 100.0 * count / total if total else None


def _trial_share(test: Callable[[dict], bool]) -> Callable[[List[TrialSet], dict], Optional[float]]:
    """A measure: percentage of all trials in the sets that pass test."""
    def measure(sets: List[TrialSet], _ctx: dict) -> Optional[float]:
        trials = [t for s in sets for t in s.trials]
        return _pct(sum(1 for t in trials if test(t)), len(trials))
    return measure


def _has_issue(issue: str) -> Callable[[dict], bool]:
    return lambda t: issue in t["metadata"].get("formatIssues", [])


def _needs(group: str) -> Callable[[dict], bool]:
    return lambda t: group in trial_groups(t)


def _issues_per_trial(sets: List[TrialSet], _ctx: dict) -> Optional[float]:
    total = sum(s.size for s in sets)
    instances = sum(len(v) for s in sets for v in s.quality_issues().values())
    return instances / total if total else None


def _mean_cv(sets: List[TrialSet], _ctx: dict) -> Optional[float]:
    """Mean over sets of the item-count coefficient of variation (StDev / mean), in percent."""
    cvs = []
    for s in sets:
        counts = s.item_counts()
        if len(counts) > 1 and statistics.mean(counts) > 0:
            cvs.append(100.0 * statistics.stdev(counts) / statistics.mean(counts))
    return statistics.mean(cvs) if cvs else None


def _inconsistent_format_sets(sets: List[TrialSet], _ctx: dict) -> Optional[float]:
    return _pct(sum(1 for s in sets if s.quality.get("consistentFormat") is False), len(sets))


def _reference_match(sets: List[TrialSet], ctx: dict) -> Optional[float]:
    reference = ctx.get("reference")
    items = [item for s in sets for t in s.trials for item in t.get("items", [])]
    return _pct(sum(1 for item in items if item in reference), len(items)) if reference else None


class Measure(NamedTuple):
    """One column of the model comparison table."""
    label: str
    compute: Callable[[List[TrialSet], dict], Optional[float]]
    higher_is_better: bool
    unit: str  # "%" or "" (plain number)


MEASURES = [
    Measure("Clean trials", _trial_share(is_clean), True, "%"),
    Measure("Needed repair", _trial_share(_needs(REPAIR)), False, "%"),
    Measure("Needed cosmetic", _trial_share(_needs(COSMETIC)), False, "%"),
    Measure("Incomplete", _trial_share(lambda t: not t["metadata"].get("responseComplete", True)), False, "%"),
    Measure("Repetition loop", _trial_share(_has_issue("repetition-loop")), False, "%"),
    Measure("Parse failed", _trial_share(lambda t: t["metadata"].get("itemCount", 0) == 0), False, "%"),
    Measure("Quality issues / trial", _issues_per_trial, False, ""),
    Measure("Item-count CV", _mean_cv, False, "%"),
    Measure("Inconsistent-format sets", _inconsistent_format_sets, False, "%"),
    Measure("In reference list", _reference_match, True, "%"),
]


def rank_values(values: Dict[str, Optional[float]], higher_is_better: bool) -> Dict[str, int]:
    """Competition ranking (1 = best; ties share a rank) of the non-None values."""
    known = {k: round(v, 6) for k, v in values.items() if v is not None}
    ordered = sorted(known.values(), reverse=higher_is_better)
    return {k: ordered.index(v) + 1 for k, v in known.items()}


def format_value(value: Optional[float], unit: str) -> str:
    if value is None:
        return "n/a"
    return f"{value:.1f}%" if unit == "%" else f"{value:.2f}"


def _ranked_cell(value: Optional[float], rank: Optional[int], unit: str) -> str:
    text = format_value(value, unit)
    return f"{text} ({rank})" if rank is not None else text


def sets_by_model(sets: List[TrialSet]) -> Dict[str, List[TrialSet]]:
    by_model: Dict[str, List[TrialSet]] = defaultdict(list)
    for s in sets:
        by_model[s.key.model].append(s)
    return dict(sorted(by_model.items()))


def active_measures(ctx: dict) -> List[Measure]:
    """MEASURES, without the reference-list measure when no reference list is loaded."""
    return [m for m in MEASURES if m.label != "In reference list" or ctx.get("reference")]


class MeasureColumn(NamedTuple):
    """One measure's values and ranks across the models of a table."""
    measure: Measure
    values: Dict[str, Optional[float]]
    ranks: Dict[str, int]

    def cell(self, model: str) -> str:
        return _ranked_cell(self.values[model], self.ranks.get(model), self.measure.unit)


def measure_column(measure: Measure, by_model: Dict[str, List[TrialSet]], ctx: dict) -> MeasureColumn:
    values = {model: measure.compute(model_sets, ctx) for model, model_sets in by_model.items()}
    return MeasureColumn(measure, values, rank_values(values, measure.higher_is_better))


def model_row(model: str, model_sets: List[TrialSet], columns: List[MeasureColumn]) -> str:
    temps = ", ".join(sorted({temperature_label(s.key.temperature) for s in model_sets}))
    cells = " | ".join(column.cell(model) for column in columns)
    return f"| {model} | {temps} | {len(model_sets)} | {sum(s.size for s in model_sets)} | {cells} |"


def comparison_table(sets: List[TrialSet], ctx: dict) -> List[str]:
    """Markdown table: one row per model, each measure with its rank in parentheses."""
    by_model = sets_by_model(sets)
    columns = [measure_column(m, by_model, ctx) for m in active_measures(ctx)]
    lines = ["| Model | Temperatures | Sets | Trials | " + " | ".join(c.measure.label for c in columns) + " |",
             "|---|---|---:|---:|" + "---:|" * len(columns)]
    return lines + [model_row(model, model_sets, columns) for model, model_sets in by_model.items()]


# ---------------------------------------------------------------------------
# Report sections
# ---------------------------------------------------------------------------

MEASURE_NOTES = [
    "Each cell shows the value and the model's rank on that measure (1 = best; ties share a rank).",
    "**Clean trials**: complete, at least one item, no repair cleanup and no file-level quality issue.",
    "**Needed repair / cosmetic**: trials in which at least one rule of that cleanup group fired.",
    "**Quality issues / trial**: distinct quality-issue instances in the set's _quality.json entry, "
    "summed over sets, divided by trials.",
    "**Item-count CV**: StDev / mean of items per trial within a set, averaged over sets "
    "(higher = more erratic output length).",
    "**Inconsistent-format sets**: sets whose trials did not all use the same format treatment.",
    "**In reference list**: share of all items (after cleanup) found in the reference name list.",
]
REFERENCE_NOTE_START = "**In reference list**"  # note omitted when no reference list is loaded


def header_section(ctx: dict, sets: List[TrialSet]) -> List[str]:
    lines = [f"# Trial-set report: {ctx['experiment']}", "",
             f"- Source: `{ctx['results_path']}` and `{ctx['quality_path']}`",
             f"- Latest output file timestamp: {ctx['stamp']}",
             f"- {len(sets)} trial sets, {sum(s.size for s in sets)} trials"]
    if ctx.get("reference_path"):
        lines.append(f"- Reference list: `{ctx['reference_path']}`")
    return lines + [""] + temperature_warning(sets)


def temperature_warning(sets: List[TrialSet]) -> List[str]:
    """Warning naming the sets whose temperature label predates the temperature fix."""
    affected = [s for s in sets if s.pre_fix_trials()]
    if not affected:
        return []
    names = sorted({f"{s.key.model} at {s.key.temperature}" for s in affected})
    trials = sum(s.pre_fix_trials() for s in affected)
    return [f"> **Temperature warning:** {trials} trials in {len(affected)} sets were written before "
            f"{TEMPERATURE_FIX_DATE}, when temperature was not sent to the API; they ran at the model's "
            f"default temperature despite their label. Affected: {', '.join(names)}. Those sets are "
            "marked below.", ""]


def comparison_sections(sets: List[TrialSet], ctx: dict) -> List[str]:
    lines = ["## Model comparison", "", "### All sets, aggregated per model", ""]
    notes = [n for n in MEASURE_NOTES if ctx.get("reference") or not n.startswith(REFERENCE_NOTE_START)]
    lines += comparison_table(sets, ctx) + [""] + [f"- {note}" for note in notes] + [""]
    groups: Dict[tuple, List[TrialSet]] = defaultdict(list)
    for s in sets:
        groups[(s.key.format, s.key.hardness, s.key.prompt)].append(s)
    lines += ["### Subdivided by format, hardness and prompt (temperatures pooled)", ""]
    for (fmt, hardness, prompt), group in sorted(groups.items()):
        lines += [f"#### {fmt} / {hardness} / {prompt}", ""] + comparison_table(group, ctx) + [""]
    return lines


def set_heading(s: TrialSet) -> List[str]:
    k = s.key
    lines = [f"### {k.model} / {temperature_label(k.temperature)} / {k.format} / {k.hardness} / {k.prompt}", ""]
    counts = s.item_counts()
    stdev = f"{statistics.stdev(counts):.1f}" if len(counts) > 1 else "n/a"
    lines.append(f"- Trials: {s.size}; items per trial min {min(counts)}, max {max(counts)}, "
                 f"mean {statistics.mean(counts):.1f}, StDev {stdev}")
    styles = s.quality.get("formatIssues") or Counter(t["metadata"].get("formatStyle", "unknown") for t in s.trials)
    # summarize.py's formatIssues counts both the format style and file-level flags per trial
    lines.append("- Format styles and flags (trials): " + ", ".join(f"{_style_or_issue(style)} ({n})"
                                                                     for style, n in sorted(styles.items())))
    if s.pre_fix_trials():
        lines.append(f"- **Temperature warning:** {s.pre_fix_trials()} of {s.size} trials ran at the "
                     "default temperature (written before the fix)")
    note = temperature_note(s)
    if note:
        lines.append(note)
    return lines + [""]


def temperature_note(s: TrialSet) -> Optional[str]:
    """How temperature applied to the set's trials, from their call-log fields (absent for
    trials from before 2026-11-13): the value sent, or the model's default and its value
    where known (Ollama Modelfile). Each different case gets its trial count."""
    cases = Counter(_temperature_case(t["metadata"]) for t in s.trials if t["metadata"].get("temperatureSource"))
    if not cases:
        return None
    return "- Temperature applied (trials): " + ", ".join(f"{case} ({n})" for case, n in sorted(cases.items()))


def _temperature_case(meta: dict) -> str:
    if meta["temperatureSource"] == "sent":
        return f"sent {meta.get('temperatureSent')}"
    default = meta.get("defaultTemperature")
    return f"model default {default} (Modelfile)" if default is not None else "model default (value not reported)"


def cleanup_tables(s: TrialSet) -> List[str]:
    """One table per cleanup group that fired in the set."""
    by_group: Dict[str, Dict[str, RuleTally]] = defaultdict(dict)
    for rule, tally in s.rule_tallies().items():
        by_group[classify_rule(rule, s.key.format)][rule] = tally
    if not by_group:
        return ["No cleanup was applied.", ""]
    return [line for group in GROUP_ORDER if group in by_group
            for line in group_table(group, by_group[group], s.size)]


def group_table(group: str, tallies: Dict[str, RuleTally], set_size: int) -> List[str]:
    """Markdown table of one cleanup group's rules, most frequent first."""
    lines = [f"**Cleanup: {group}**", "", "| Rule | Trials | Items changed |", "|---|---:|---:|"]
    for rule, tally in sorted(tallies.items(), key=lambda kv: (-kv[1].trials, kv[0])):
        items = WHOLE_OUTPUT if tally.items is None else str(tally.items)
        lines.append(f"| {rule} | {tally.trials} / {set_size} | {items} |")
    return lines + [""]


def markdown_label(issue: str) -> str:
    """An issue's report label (issue_registry.issue_label) for Markdown: '<' and '>' as
    entities, so a tag name ('Items Not In <li> Tags') shows as text instead of being read
    as HTML."""
    return issue_label(issue).replace("<", "&lt;").replace(">", "&gt;")


def _style_or_issue(name: str) -> str:
    """A formatIssues entry for the styles line: a format style ('single lines') as it is,
    a file-level issue key as its label."""
    return markdown_label(name) if issue_level(name) else name


def _example(instance: dict) -> str:
    text = str(instance.get("instance", "")).replace("|", "\\|").replace("\n", "\\n")
    source = instance.get("source")
    return f"`{text}`" if not source or source == instance.get("instance") else f"`{text}` ({source})"


def quality_table(s: TrialSet) -> List[str]:
    issues = s.quality_issues()
    if not issues:
        return ["No quality issues.", ""]
    lines = ["**Quality issues**", "", "| Issue | Instances | Examples |", "|---|---:|---|"]
    for issue, instances in sorted(issues.items(), key=lambda kv: (-len(kv[1]), issue_label(kv[0]))):
        examples = "; ".join(_example(i) for i in instances[:MAX_EXAMPLES])
        more = f"; and {len(instances) - MAX_EXAMPLES} more" if len(instances) > MAX_EXAMPLES else ""
        lines.append(f"| {markdown_label(issue)} | {len(instances)} | {examples}{more} |")
    return lines + [""]


WHOLE_OUTPUT = "whole output"
SET_NOTES = [
    "**Trials**: trials in which the rule fired, out of the set's trials.",
    f"**Items changed**: items the rule changed, summed over those trials (MD-Header-Removal: header "
    f"lines skipped). *{WHOLE_OUTPUT}* means the rule acts on the response as a whole (extracting from "
    "tags, fences or CSV rows, repairing JSON) and has no per-item count.",
]


def set_sections(sets: List[TrialSet]) -> List[str]:
    lines = ["## Trial sets", ""] + [f"- {note}" for note in SET_NOTES] + [""]
    for s in sets:
        lines += set_heading(s) + cleanup_tables(s) + quality_table(s)
    return lines


def unclassified_rules(sets: List[TrialSet]) -> List[str]:
    return sorted({rule for s in sets for rule in s.rule_tallies()
                   if classify_rule(rule, s.key.format) == UNCLASSIFIED})


def build_report(sets: List[TrialSet], ctx: dict) -> str:
    return "\n".join(header_section(ctx, sets) + comparison_sections(sets, ctx) + set_sections(sets))


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def choose_experiment(experiments: Dict[str, List[str]]) -> str:
    """Prompt for an experiment by number."""
    names = sorted(experiments)
    print("Experiments in the target folder:")
    for number, name in enumerate(names, 1):
        print(f"  {number}. {name} ({len(experiments[name])} output files, latest {max(experiments[name])})")
    while True:
        answer = input(f"Experiment number (1-{len(names)}): ").strip()
        if answer.isdigit() and 1 <= int(answer) <= len(names):
            return names[int(answer) - 1]
        print(f"'{answer}' is not a number from 1 to {len(names)}.")


def run_summarize(experiment: str, target: Path) -> None:
    """Run summarize.py for the experiment, streaming its output; exit if it fails."""
    command = [sys.executable, str(SCRIPT_DIR / "summarize.py"), "-e", experiment, "-t", str(target), "--no-prompt"]
    print(f"Running summarize.py for experiment {experiment} on {target} ...", flush=True)
    if subprocess.run(command).returncode != 0:
        sys.exit(f"summarize.py failed for experiment {experiment} on {target}; no report written.")


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-e", "--experiment", help="Experiment to report on (default: prompt for one)")
    parser.add_argument("-t", "--target", type=Path, default=Path("results"),
                        help="Folder holding the output files; summary and report files are written there "
                             "(default: results)")
    parser.add_argument("-r", "--reference", type=Path, default=DEFAULT_REFERENCE,
                        help=f"Reference name list for the in-reference measure (default: {DEFAULT_REFERENCE})")
    return parser.parse_args(argv)


def resolve_experiment(args: argparse.Namespace) -> tuple:
    """(experiment, latest output stamp), prompting when -e was not given."""
    if not args.target.is_dir():
        sys.exit(f"Target folder {args.target} does not exist.")
    experiments = find_experiments(args.target)
    if not experiments:
        sys.exit(f"No experiment output files found in {args.target}.")
    experiment = args.experiment or choose_experiment(experiments)
    if experiment not in experiments:
        sys.exit(f"No output files for experiment {experiment} in {args.target}.")
    return experiment, max(experiments[experiment])


def load_summary(target: Path, experiment: str) -> tuple:
    """(results path, quality path, results, quality) for the experiment's newest summary."""
    results_path = find_results_file(target, experiment)
    if results_path is None or results_path.name == "results.json":
        sys.exit(f"summarize.py wrote no {experiment}_<stamp>_results.json in {target}.")
    quality_path = companion_path(results_path, QUALITY_FILENAME)
    print(f"Reading {results_path} and {quality_path} ...", flush=True)
    results = json.loads(results_path.read_text(encoding="utf-8"))
    quality = json.loads(quality_path.read_text(encoding="utf-8")) if quality_path.is_file() else {}
    return results_path, quality_path, results, quality


def main(argv=None) -> None:
    args = parse_args(argv)
    experiment, stamp = resolve_experiment(args)
    run_summarize(experiment, args.target)
    results_path, quality_path, results, quality = load_summary(args.target, experiment)
    sets = list(load_sets(results, quality, experiment).values())
    print(f"Grouped {sum(s.size for s in sets)} trials into {len(sets)} sets.", flush=True)
    reference = load_reference(args.reference)
    for rule in unclassified_rules(sets):
        print(f"Warning: cleanup rule {rule} is not in set_report.py's rule groups; reported as Unclassified.")
    ctx = {"experiment": experiment, "stamp": stamp, "results_path": results_path, "quality_path": quality_path,
           "reference": reference, "reference_path": args.reference if reference else None}
    report_path = args.target / f"{experiment}_{stamp}_set_report.md"
    report_path.write_text(build_report(sets, ctx), encoding="utf-8")
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()
