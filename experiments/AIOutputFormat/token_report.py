#!/usr/bin/env python3
"""Token spend from the call log (MongoDB, see call_log.py).

Prints token totals grouped by model, format hardness and format (or any grouping given
with --group-by), and writes one CSV row per HTTP call with everything a cost calculator
needs: provider, model asked for and model that answered, service tier, input tokens with
their cached and cache-write parts, output tokens with their reasoning part, outcome and time.

No prices are applied; the CSV is the input for that.

Examples (from experiments/AIOutputFormat):
    python token_report.py                         # every trial call in the log
    python token_report.py -e animals_2612         # one experiment
    python token_report.py -r 20261112140000       # one run (its manifest id)
    python token_report.py --group-by model,prompt --include-checks
"""

import csv
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import click

from call_log import CallLogUnavailable
from call_records import ROW_FIELDS, call_rows
from utils import format_error

GROUP_FIELDS = ("model", "servedModel", "provider", "experiment", "prompt", "formatHardness", "format",
                "temperature", "effort", "testRunId", "purpose")
DEFAULT_GROUP_BY = "model,formatHardness,format"
TOKEN_COLUMNS = ("inputTokens", "cachedInputTokens", "cacheWriteTokens", "outputTokens", "reasoningTokens")


@dataclass
class ReportRequest:
    """The command-line options of token_report.py."""
    run_ids: Tuple[str, ...] = ()
    experiments: Tuple[str, ...] = ()
    models: Tuple[str, ...] = ()
    group_by: str = DEFAULT_GROUP_BY
    include_checks: bool = False
    csv_path: Optional[Path] = None
    no_csv: bool = False

    def group_fields(self) -> List[str]:
        """--group-by as a list; click.BadParameter for a field not in GROUP_FIELDS."""
        fields = [f.strip() for f in self.group_by.split(",") if f.strip()]
        unknown = [f for f in fields if f not in GROUP_FIELDS]
        if unknown:
            raise click.BadParameter(f"unknown field(s) {', '.join(unknown)}; choose from {', '.join(GROUP_FIELDS)}",
                                     param_hint="--group-by")
        return fields

    def query(self) -> dict:
        """MongoDB filter on call-log documents for the chosen runs, experiments and models."""
        return build_query(self.run_ids, self.experiments, self.models, self.include_checks)


def build_query(run_ids: Tuple[str, ...], experiments: Tuple[str, ...], models: Tuple[str, ...],
                include_checks: bool) -> dict:
    """MongoDB filter on call-log documents for the chosen runs, experiments and models;
    trial calls only unless include_checks."""
    query = {}
    for field, values in (("testRunId", run_ids), ("experiment", experiments), ("model", models)):
        if values:
            query[f"metadata.meta.{field}"] = {"$in": list(values)}
    # run-conditions records are not calls; access checks are calls but not trials
    query["metadata.meta.purpose"] = {"$in": ["trial", "access-check"]} if include_checks else "trial"
    return query


def _add(total, value) -> int:
    return total + (value or 0)


def group_totals(rows: List[dict], group_by: List[str]) -> Dict[tuple, dict]:
    """Per group: trials (distinct output files), HTTP calls, calls without a reply, and the
    sum of each token column. Unreported counts add nothing."""
    groups: Dict[tuple, dict] = defaultdict(lambda: {"trials": set(), "calls": 0, "failed": 0,
                                                      **{c: 0 for c in TOKEN_COLUMNS}})
    for row in rows:
        group = groups[tuple(str(row.get(f)) for f in group_by)]
        group["calls"] += 1
        group["failed"] += row["outcome"] != "ok"
        if row.get("outputFile"):
            group["trials"].add(row["outputFile"])
        for column in TOKEN_COLUMNS:
            group[column] = _add(group[column], row.get(column))
    return groups


def format_table(groups: Dict[tuple, dict], group_by: List[str]) -> List[str]:
    """Fixed-width table lines, one per group plus a header; output per trial is the mean."""
    headers = list(group_by) + ["trials", "calls", "failed", "input", "cached", "cacheWrite", "output",
                                "reasoning", "output/trial"]
    lines = []
    for key in sorted(groups):
        g = groups[key]
        trials = len(g["trials"])
        per_trial = f"{g['outputTokens'] / trials:.0f}" if trials else "-"
        lines.append(list(key) + [str(trials), str(g["calls"]), str(g["failed"])]
                     + [str(g[c]) for c in TOKEN_COLUMNS] + [per_trial])
    widths = [max(len(row[i]) for row in [headers] + lines) for i in range(len(headers))]
    return ["  ".join(cell.ljust(width) for cell, width in zip(row, widths)) for row in [headers] + lines]


def default_csv_path() -> Path:
    return Path("results") / f"token_calls_{datetime.now().strftime('%Y%m%d%H%M%S')}.csv"


def write_csv(path: Path, rows: List[dict]) -> None:
    """Write rows with columns ROW_FIELDS (UTF-8; empty cell for an unreported value)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=ROW_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


@click.command(context_settings={"help_option_names": ["-h", "--help"]})
@click.option("-r", "--run-id", "run_ids", multiple=True,
              help="Only calls from this run (its manifest id, e.g. 20261112140000). Repeatable.")
@click.option("-e", "--experiment", "experiments", multiple=True, help="Only calls for this experiment. Repeatable.")
@click.option("-m", "--model", "models", multiple=True,
              help="Only calls to this model (full name as sent, e.g. claude-opus-5-5). Repeatable.")
@click.option("--group-by", default=DEFAULT_GROUP_BY, show_default=True,
              help=f"Comma-separated fields to total by; any of: {', '.join(GROUP_FIELDS)}")
@click.option("--include-checks", is_flag=True, default=False,
              help="Also count the access-check calls experiment.py makes before a run (default: trials only).")
@click.option("--csv", "csv_path", type=click.Path(dir_okay=False, path_type=Path), default=None,
              help="Per-call CSV to write (default: results/token_calls_<YYYYMMDDHHMMSS>.csv).")
@click.option("--no-csv", is_flag=True, default=False, help="Print the totals only; write no CSV.")
def main(**options):
    """Report token spend from the MongoDB call log: totals by group, and a per-call CSV."""
    run_report(ReportRequest(**options))


def load_rows(query: dict) -> List[dict]:
    """call_rows(query) as a list; exits with status 1 if MongoDB cannot be read."""
    click.echo(f"Reading the call log (filter: {query or 'none'})...")
    try:
        rows = list(call_rows(query))
    except CallLogUnavailable as e:
        click.echo(format_error("token_report", str(e)), err=True)
        raise SystemExit(1)
    click.echo(f"{len(rows)} calls found.\n")
    return rows


def run_report(request: ReportRequest) -> None:
    """Print the totals table for request and write the per-call CSV unless --no-csv."""
    group_fields = request.group_fields()
    rows = load_rows(request.query())
    if not rows:
        return
    for line in format_table(group_totals(rows, group_fields), group_fields):
        click.echo(line)
    if not request.no_csv:
        path = request.csv_path or default_csv_path()
        write_csv(path, rows)
        click.echo(f"\nPer-call CSV ({len(rows)} rows): {path.as_posix()}")


if __name__ == "__main__":
    main()
