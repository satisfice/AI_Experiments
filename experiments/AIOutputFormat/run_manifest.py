#!/usr/bin/env python3
"""Run manifest and progress log for experiment.py.

At startup experiment.py writes runs/<RUN_ID>.manifest.json, listing every output file the run
is meant to produce (one item per output), and opens runs/<RUN_ID>.progress.log. Each output's
outcome is appended to the progress log as soon as it is known, one flushed line at a time, so a
run that is stopped, crashes or is killed (for example by a Windows restart) still leaves an
accurate record of how far it got. The log ends with a RUN COMPLETE... or RUN INTERRUPTED line;
a killed run has neither.

Progress log lines (local time first):
    RUN STARTED manifest=runs/<RUN_ID>.manifest.json items=240 already_present=3 to_generate=237
    DONE [4/240] <item id> -> <output filename> (complete)
    DONE [5/240] <item id> -> <output filename> (incomplete: length)
    FAILED <item id>: <reason>
    RUN COMPLETE 240/240 items done
    RUN COMPLETE WITH MISSING ITEMS 223/240 items done; models skipped after timeouts: llama3.1:8b
    RUN INTERRUPTED 37/240 items done: KeyboardInterrupt

An item ID is MODEL/EXPERIMENT/PROMPT/HARDNESS/FORMAT/TEMP/ITERATION, built from the same parts
as the output filename, e.g. llama318b/animals_2611/animals_random_hard/fh/html/t01/04.

manifest_status() compares the most recent run's manifest with results/ to say which items are
done. experiment_server.py (web front-end) and experiment_prompts.py (command line) use it to
report an unfinished run.
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from config import sanitize_model_name
from experiment_files import RESULTS_DIR, OutputKey, Series, find_completed_iterations, iter_series

RUNS_DIR = Path("runs")  # relative to the project folder, experiment.py's working directory
MANIFEST_VERSION = 1


# ---------------------------------------------------------------------------
# Items
# ---------------------------------------------------------------------------

def item_id(key: OutputKey, temp_tag: str, iteration: int) -> str:
    """ID of one output: MODEL/EXPERIMENT/PROMPT/HARDNESS/FORMAT/TEMP/ITERATION (filename parts)."""
    return "/".join([sanitize_model_name(key.model), key.experiment, key.prompt_name, key.hardness_code,
                     key.format_type, temp_tag, f"{iteration:02d}"])


def _item(series: Series, iteration: int, present: bool) -> dict:
    """Manifest entry for one output. Holds everything needed to find its file again."""
    key = series.key
    return {
        "id": item_id(key, series.temp_tag, iteration),
        "model": series.model,
        "model_name": key.model,
        "experiment": key.experiment,
        "prompt_file": series.prompt_file,
        "prompt_name": key.prompt_name,
        "hardness_code": key.hardness_code,
        "format": key.format_type,
        "temp_tag": series.temp_tag,
        "iteration": iteration,
        "present_at_start": present,
    }


def build_items(config: dict, resume_mode: bool = True, results_dir: Path = RESULTS_DIR) -> List[dict]:
    """
    One item per output that the run parameters (.experiment_last_run.json form) call for.

    present_at_start is True for outputs already in results/ that a resumed run will skip;
    it is always False when resume_mode is False (--restart regenerates everything).
    """
    iterations = config.get("iterations") or 1
    items = []
    for series in iter_series(config):
        present = find_completed_iterations(series.key, series.temp_tag, results_dir) if resume_mode else {}
        items += [_item(series, i, i in present) for i in range(1, iterations + 1)]
    return items


# ---------------------------------------------------------------------------
# Writing: manifest file and progress log
# ---------------------------------------------------------------------------

def new_run_id(runs_dir: Path = RUNS_DIR) -> str:
    """Run ID: the start time as YYYYMMDDHHMMSS (the form output-file timestamps use).

    If a run with that ID already exists (two runs started within one second), "-2", "-3", ...
    is appended so no manifest or progress log is overwritten or shared.
    """
    base = datetime.now().strftime("%Y%m%d%H%M%S")
    run_id, n = base, 1
    while (runs_dir / f"{run_id}.manifest.json").exists():
        n += 1
        run_id = f"{base}-{n}"
    return run_id


def write_manifest(run_id: str, config: dict, items: List[dict], runs_dir: Path = RUNS_DIR) -> Tuple[Path, Path]:
    """Write runs/<run_id>.manifest.json and return (manifest path, progress log path)."""
    runs_dir.mkdir(exist_ok=True)
    manifest_path = runs_dir / f"{run_id}.manifest.json"
    log_path = runs_dir / f"{run_id}.progress.log"
    manifest = {
        "version": MANIFEST_VERSION,
        "run_id": run_id,
        "started": datetime.now().isoformat(timespec="seconds"),
        "settings": config,
        "progress_log": log_path.as_posix(),
        "items": items,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest_path, log_path


class ProgressLog:
    """Append-only progress log for one run; every line is flushed as soon as it is written."""

    def __init__(self, path: Path, total: int, done_at_start: int):
        self.path = path
        self.total = total
        self.done = done_at_start
        self._file = open(path, "a", encoding="utf-8")

    def _write(self, text: str) -> None:
        self._file.write(f"{datetime.now():%Y-%m-%d %H:%M:%S} {text}\n")
        self._file.flush()

    def started(self, manifest_path: Path) -> None:
        self._write(f"RUN STARTED manifest={manifest_path.as_posix()} items={self.total} "
                    f"already_present={self.done} to_generate={self.total - self.done}")

    def item_saved(self, item: str, filename: str, incomplete_reason: Optional[str]) -> None:
        """An output was written. incomplete_reason is None for a complete response."""
        self.done += 1
        status = f"incomplete: {incomplete_reason}" if incomplete_reason else "complete"
        self._write(f"DONE [{self.done}/{self.total}] {item} -> {filename} ({status})")

    def item_failed(self, item: str, reason: str) -> None:
        """An output could not be produced."""
        self._write(f"FAILED {item}: {reason}")

    def finished(self, outcome: str, detail: str = "") -> None:
        """Write the closing line (e.g. 'RUN COMPLETE') and close the file."""
        self._write(f"{outcome} {self.done}/{self.total} items done{detail}")
        self._file.close()


# ---------------------------------------------------------------------------
# Reading: status of the most recent run
# ---------------------------------------------------------------------------

def load_manifest(path: Path) -> Optional[dict]:
    """Manifest contents, or None if the file is missing or unreadable."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _series_label(item: dict) -> str:
    return " / ".join([item["model"], item["experiment"], item["prompt_name"], item["format"], item["temp_tag"]])


def _present_iterations(item: dict, results_dir: Path, cache: Dict[tuple, set]) -> set:
    """Iteration numbers on disk for an item's series (one results/ scan per series)."""
    cache_key = (item["model_name"], item["experiment"], item["prompt_name"], item["format"],
                 item["hardness_code"], item["temp_tag"])
    if cache_key not in cache:
        key = OutputKey(item["model_name"], item["experiment"], item["prompt_name"], item["format"],
                        item["hardness_code"])
        cache[cache_key] = set(find_completed_iterations(key, item["temp_tag"], results_dir))
    return cache[cache_key]


def _group_by_series(items: List[dict], results_dir: Path) -> List[dict]:
    """[{label, done: [bool per item, in iteration order]}] in manifest order."""
    cache: Dict[tuple, set] = {}
    groups: Dict[str, List[bool]] = {}
    for item in items:
        present = _present_iterations(item, results_dir, cache)
        groups.setdefault(_series_label(item), []).append(item["iteration"] in present)
    return [{"label": label, "done": done} for label, done in groups.items()]


def manifest_status(last_run: dict, project_dir: Path = Path(".")) -> dict:
    """
    Which outputs of the most recent run exist, from its manifest and the results folder.

    last_run is the .experiment_last_run.json contents. An item counts as done when its
    output file is in results/ (the same matching resume uses). Files written before
    2026-11-07 have no manifest; their items are rebuilt from the saved parameters.

    Returns {completed, unfinished, manifest, progress_log, total, done, missing, series}.
    """
    manifest_rel = last_run.get("manifest")
    manifest = load_manifest(project_dir / manifest_rel) if manifest_rel else None
    results_dir = project_dir / last_run.get("target", RESULTS_DIR)   # the run's --target, if it had one
    items = manifest["items"] if manifest else build_items(last_run, results_dir=results_dir)
    series = _group_by_series(items, results_dir)
    done = sum(sum(group["done"]) for group in series)
    completed = last_run.get("completed", True)  # files from before the flag existed only recorded finished runs
    return {
        "completed": completed,
        "unfinished": (not completed) or done < len(items),
        "manifest": manifest_rel if manifest else None,
        "progress_log": manifest.get("progress_log") if manifest else None,
        "total": len(items),
        "done": done,
        "missing": len(items) - done,
        "series": series,
    }


def status_summary(status: dict) -> str:
    """One-line description of a manifest_status() result for console display."""
    counts = f"{status['done']} of {status['total']} outputs present, {status['missing']} missing"
    if not status["unfinished"]:
        return f"finished ({counts})"
    reason = "did not finish" if not status["completed"] else "finished with outputs missing"
    return f"UNFINISHED: {reason} ({counts})"
