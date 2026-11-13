#!/usr/bin/env python3
"""Checks experiment.py makes on the selected models before a run starts.

- start_ollama_if_needed: start `ollama serve` if a local model is selected and it is down.
- check_local_models: each Ollama model is installed and its models.json settings (context
  window, thinking) fit what Ollama reports; exits if not, before any model is called.
- check_model_access_times: a short call to each model, recorded in the call log as an
  access check, and a report of the ones that did not answer.
"""

import logging
import sys
import time
from typing import Dict, List, Optional

import click

from call_log import TEST_ROUTINE
from config import get_model_provider, resolve_model_name, sanitize_model_name, sanitized_name_collisions
from experiment_prompts import present_model_access_report
from ollama_service import ensure_ollama_running, ollama_show
from providers import CallOptions, generate, get_provider, ollama_setting_problems
from utils import format_error

logger = logging.getLogger("experiment")  # same logger name as experiment.py

ACCESS_CHECK_TIMEOUT = 10  # seconds


def report_error(message: str) -> None:
    """Echo a formatted error to stderr and log it."""
    click.echo(format_error("experiment", message), err=True)
    logger.error(message)


def check_model_access_times(models_to_check: List[str]) -> Dict[str, Optional[float]]:
    """
    Check that each model can be reached: model shortcut or name -> seconds the check took,
    or None if it failed.

    Cloud models get a short generation ("test"), recorded in the call log as an access check.
    Local models are not asked to generate: loading a large model, or a thinking model musing
    about "test", easily takes longer than the timeout, so working models were reported
    unavailable. A local model counts as reachable when Ollama can describe it (check_local_models
    has already checked its settings); it is loaded when its trials start (see run_conditions.py).
    """
    access_times = {}
    for model in models_to_check:
        click.echo(f"  Testing {model:<20}...", nl=False)
        sys.stderr.flush()
        access_times[model] = _access_time(model)
    return access_times


def _access_time(model: str) -> Optional[float]:
    """Seconds one model's access check took, or None (reported on the console) if it failed."""
    actual_model = resolve_model_name(model)
    start = time.time()
    try:
        if get_model_provider(model) == "ollama":
            ollama_show(actual_model)
            click.echo(f" OK (installed; loaded when its trials start, {time.time() - start:.2f}s)")
            return time.time() - start
        generate(actual_model, "test", provider=get_provider(actual_model),
                 options=CallOptions(timeout=ACCESS_CHECK_TIMEOUT,
                                     log_meta={"testRoutine": TEST_ROUTINE, "purpose": "access-check"}))
    except TimeoutError:
        click.echo(f" TIMEOUT (>{ACCESS_CHECK_TIMEOUT}s)")
        return None
    except Exception as e:
        click.echo(f" ERROR: {type(e).__name__}")
        logger.debug(f"Error testing {model}: {e}")
        return None
    elapsed = time.time() - start
    click.echo(f" OK ({elapsed:.2f}s)")
    return elapsed


def start_ollama_if_needed(models: List[str], allowed: bool) -> None:
    """If any selected model runs on Ollama, make sure the Ollama server is up.

    Starts `ollama serve` in the background when it isn't running (see
    ollama_service.py) unless allowed is False (--no-start-ollama). Failure is
    reported but not fatal: the checks that follow flag those models.
    """
    ollama_models = [m for m in models if get_model_provider(m) == "ollama"]
    if not ollama_models:
        return
    if not allowed:
        click.echo(f"Ollama models selected ({', '.join(ollama_models)}); not auto-starting Ollama [--no-start-ollama]")
        return
    click.echo(f"Ollama models selected ({', '.join(ollama_models)}); checking the Ollama server...")
    ensure_ollama_running(echo=click.echo)
    click.echo()


def local_model_problems(model: str) -> List[str]:
    """Problems with one Ollama model's setup: not installed, or models.json settings that do
    not fit what Ollama reports (see providers.ollama_setting_problems)."""
    actual_model = resolve_model_name(model)
    try:
        show = ollama_show(actual_model)
    except Exception as e:  # 404 = not installed; anything else = Ollama unreachable
        return [f"Ollama could not describe it ({type(e).__name__}: {e}); is it installed? "
                f"Try: ollama pull {actual_model}"]
    return ollama_setting_problems(actual_model, show)


def check_local_models(models: List[str]) -> None:
    """Before any model is called, check each selected Ollama model's settings against Ollama
    (context window, thinking). Exits with status 1, naming every problem, if any is found."""
    problems = [f"{m}: {p}" for m in models if get_model_provider(m) == "ollama" for p in local_model_problems(m)]
    if not problems:
        return
    for problem in problems:
        report_error(problem)
    report_error("Fix these in models.json (or pull the model) and run again; nothing was run.")
    sys.exit(1)


def check_filename_collisions() -> None:
    """Exit with status 1 if two models in models.json have the same filename form (their
    outputs, resume scans and summaries would be mixed up)."""
    collisions = sanitized_name_collisions()
    if not collisions:
        return
    for names in collisions:
        report_error(f"models.json: {', '.join(names)} have the same filename form "
                     f"({sanitize_model_name(names[0])}); rename one shortcut's model or remove it")
    report_error("Nothing was run.")
    sys.exit(1)


def check_models_available(models: List[str], start_ollama: bool, assume_yes: bool) -> None:
    """Start Ollama if needed, check local models' settings, test each model, and stop if
    the user declines to continue."""
    click.echo("\n" + "=" * 70)
    click.echo("SANITY CHECK: Testing selected model access times")
    click.echo("=" * 70 + "\n")

    check_filename_collisions()
    start_ollama_if_needed(models, allowed=start_ollama)
    check_local_models(models)
    access_times = check_model_access_times(models)

    if any(t is None for t in access_times.values()):
        if not present_model_access_report(access_times, assume_yes=assume_yes):
            click.echo(format_error("experiment", "Experiment cancelled by user"), err=True)
            sys.exit(0)
    else:
        click.echo("All selected models are available.\n")
    click.echo()
