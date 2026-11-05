#!/usr/bin/env python3
"""Interactive input for experiment.py: prompts for any parameter not given on the
command line, offering the previous run's value as Option 0, plus yes/no confirmations.
"""

import logging
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional

import click

from config import VALID_FORMATS, get_available_models, resolve_model_name
from experiment_files import RunSettings
from utils import format_error

# Shared with experiment.py so every log line carries the same logger name.
logger = logging.getLogger("experiment")


def display_last_run_offer(config):
    """Display previous run configuration and ask if user wants to use it."""
    click.echo("\n" + "=" * 70)
    click.echo("PREVIOUS EXPERIMENT CONFIGURATION")
    click.echo("=" * 70 + "\n")

    timestamp = config.get("timestamp", "unknown")
    click.echo(f"Last run: {timestamp}\n")

    click.echo("Configuration:")
    click.echo(f"  Models:       {', '.join(config.get('model', []))}")
    click.echo(f"  Format:       {config.get('format_type', 'not set')}")
    click.echo(f"  Prompts:      {', '.join(config.get('prompts', []))}")
    click.echo(f"  Experiments:  {', '.join(config.get('experiments', []))}")
    click.echo(f"  Iterations:   {config.get('iterations', 'not set')}")
    click.echo(f"  Temperatures: {', '.join(config.get('temperatures', [])) if config.get('temperatures') else 'default'}")
    if config.get('batch_file'):
        click.echo(f"  Batch file:   {config.get('batch_file')}")
    click.echo()

    try:
        use_previous = click.confirm("Use previous configuration?", default=True)
        return use_previous
    except click.Abort:
        return False


def confirm_or_assume(question: str, assume_yes: bool) -> bool:
    """
    Ask a yes/no question (default yes), or auto-answer yes when assume_yes is set.

    assume_yes is used by non-interactive callers (e.g. experiment_server.py),
    which have no terminal to answer prompts. The auto-answer is echoed so the
    decision is visible in the output log.
    """
    if assume_yes:
        click.echo(f"{question} [auto-answered yes: --yes]")
        return True
    try:
        return click.confirm(question, default=True)
    except click.Abort:
        return False


def show_error(message: str) -> None:
    """Print a formatted error to stderr (the prompt then asks again)."""
    click.echo(format_error("experiment", message), err=True)


def access_line(model: str, elapsed: Optional[float]) -> str:
    """One row of the model access report."""
    if elapsed is None:
        return f"  ✗ {model:<20} UNAVAILABLE"
    status = "OK" if elapsed < 5 else "SLOW" if elapsed < 10 else "VERY SLOW"
    return f"  ✓ {model:<20} {elapsed:6.2f}s [{status}]"


def present_model_access_report(access_times: Dict[str, Optional[float]], assume_yes: bool = False) -> bool:
    """
    Present model access times to user and ask for confirmation.

    Args:
        access_times: Dict of model access times from check_model_access_times()
        assume_yes: If True, continue without asking (see confirm_or_assume)

    Returns:
        True if user wants to continue, False if user wants to cancel
    """
    click.echo("\n" + "=" * 70)
    click.echo("MODEL ACCESS TIME REPORT")
    click.echo("=" * 70 + "\n")

    ordered = sorted(access_times.items())
    for model, elapsed in ordered:
        click.echo(access_line(model, elapsed))
    click.echo()

    working = [m for m, t in ordered if t is not None]
    problems = [m for m, t in ordered if t is None]
    if working:
        click.echo(f"Working models: {', '.join(working)}")
    if problems:
        show_error(f"Unavailable models: {', '.join(problems)}")
    click.echo()

    return confirm_or_assume("Continue with experiment?", assume_yes)


# Sentinel returned by ask_one when the user chose Option 0 and a previous value exists.
USE_PREVIOUS = object()


def offer_previous(previous_value: Optional[tuple]) -> None:
    """Show Option 0 if there is a previous value to reuse."""
    if previous_value:
        click.echo(f"  0) Use previous: {', '.join(previous_value)}")


def ask_one(message: str, previous_value: Optional[tuple]):
    """Prompt once. Returns the stripped text, USE_PREVIOUS for a valid '0', or None to ask again."""
    value = click.prompt(message, default='').strip()
    if value != '0':
        return value
    if previous_value:
        return USE_PREVIOUS
    show_error("No previous configuration available")
    return None


def is_acceptable(value: str, is_path: bool, validate_fn: Optional[Callable]) -> bool:
    """Check a typed value (file must exist if is_path; validate_fn must pass), reporting why not."""
    if is_path and not Path(value).exists():
        show_error(f"File does not exist: {value}")
        return False
    if not validate_fn:
        return True
    is_valid, error_msg = validate_fn(value)
    if not is_valid:
        show_error(error_msg)
    return is_valid


def prompt_for_multiple(prompt_text, is_path=False, validate_fn=None, previous_value=None):
    """
    Prompt user for multiple values. Press Enter to finish.
    If is_path=True, verify files exist.
    If validate_fn provided, calls it with the value and expects (is_valid, error_msg) tuple.
    If previous_value provided (tuple), offer Option 0 to use previous configuration.
    """
    offer_previous(previous_value)
    values = []
    while True:
        value = ask_one(f"{prompt_text} #{len(values) + 1} (or press Enter to finish, or '0' for previous): ",
                        previous_value)
        if value is USE_PREVIOUS:
            return previous_value
        if value == '':
            return tuple(values)
        if value is not None and is_acceptable(value, is_path, validate_fn):
            values.append(value)


def validate_model(model_name):
    """
    Validate that a model name is supported (configured in models.json).
    Returns (is_valid, error_msg) tuple.
    """
    all_shortcuts = all_model_shortcuts()

    # A known shortcut, or a name that resolve_model_name maps to something
    if model_name in all_shortcuts or resolve_model_name(model_name) != model_name:
        return True, ""
    return False, f"Model '{model_name}' not found. Available: {', '.join(sorted(all_shortcuts))}"


def add_format(fmt: str, selected: List[str]) -> None:
    """Add a known format to the selection unless it is already there."""
    if fmt in selected:
        click.echo(f"  {fmt} already selected")
        return
    selected.append(fmt)
    click.echo(f"  Added: {fmt}")


def prompt_for_format(previous_value=None):
    """
    Prompt user to select output format(s).
    Returns tuple of formats. If user types 'all', returns all valid formats.
    If previous_value provided (tuple), offer Option 0 to use previous configuration.
    Press Enter with no input to finish selection.
    """
    click.echo("Available formats: " + ", ".join(VALID_FORMATS))
    offer_previous(previous_value)

    selected = []
    index = 1  # counts accepted entries, including duplicates
    while True:
        fmt = ask_one(f"Enter format #{index} (or press Enter to finish, or '0' for previous,"
                      f" or type 'all' for all formats): ", previous_value)
        if fmt is USE_PREVIOUS:
            return previous_value
        if fmt is None:
            continue
        final, counted = format_entry_outcome(fmt, selected)
        if final:
            return final
        index += counted


def format_entry_outcome(fmt: str, selected: List[str]):
    """Apply one typed format entry. Returns (final selection or None, whether the entry counted)."""
    if fmt == '' and selected:
        return tuple(selected), False
    if fmt == 'all':
        return tuple(VALID_FORMATS), False
    if fmt == '':
        show_error("At least one format is required")
        return None, False
    if fmt not in VALID_FORMATS:
        show_error(f"Unknown format: {fmt}. Available: {', '.join(VALID_FORMATS)}")
        return None, False
    add_format(fmt, selected)
    return None, True


def previous_value(previous_config: Optional[dict], key: str) -> Optional[tuple]:
    """A list value from the previous run's config as a tuple, or None if absent/empty."""
    if not previous_config:
        return None
    value = previous_config.get(key, [])
    if isinstance(value, str):  # old-style configs stored a single format as a string
        value = [value] if value else []
    return tuple(value) if value else None


def nothing_specified(settings: RunSettings) -> bool:
    """True if none of models, formats, prompts or experiments came from the command line."""
    return not (settings.models or settings.formats or settings.prompts or settings.experiments)


def show_previous_config(previous_config: dict) -> None:
    """Display the previous run's configuration, which the prompts offer as Option 0."""
    def joined(key):
        return ', '.join(previous_config.get(key, []))

    fmt_config = previous_config.get('format_type', [])
    click.echo("\n" + "=" * 70)
    click.echo("PREVIOUS EXPERIMENT CONFIGURATION (available as Option 0)")
    click.echo("=" * 70 + "\n")
    click.echo(f"Last run: {previous_config.get('timestamp', 'unknown')}\n")
    click.echo("Configuration:")
    click.echo(f"  Models:       {joined('model')}")
    click.echo(f"  Formats:      {fmt_config if isinstance(fmt_config, str) else ', '.join(fmt_config)}")
    click.echo(f"  Prompts:      {joined('prompts')}")
    click.echo(f"  Experiments:  {joined('experiments')}")
    click.echo(f"  Iterations:   {previous_config.get('iterations', 'not set')}")
    click.echo(f"  Temperatures: {joined('temperatures') if previous_config.get('temperatures') else 'default'}")
    click.echo(f"  Format Hardness: {previous_config.get('format_hardness', 'not set')}")
    if previous_config.get('batch_file'):
        click.echo(f"  Batch file:   {previous_config.get('batch_file')}")
    click.echo()


def require(values: tuple, what: str) -> tuple:
    """Exit with an error if a required multi-value parameter ended up empty."""
    if not values:
        click.echo(format_error("experiment", f"At least one {what} is required"), err=True)
        sys.exit(1)
    return values


def all_model_shortcuts() -> List[str]:
    """Every model shortcut configured in models.json."""
    return [shortcut for models_dict in get_available_models().values() for shortcut in models_dict]


def ask_models(previous_config: Optional[dict]) -> tuple:
    click.echo(f"Available models: {', '.join(sorted(all_model_shortcuts()))}")
    return require(prompt_for_multiple("Enter model", validate_fn=validate_model,
                                       previous_value=previous_value(previous_config, 'model')), "model")


def ask_hardness(previous_config: Optional[dict]) -> str:
    previous_hardness = previous_config.get('format_hardness') if previous_config else None
    return click.prompt("Enter format hardness", type=click.Choice(['soft', 'hard']),
                        default=previous_hardness or 'soft', show_default=True)


def ask_iterations(previous_config: Optional[dict]) -> int:
    previous_iterations = previous_config.get('iterations', 1) if previous_config else 1
    return click.prompt("Enter number of iterations (1-99)", type=click.IntRange(1, 99), default=previous_iterations)


def ask_temperatures(previous_config: Optional[dict]) -> tuple:
    click.echo("Enter temperature values (2-digit format like 08 for 0.8, or leave blank for default)")
    return prompt_for_multiple("Enter temperature", previous_value=previous_value(previous_config, 'temperatures'))
