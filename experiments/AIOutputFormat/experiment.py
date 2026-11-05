#!/usr/bin/env python3

import click
import os
import logging
import sys
import time
from datetime import datetime
from pathlib import Path
from dataclasses import dataclass, field
from itertools import product
from typing import Any, Callable, List, Dict, NamedTuple, Optional, Tuple

from providers import generate, get_provider, reinitialize_ollama_model, invoke_ollama
from ollama_service import ensure_ollama_running
from config import VALID_FORMATS, FORMAT_EXTENSIONS, sanitize_model_name, resolve_model_name, get_available_models, get_format_instruction, model_supports_temperature, parse_temperature, get_model_timeout
from utils import format_error, print_error
import json

logger = logging.getLogger(__name__)

LAST_RUN_FILE = Path(".experiment_last_run.json")
MAX_GENERATION_RETRIES = 3  # Number of retries after initial attempt on timeout


def hardness_code_for(format_hardness: str) -> str:
    """Filename code for a format hardness: 'fs' (soft) or 'fh' (hard)."""
    return 'fs' if format_hardness == 'soft' else 'fh'


@dataclass(frozen=True)
class OutputKey:
    """The filename identity of a series of output files, minus timestamp, temperature and iteration.

    Files are named TIMESTAMP-EXPERIMENT-PROMPT-HARDNESS-MODEL-tNN-II.EXT.
    """
    model: str           # resolved (full) model name; sanitized when used in a filename
    experiment: str
    prompt_name: str     # prompt file name without extension
    format_type: str
    hardness_code: str   # 'fs' or 'fh'


@dataclass
class FormatJob:
    """One unit of work for process_format: all iterations of one OutputKey at one temperature."""
    key: OutputKey
    master_prompt: str
    temp_tag: str                # filename temperature component, e.g. 't08' or 'txx'
    provider: Any = None         # provider callable from providers.get_provider
    prompt_file_idx: Optional[int] = None    # position of this prompt file on the command line
    total_prompt_files: Optional[int] = None


@dataclass
class RunContext:
    """Run-wide settings that every FormatJob shares."""
    iterations: int
    format_hardness: str = 'soft'
    batch_file: Optional[str] = None
    resume_mode: bool = False
    format_instructions: Dict[str, str] = field(default_factory=dict)  # cache: format -> instruction


@dataclass
class RunSettings:
    """All experiment.py command-line parameters (field names match the click options).

    Missing values are filled in interactively by fill_missing_settings. Every field
    except restart, assume_yes and start_ollama is saved to .experiment_last_run.json.
    """
    models: Tuple[str, ...]
    formats: List[str]
    prompts: Tuple[str, ...]
    experiments: Tuple[str, ...]
    iterations: Optional[int]
    temperatures: Tuple[str, ...]
    batch_file: Optional[str]
    debug: bool
    format_hardness: Optional[str]
    restart: bool = False
    assume_yes: bool = False
    start_ollama: bool = True


def temperature_tag(supports_temp: bool, temp_component: Optional[str]) -> str:
    """Filename temperature component: 't' + 2 digits, or 'txx' when no temperature applies."""
    return f"t{temp_component}" if (supports_temp and temp_component is not None) else "txx"


def find_completed_iterations(key: OutputKey, temp_filter: Optional[str] = None) -> dict:
    """
    Scan results folder to find which iterations exist for this output key and temperature.
    Returns dict: {iteration_num: (filepath, timestamp), ...}
    Used to detect incomplete experiments and support resuming.

    temp_filter: temperature glob component to match exactly (e.g. 't01', 'txx').
                 None matches any temperature — use for existence checks, not resume.
    """
    completed = {}
    results_dir = Path("results")

    if not results_dir.exists():
        return completed

    ext = FORMAT_EXTENSIONS.get(key.format_type, key.format_type)
    model_name = sanitize_model_name(key.model)
    temp_glob = temp_filter if temp_filter is not None else "*"

    # Search for files matching pattern: TIMESTAMP-EXPERIMENT-PROMPT-HARDNESS-MODEL-tNN-NN.FORMAT
    pattern = f"*-{key.experiment}-{key.prompt_name}-{key.hardness_code}-{model_name}-{temp_glob}-*.{ext}"
    for filepath in results_dir.glob(pattern):
        try:
            stem = filepath.stem
            parts = stem.split('-')
            # iteration is last part; timestamp is first part (14 digits)
            iteration_str = parts[-1]
            iteration = int(iteration_str)
            timestamp = parts[0]
            completed[iteration] = (filepath, timestamp)
        except (ValueError, IndexError):
            pass

    return completed


def save_run_config(settings: RunSettings):
    """Save experiment configuration to file for quick re-run.

    Key names ('model', 'format_type') are kept for compatibility with existing
    files and with experiment_server.py, which reads this file.
    """
    config = {
        "model": list(settings.models or []),
        "format_type": list(settings.formats or []),
        "prompts": list(settings.prompts or []),
        "experiments": list(settings.experiments or []),
        "iterations": settings.iterations,
        "temperatures": list(settings.temperatures or []),
        "batch_file": settings.batch_file,
        "debug": settings.debug,
        "format_hardness": settings.format_hardness,
        "timestamp": datetime.now().isoformat()
    }
    try:
        with open(LAST_RUN_FILE, 'w') as f:
            json.dump(config, f, indent=2)
        logger.debug(f"Saved run configuration to {LAST_RUN_FILE}")
    except Exception as e:
        logger.warning(f"Could not save run configuration: {e}")


def load_run_config():
    """Load previous experiment configuration from file."""
    if not LAST_RUN_FILE.exists():
        return None
    try:
        with open(LAST_RUN_FILE, 'r') as f:
            config = json.load(f)
        logger.debug(f"Loaded run configuration from {LAST_RUN_FILE}")
        return config
    except Exception as e:
        logger.warning(f"Could not load run configuration: {e}")
        return None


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


def check_model_access_times(models_to_check: List[str]) -> Dict[str, Optional[float]]:
    """
    Test access time for each model.

    Args:
        models_to_check: List of model shortcuts or names to test

    Returns:
        Dict mapping model names to access time in seconds (or None if failed)
    """
    access_times = {}

    for model in models_to_check:
        # Resolve shortcut to full name
        actual_model = resolve_model_name(model)

        try:
            click.echo(f"  Testing {model:<20}...", nl=False)
            sys.stderr.flush()

            # Time the provider creation
            start = time.time()
            provider = get_provider(actual_model)

            # Quick test invoke to ensure it's responsive (with 10 second timeout)
            response, _, _ = generate(actual_model, "test", provider=provider, timeout=10)
            elapsed = time.time() - start

            access_times[model] = elapsed
            click.echo(f" OK ({elapsed:.2f}s)")

        except TimeoutError:
            access_times[model] = None
            click.echo(" TIMEOUT (>10s)")
        except Exception as e:
            access_times[model] = None
            click.echo(f" ERROR: {type(e).__name__}")
            logger.debug(f"Error testing {model}: {e}")

    return access_times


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


def normalize_formats(format_type) -> List[str]:
    """
    Convert the -f/--format value(s) into an ordered, de-duplicated list of formats.

    Accepts a string, a tuple/list (from the repeatable -f option or
    prompt_for_format), or an empty value. 'all' anywhere, or no value at all,
    expands to every format in VALID_FORMATS.
    """
    if not format_type:
        return list(VALID_FORMATS)
    values = [format_type] if isinstance(format_type, str) else list(format_type)
    if 'all' in values:
        return list(VALID_FORMATS)
    return list(dict.fromkeys(values))


def start_ollama_if_needed(models: List[str], allowed: bool) -> None:
    """If any selected model runs on Ollama, make sure the Ollama server is up.

    Starts `ollama serve` in the background when it isn't running (see
    ollama_service.py) unless allowed is False (--no-start-ollama). Failure is
    reported but not fatal: the access check that follows flags those models.
    """
    ollama_models = [m for m in models if get_provider(resolve_model_name(m)) is invoke_ollama]
    if not ollama_models:
        return
    if not allowed:
        click.echo(f"Ollama models selected ({', '.join(ollama_models)}); not auto-starting Ollama [--no-start-ollama]")
        return
    click.echo(f"Ollama models selected ({', '.join(ollama_models)}); checking the Ollama server...")
    ensure_ollama_running(echo=click.echo)
    click.echo()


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

    working_models = []
    problem_models = []

    for model, elapsed in sorted(access_times.items()):
        if elapsed is None:
            problem_models.append(model)
            click.echo(f"  ✗ {model:<20} UNAVAILABLE")
        else:
            working_models.append((model, elapsed))
            status = "OK" if elapsed < 5 else "SLOW" if elapsed < 10 else "VERY SLOW"
            click.echo(f"  ✓ {model:<20} {elapsed:6.2f}s [{status}]")

    click.echo()

    if working_models:
        click.echo(f"Working models: {', '.join([m[0] for m in working_models])}")

    if problem_models:
        click.echo(format_error("experiment", f"Unavailable models: {', '.join(problem_models)}"), err=True)

    click.echo()

    # Ask for confirmation
    return confirm_or_assume("Continue with experiment?", assume_yes)


def generate_filename(timestamp: str, key: OutputKey, temp_tag: str, index: int) -> str:
    """
    Generate output filename: YYYYMMDDHHMMSS-experimentname-promptname-hardnessf-modelname-tNN-nn.ext
    where hardnessf is 'fs' (soft) or 'fh' (hard), and tNN is temp_tag (two digits or "xx").
    """
    ext = FORMAT_EXTENSIONS[key.format_type]
    sanitized_model = sanitize_model_name(key.model)
    return f"{timestamp}-{key.experiment}-{key.prompt_name}-{key.hardness_code}-{sanitized_model}-{temp_tag}-{index:02d}.{ext}"


def get_first_iteration_timestamp() -> str:
    """Return current timestamp for output files (YYYYMMDDHHmmss)."""
    return datetime.now().strftime("%Y%m%d%H%M%S")


def get_model_help():
    """Generate help text with available model shortcuts."""
    available = get_available_models()
    shortcuts = []
    for provider, models in available.items():
        for shortcut in models.keys():
            shortcuts.append(shortcut)
    return f"Model shortcut or full name (configured: {', '.join(sorted(shortcuts))})"


@dataclass
class FormatResult:
    """Outcome of process_format for one FormatJob."""
    processed_files: List[Tuple[str, bool]]  # (filename, has_non_ascii) per saved file
    timestamp: str                           # timestamp shared by this job's output files
    timed_out: bool = False                  # True if a generation exhausted all timeout retries


@dataclass
class Generation:
    """Outcome of one generate_with_retries call."""
    output: Optional[str] = None
    response_complete: bool = True
    incomplete_reason: Optional[str] = None
    failed: bool = False       # a non-timeout error occurred (not retried)
    timed_out: bool = False    # at least one attempt timed out
    saved_file: Optional[Tuple[str, bool]] = None  # (filename, has_non_ascii) once written

    @property
    def retries_exhausted(self) -> bool:
        """Timed out and never produced output: the model should be skipped."""
        return self.timed_out and self.output is None


def resolve_resume_state(job: FormatJob, run: RunContext) -> Tuple[Dict[int, tuple], str]:
    """Return (completed_iterations, timestamp) for a job.

    In resume mode, existing files for this key and temperature count as completed,
    and their first timestamp is reused so the set keeps one timestamp. Otherwise
    (or if nothing exists yet) a new timestamp is taken.
    """
    if run.resume_mode:
        completed = find_completed_iterations(job.key, temp_filter=job.temp_tag)
        if completed:
            return completed, completed[min(completed.keys())][1]
    return {}, get_first_iteration_timestamp()


def format_instruction_for(format_type: str, run: RunContext) -> str:
    """Format instruction text appended to every prompt (from the run cache if present)."""
    if format_type in run.format_instructions:
        return run.format_instructions[format_type]
    return get_format_instruction(format_type, run.format_hardness)


def build_prompts(job: FormatJob, run: RunContext) -> List[str]:
    """Prompts to send: the master prompt, or each batch-file line, plus the format instruction."""
    format_instruction = format_instruction_for(job.key.format_type, run)
    logger.debug(f"Format instruction: {format_instruction}")
    if not run.batch_file:
        return [job.master_prompt + "\n\n" + format_instruction]

    logger.info(f"Loading batch file: {run.batch_file}")
    with open(run.batch_file, 'r') as f:
        batch_prompts = [line.rstrip('\n') for line in f if line.strip()]
    prompts = [p + "\n\n" + format_instruction for p in batch_prompts]
    logger.info(f"Loaded {len(prompts)} prompts from batch file")
    return prompts


def progress_label(job: FormatJob, prompt_idx: int, prompt_count: int) -> str:
    """Describe which prompt is being processed, e.g. 'prompt file 1/2 (batch prompt 3/5)'."""
    batch_part = f"{prompt_idx}/{prompt_count}" if prompt_count > 1 else None
    if job.prompt_file_idx is None or job.total_prompt_files is None:
        return f"prompt {batch_part}" if batch_part else "prompt"
    label = f"prompt file {job.prompt_file_idx}/{job.total_prompt_files}"
    return f"{label} (batch prompt {batch_part})" if batch_part else label


def report(message: str, level: int = logging.INFO, err: bool = False, exc_info: bool = False) -> None:
    """Echo a message to the console (as a formatted error if err) and log it."""
    click.echo(format_error("experiment", message) if err else message, err=err)
    logger.log(level, message, exc_info=exc_info)


class IterationRef(NamedTuple):
    """Which batch prompt (1-based) and iteration a generation belongs to."""
    prompt_idx: int
    iteration: int


def _handle_timeout(model: str, ref: IterationRef, attempt: int) -> None:
    """Report a timed-out attempt and, if retries remain, reinitialize the model."""
    total_attempts = MAX_GENERATION_RETRIES + 1
    timeout_secs = get_model_timeout(model)
    report(f"TIMEOUT: {model} exceeded {timeout_secs}s on prompt {ref.prompt_idx},"
           f" iteration {ref.iteration}, attempt {attempt}/{total_attempts}", logging.ERROR, err=True)
    if attempt <= MAX_GENERATION_RETRIES:
        report(f"Reinitializing {model} before retry {attempt + 1}/{total_attempts}...", logging.WARNING)
        reinitialize_ollama_model(model)


def generate_with_retries(job: FormatJob, prompt: str, ref: IterationRef) -> Generation:
    """Call the model, retrying (after reinitializing) on timeouts only.

    Ctrl-C exits the program. Any other error ends this iteration without retry.
    """
    model = job.key.model
    result = Generation()
    for attempt in range(1, MAX_GENERATION_RETRIES + 2):
        try:
            logger.debug(f"Calling generate() for {model} (attempt {attempt}/{MAX_GENERATION_RETRIES + 1})")
            result.output, result.response_complete, result.incomplete_reason = generate(model, prompt, provider=job.provider)
            result.failed = result.timed_out = False
            return result
        except KeyboardInterrupt:
            logger.warning("Processing interrupted by user")
            click.echo(format_error("experiment", "Processing cancelled by user"), err=True)
            sys.exit(1)
        except TimeoutError:
            result.timed_out = True
            _handle_timeout(model, ref, attempt)
        except Exception as e:
            result.failed = True
            report(f"Error processing prompt {ref.prompt_idx}, iteration {ref.iteration}: {type(e).__name__}: {e}",
                   logging.ERROR, err=True, exc_info=True)
            return result
    return result


def write_meta_sidecar(filename: str, generation: Generation) -> None:
    """Write results/meta/<stem>.meta.json recording whether the response was complete."""
    meta_dir = Path("results") / "meta"
    meta_dir.mkdir(exist_ok=True)
    meta = {"responseComplete": generation.response_complete}
    if not generation.response_complete and generation.incomplete_reason:
        meta["incompleteReason"] = generation.incomplete_reason
    with open(meta_dir / (Path(filename).stem + ".meta.json"), 'w', encoding='utf-8') as f:
        json.dump(meta, f)


def save_output(filename: str, generation: Generation) -> Optional[Tuple[str, bool]]:
    """Write one output file plus its meta sidecar.

    Returns (filename, has_non_ascii), or None if the file already exists (never overwritten).
    """
    output_path = Path("results") / filename
    if output_path.exists():
        report(f"File already exists: {output_path}", logging.ERROR, err=True)
        return None

    logger.debug(f"Writing output to {output_path}")
    with open(output_path, 'w', encoding='utf-8') as f:  # UTF-8 handles any Unicode characters
        f.write(generation.output)
    write_meta_sidecar(filename, generation)

    has_non_ascii = any(ord(char) > 127 for char in generation.output)
    logger.info(f"Saved (with non-ASCII): {output_path}" if has_non_ascii else f"Saved: {output_path}")
    click.echo(f"Saved: {output_path}")
    return filename, has_non_ascii


def pending_iterations(completed: Dict[int, tuple], iterations: int) -> List[int]:
    """Iteration numbers still to generate; logs what resume mode skips."""
    if completed:
        max_completed = max(completed.keys())
        if max_completed >= iterations:
            logger.info(f"All {iterations} iterations already completed")
            return []
        logger.info(f"Skipping iterations 1-{max_completed} (already completed)")
    return [i for i in range(1, iterations + 1) if i not in completed]


def run_iteration(job: FormatJob, prompt: str, ref: IterationRef, timestamp: str) -> Generation:
    """Generate one output and save it. Returns the Generation (saved_file set if written)."""
    generation = generate_with_retries(job, prompt, ref)
    if generation.retries_exhausted or generation.failed:
        return generation  # nothing to save
    logger.debug(f"Generated output, length: {len(generation.output)} characters")
    generation.saved_file = save_output(generate_filename(timestamp, job.key, job.temp_tag, ref.iteration), generation)
    return generation


def process_format(job: FormatJob, run: RunContext) -> FormatResult:
    """
    Process a single format: append the format instruction and generate run.iterations
    output files per prompt, skipping iterations already completed when resuming.

    Stops early, with timed_out=True, if a generation exhausts its timeout retries.
    If job.provider is set, it is used for all generations.
    """
    format_type, iterations = job.key.format_type, run.iterations
    logger.info(f"Starting format processing - Format: {format_type}, Model: {job.key.model}, Iterations: {iterations}")

    completed, timestamp = resolve_resume_state(job, run)
    pending = pending_iterations(completed, iterations)
    if not pending:
        return FormatResult([], timestamp)

    prompts = build_prompts(job, run)
    result = FormatResult([], timestamp)
    for prompt_idx, prompt in enumerate(prompts, 1):
        for iteration in pending:
            report(f"Processing {progress_label(job, prompt_idx, len(prompts))}, "
                   f"iteration {iteration}/{iterations}, format {format_type}...")
            generation = run_iteration(job, prompt, IterationRef(prompt_idx, iteration), timestamp)
            if generation.retries_exhausted:
                result.timed_out = True
                return result
            if generation.saved_file:
                result.processed_files.append(generation.saved_file)

    logger.info(f"Format {format_type} processing complete. Processed {len(result.processed_files)} files.")
    return result


def prompt_for_multiple(prompt_text, is_path=False, validate_fn=None, previous_value=None):
    """
    Prompt user for multiple values. Press Enter to finish.
    If is_path=True, verify files exist.
    If validate_fn provided, calls it with the value and expects (is_valid, error_msg) tuple.
    If previous_value provided (tuple), offer Option 0 to use previous configuration.
    """
    values = []
    index = 1

    # Show Option 0 if previous value exists
    if previous_value:
        click.echo(f"  0) Use previous: {', '.join(previous_value)}")

    while True:
        if is_path:
            prompt_msg = f"{prompt_text} #{index} (or press Enter to finish, or '0' for previous): "
        else:
            prompt_msg = f"{prompt_text} #{index} (or press Enter to finish, or '0' for previous): "

        value = click.prompt(prompt_msg, default='').strip()

        # Check for Option 0 (use previous)
        if value == '0':
            if previous_value:
                return previous_value
            else:
                click.echo(format_error("experiment", "No previous configuration available"), err=True)
                continue

        # Empty input finishes
        if not value:
            break

        # Validate file exists if needed
        if is_path and not Path(value).exists():
            click.echo(format_error("experiment", f"File does not exist: {value}"), err=True)
            continue

        # Validate with custom function if provided
        if validate_fn:
            is_valid, error_msg = validate_fn(value)
            if not is_valid:
                click.echo(format_error("experiment", error_msg), err=True)
                continue

        values.append(value)
        index += 1

    return tuple(values)


def validate_model(model_name):
    """
    Validate that a model name is supported (configured in models.json).
    Returns (is_valid, error_msg) tuple.
    """
    available = get_available_models()
    all_shortcuts = []
    for provider, models_dict in available.items():
        all_shortcuts.extend(models_dict.keys())

    # Check if it's a known shortcut
    if model_name in all_shortcuts:
        return True, ""

    # Check if it resolves to a known model via resolve_model_name
    resolved = resolve_model_name(model_name)
    if resolved != model_name:  # It was resolved to something
        return True, ""

    # Not found
    available_str = ', '.join(sorted(all_shortcuts))
    return False, f"Model '{model_name}' not found. Available: {available_str}"


def prompt_for_format(previous_value=None):
    """
    Prompt user to select output format(s).
    Returns tuple of formats. If user types 'all', returns all valid formats.
    If previous_value provided (tuple), offer Option 0 to use previous configuration.
    Press Enter with no input to finish selection.
    """
    click.echo("Available formats: " + ", ".join(VALID_FORMATS))

    # Show Option 0 if previous value exists
    if previous_value:
        click.echo(f"  0) Use previous: {', '.join(previous_value)}")

    selected_formats = []
    index = 1

    while True:
        prompt_msg = f"Enter format #{index} (or press Enter to finish, or '0' for previous, or type 'all' for all formats): "
        fmt = click.prompt(prompt_msg, default='').strip()

        # Check for Option 0 (use previous)
        if fmt == '0':
            if previous_value:
                return previous_value
            else:
                click.echo(format_error("experiment", "No previous configuration available"), err=True)
                continue

        # Empty input finishes
        if not fmt:
            if not selected_formats:
                click.echo(format_error("experiment", "At least one format is required"), err=True)
                continue
            return tuple(selected_formats)

        # User selected all - return all valid formats
        if fmt == 'all':
            return tuple(VALID_FORMATS)

        # Validate format
        if fmt not in VALID_FORMATS:
            click.echo(format_error("experiment", f"Unknown format: {fmt}. Available: {', '.join(VALID_FORMATS)}"), err=True)
            continue

        # Add format if not duplicate
        if fmt not in selected_formats:
            selected_formats.append(fmt)
            click.echo(f"  Added: {fmt}")
        else:
            click.echo(f"  {fmt} already selected")

        index += 1


# ---------------------------------------------------------------------------
# Gathering parameters (command line first, interactive prompts for the rest)
# ---------------------------------------------------------------------------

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


def check_models_available(settings: RunSettings) -> None:
    """Start Ollama if needed, test each model, and stop if the user declines to continue."""
    click.echo("\n" + "=" * 70)
    click.echo("SANITY CHECK: Testing selected model access times")
    click.echo("=" * 70 + "\n")

    start_ollama_if_needed(list(settings.models), allowed=settings.start_ollama)
    access_times = check_model_access_times(list(settings.models))

    if any(t is None for t in access_times.values()):
        if not present_model_access_report(access_times, assume_yes=settings.assume_yes):
            click.echo(format_error("experiment", "Experiment cancelled by user"), err=True)
            sys.exit(0)
    else:
        click.echo("All selected models are available.\n")
    click.echo()


def fill_missing_settings(settings: RunSettings, previous_config: Optional[dict]) -> None:
    """Prompt for every parameter not given on the command line (in a fixed order)."""
    fill_models_and_formats(settings, previous_config)
    fill_run_parameters(settings, previous_config)


def fill_models_and_formats(settings: RunSettings, previous_config: Optional[dict]) -> None:
    """Models (then the availability check), formats and format hardness."""
    if not settings.models:
        settings.models = ask_models(previous_config)
    check_models_available(settings)

    if not settings.formats:
        settings.formats = prompt_for_format(previous_value=previous_value(previous_config, 'format_type'))
    settings.formats = normalize_formats(settings.formats)  # always a list of concrete formats from here on

    if not settings.format_hardness:
        settings.format_hardness = ask_hardness(previous_config)


def fill_run_parameters(settings: RunSettings, previous_config: Optional[dict]) -> None:
    """Prompt files, experiment names, iterations and temperatures."""
    if not settings.prompts:
        settings.prompts = require(prompt_for_multiple("Enter prompt file path", is_path=True,
                                                       previous_value=previous_value(previous_config, 'prompts')),
                                   "prompt file")
    if not settings.experiments:
        settings.experiments = require(prompt_for_multiple("Enter experiment name",
                                                           previous_value=previous_value(previous_config, 'experiments')),
                                       "experiment name")
    if settings.iterations is None:
        settings.iterations = ask_iterations(previous_config)
    if settings.temperatures:
        return
    if settings.assume_yes:
        click.echo("No temperature given; using model default temperature [--yes]")
    else:
        settings.temperatures = ask_temperatures(previous_config)


# ---------------------------------------------------------------------------
# Run setup
# ---------------------------------------------------------------------------

def configure_logging(debug: bool) -> None:
    """Log to stderr and experiment_run.log; DEBUG level with --debug, else WARNING."""
    logging.basicConfig(
        level=logging.DEBUG if debug else logging.WARNING,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[logging.StreamHandler(sys.stderr), logging.FileHandler('experiment_run.log', mode='a')],
        force=True
    )


def log_batch_start(settings: RunSettings) -> None:
    logger.info("=" * 80)
    logger.info("EXPERIMENT BATCH START")
    logger.info(f"Models: {', '.join(settings.models)}")
    logger.info(f"Experiments: {', '.join(settings.experiments)}")
    logger.info(f"Prompts: {', '.join(settings.prompts)}")
    logger.info(f"Temperatures: {', '.join(settings.temperatures) if settings.temperatures else 'default'}")
    logger.info(f"Formats: {', '.join(settings.formats) if settings.formats else 'all'}, Iterations: {settings.iterations}")
    logger.info(f"Debug mode: {settings.debug}")
    logger.info("=" * 80)


def validate_models_or_exit(models: tuple) -> None:
    for m in models:
        is_valid, error_msg = validate_model(m)
        if not is_valid:
            click.echo(format_error("experiment", error_msg), err=True)
            sys.exit(1)


def find_incomplete_combos(settings: RunSettings) -> List[tuple]:
    """(model, experiment, prompt_file, format, max_iteration) for every partly-done series."""
    incomplete = []
    hardness_code = hardness_code_for(settings.format_hardness)
    for m, exp, prompt_file, fmt in product(settings.models, settings.experiments, settings.prompts, settings.formats):
        key = OutputKey(resolve_model_name(m), exp, Path(prompt_file).stem, fmt, hardness_code)
        completed = find_completed_iterations(key)
        if completed and max(completed.keys()) < settings.iterations:
            incomplete.append((m, exp, prompt_file, fmt, max(completed.keys())))
    return incomplete


def decide_resume_mode(settings: RunSettings) -> bool:
    """True to skip already-completed iterations; asks the user if incomplete runs exist."""
    if settings.restart:
        logger.info("--restart flag set: regenerating all iterations")
        return False

    logger.info("Checking for incomplete experiments...")
    incomplete = find_incomplete_combos(settings)
    if not incomplete:
        return True

    click.echo(f"\nFound {len(set(c[:3] for c in incomplete))} incomplete experiment combination(s)")
    for m, exp, prompt_file, fmt, max_iter in incomplete[:3]:
        click.echo(f"  {m} / {exp} / {Path(prompt_file).stem} / {fmt}: up to iteration {max_iter}")
    if len(incomplete) > 3:
        click.echo(f"  ... and {len(incomplete) - 3} more")
    click.echo()

    if not confirm_or_assume("Resume from where you left off?", settings.assume_yes):
        click.echo("Restarting from iteration 1 (may overwrite existing files)\n")
        return False
    click.echo("Resuming incomplete experiments\n")
    logger.info("Resume mode enabled: will skip completed iterations")
    return True


def load_prompt_files(prompts: tuple) -> Dict[str, str]:
    """Read every prompt file once, up front."""
    logger.info("Pre-loading prompts into cache...")
    cache = {}
    for prompt_file in prompts:
        with open(prompt_file, 'r') as f:
            cache[prompt_file] = f.read()
    logger.info(f"Cached {len(cache)} prompt file(s)")
    return cache


def build_run_context(settings: RunSettings, resume_mode: bool) -> RunContext:
    """RunContext with format instructions computed once per format."""
    logger.info(f"Formats to process: {', '.join(settings.formats)}")
    logger.info("Pre-computing format instructions...")
    instructions = {fmt: get_format_instruction(fmt, settings.format_hardness) for fmt in settings.formats}
    logger.info(f"Cached {len(instructions)} format instruction(s)")
    return RunContext(iterations=settings.iterations, format_hardness=settings.format_hardness,
                      batch_file=settings.batch_file, resume_mode=resume_mode, format_instructions=instructions)


# ---------------------------------------------------------------------------
# Running the batch: model -> experiment -> temperature -> prompt file -> format
# ---------------------------------------------------------------------------

@dataclass
class Batch:
    """Everything the nested run loops share."""
    settings: RunSettings
    run: RunContext
    prompt_texts: Dict[str, str]                    # prompt file -> text
    timed_out_models: set = field(default_factory=set)


@dataclass
class ModelRun:
    """One model's identity and capabilities for this batch."""
    index: int
    shortcut: str
    actual_model: str
    provider: Any
    supports_temp: bool
    temperatures: List[Optional[str]]


@dataclass
class ComboResult:
    """Files produced for one (temperature, prompt file) across all formats."""
    temperature: Optional[str]
    prompt_file: str
    processed_files: List[Tuple[str, bool]] = field(default_factory=list)
    first_timestamp: Optional[str] = None
    timed_out: bool = False


def parse_temperature_or_exit(temperature: Optional[str]) -> Tuple[Optional[float], Optional[str]]:
    """(float value, filename component) for a temperature; 'default' means none applies."""
    if temperature == 'default':
        logger.info("Temperature: default (model does not support temperature parameter)")
        return None, None
    try:
        temp_float, temp_component = parse_temperature(temperature)
    except ValueError as e:
        report(str(e), logging.ERROR, err=True)
        sys.exit(1)
    logger.info(f"Temperature: {temp_float if temp_float is not None else 'default'}")
    return temp_float, temp_component


def prepare_model(index: int, shortcut: str, actual_model: str, batch: Batch) -> ModelRun:
    """Create the model's provider once and pick its temperatures."""
    s = batch.settings
    logger.info(f"Creating provider for {actual_model}...")
    provider = get_provider(actual_model)
    logger.info(f"Provider created for {actual_model}")

    supports_temp = model_supports_temperature(actual_model)
    temps_list = list(s.temperatures) if s.temperatures else [None]
    if supports_temp:
        return ModelRun(index, shortcut, actual_model, provider, True, temps_list)

    # Models that don't support temperature only run once (use default temperature)
    click.echo(f"Note: {actual_model} does not support temperature. Running once with default settings.")
    n_exp, n_prompts = len(s.experiments), len(s.prompts)
    logger.info(f"{actual_model} does not support temperature - will process {n_exp} experiment(s) x {n_prompts} prompt(s)"
                f" = {n_exp * n_prompts} combinations instead of {n_exp * n_prompts * len(temps_list)}")
    return ModelRun(index, shortcut, actual_model, provider, False, ['default'])


def report_model_timeout(model: str) -> None:
    report(f"TIMEOUT: {model} exceeded {get_model_timeout(model)}s (all retries exhausted)"
           f" - skipping remaining formats and experiments for this model", logging.ERROR, err=True)


@dataclass
class Slot:
    """One (model, experiment, temperature) position in the batch loops."""
    mr: ModelRun
    exp_idx: int
    exp: str
    temp_idx: int
    temperature: Optional[str]
    temp_component: Optional[str]


def run_prompt_file(slot: Slot, prompt_file_idx: int, prompt_file: str, batch: Batch) -> ComboResult:
    """Run every format for one prompt file at one temperature."""
    s, mr = batch.settings, slot.mr
    logger.info(f"\n--- Processing: Model {mr.index}/{len(s.models)}: {mr.shortcut}, "
                f"Experiment {slot.exp_idx}/{len(s.experiments)}: {slot.exp}, "
                f"Temp {slot.temp_idx}/{len(mr.temperatures)}: {slot.temperature}, "
                f"Prompt {prompt_file_idx}/{len(s.prompts)}: {prompt_file} ---")
    master_prompt = batch.prompt_texts[prompt_file]
    logger.debug(f"Using cached prompt, length: {len(master_prompt)} characters")

    combo = ComboResult(slot.temperature, prompt_file)
    for fmt in s.formats:
        job = FormatJob(
            key=OutputKey(mr.actual_model, slot.exp, Path(prompt_file).stem, fmt, hardness_code_for(s.format_hardness)),
            master_prompt=master_prompt,
            temp_tag=temperature_tag(mr.supports_temp, slot.temp_component),
            provider=mr.provider,
            prompt_file_idx=prompt_file_idx,
            total_prompt_files=len(s.prompts),
        )
        result = process_format(job, batch.run)
        if result.timed_out:
            report_model_timeout(mr.actual_model)
            combo.timed_out = True
            return combo
        combo.processed_files.extend(result.processed_files)
        if combo.first_timestamp is None:
            combo.first_timestamp = result.timestamp
    return combo


def run_temperature(mr: ModelRun, exp_ref: Tuple[int, str], temp_idx: int, batch: Batch) -> ComboResult:
    """Run every prompt file at one temperature. Returns the LAST prompt file's result
    (which is what the experiment log records), or the timed-out one."""
    temperature = mr.temperatures[temp_idx - 1]
    _, temp_component = parse_temperature_or_exit(temperature)
    logger.info(f"Model supports temperature: {mr.supports_temp}")
    slot = Slot(mr, exp_ref[0], exp_ref[1], temp_idx, temperature, temp_component)
    combo = None
    for prompt_file_idx, prompt_file in enumerate(batch.settings.prompts, 1):
        combo = run_prompt_file(slot, prompt_file_idx, prompt_file, batch)
        if combo.timed_out:
            break
    return combo


def write_experiment_log(exp: str, model: str, combo: ComboResult, batch: Batch) -> None:
    """Write results/<timestamp>-<experiment>.log summarizing the files of `combo`.

    Known limitation (kept for now): only the last temperature/prompt combination
    of the experiment is described.
    """
    log_path = Path("results") / f"{combo.first_timestamp}-{exp}.log"
    files_with_translations = [name for name, has_non_ascii in combo.processed_files if has_non_ascii]
    lines = [
        "Experiment Log", "==============", "",
        f"Timestamp: {combo.first_timestamp}",
        f"Experiment: {exp}",
        f"Model: {model}",
        f"Prompt: {combo.prompt_file}",
        f"Format(s): {', '.join(batch.settings.formats)}",
        f"Temperature: {combo.temperature if combo.temperature else 'default'}",
        f"Iterations: {batch.settings.iterations}", "",
    ]
    if files_with_translations:
        lines += ["Files Requiring UTF-8 Encoding (Non-ASCII Characters):",
                  "-----------------------------------------------------"]
        lines += [f"  - {name}" for name in files_with_translations]
    else:
        lines.append("No files required UTF-8 encoding (all outputs contained only ASCII characters).")
    lines += ["", f"Total Files Generated: {len(combo.processed_files)}",
              f"Files with Non-ASCII Characters: {len(files_with_translations)}"]

    logger.debug(f"Writing experiment log to {log_path}")
    with open(log_path, 'w', encoding='utf-8') as f:
        f.write("\n".join(lines) + "\n")
    click.echo(f"Experiment log saved: {log_path}")
    logger.info(f"Completed: {exp} ({model}). Generated {len(combo.processed_files)} files.")


def run_experiment(mr: ModelRun, exp_ref: Tuple[int, str], batch: Batch) -> bool:
    """Run all temperatures for one experiment, then write its log. Returns True on model timeout."""
    combo = None
    for temp_idx in range(1, len(mr.temperatures) + 1):
        combo = run_temperature(mr, exp_ref, temp_idx, batch)
        if combo.timed_out:
            return True
    if combo.first_timestamp:
        write_experiment_log(exp_ref[1], mr.actual_model, combo, batch)
    return False


def run_model(index: int, shortcut: str, batch: Batch) -> None:
    """Run every experiment for one model; record the model if it times out."""
    actual_model = resolve_model_name(shortcut)
    logger.info(f"Resolved model shortcut '{shortcut}' to '{actual_model}' ({index}/{len(batch.settings.models)})")
    if actual_model in batch.timed_out_models:
        report(f"SKIPPING {actual_model} - previously timed out (all retries exhausted)", logging.WARNING, err=True)
        return
    mr = prepare_model(index, shortcut, actual_model, batch)
    for exp_ref in enumerate(batch.settings.experiments, 1):
        if run_experiment(mr, exp_ref, batch):
            batch.timed_out_models.add(mr.actual_model)
            return


def print_final_summary(timed_out_models: set) -> None:
    click.echo("\n" + "=" * 80)
    logger.info("=" * 80)
    if timed_out_models:
        summary = ("\n!!! EXPERIMENT COMPLETED WITH TIMEOUTS !!!\n\n"
                   "Models that timed out (all retries exhausted) and were skipped:\n")
        summary += "".join(f"  - {m}\n" for m in sorted(timed_out_models))
        summary += "\nThese models were not processed for remaining experiments."
        report(summary, logging.ERROR, err=True)
    else:
        logger.info("EXPERIMENT BATCH COMPLETED SUCCESSFULLY")
        click.echo("EXPERIMENT BATCH COMPLETED SUCCESSFULLY")
    click.echo("=" * 80)
    logger.info("=" * 80)


def run_batch(settings: RunSettings, resume_mode: bool) -> None:
    """Run every model, save the settings for next time, and print the summary."""
    prompt_texts = load_prompt_files(settings.prompts)
    batch = Batch(settings, build_run_context(settings, resume_mode), prompt_texts)
    logger.info("Pre-computing model temperature support...")
    for index, shortcut in enumerate(settings.models, 1):
        run_model(index, shortcut, batch)
    save_run_config(settings)
    print_final_summary(batch.timed_out_models)


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

@click.command()
@click.option('-m', '--model', 'models', multiple=True, help=get_model_help())
@click.option('-f', '--format', 'formats', multiple=True, type=click.Choice(VALID_FORMATS + ['all']),
              help='Output format, or "all" for every format (can specify multiple times)')
@click.option('-p', '--prompt', 'prompts', multiple=True, type=click.Path(exists=True),
              help='Path to file containing prompt (can specify multiple times)')
@click.option('-e', '--experiment', 'experiments', multiple=True, help='Experiment name (can specify multiple times)')
@click.option('-i', '--iterations', type=click.IntRange(1, 99),
              help='Number of iterations (1-99, default 1)')
@click.option('-t', '--temperature', 'temperatures', multiple=True, type=str, default=None,
              help='Temperature parameter (can specify multiple times)')
@click.option('-b', '--batch-file', type=click.Path(exists=True),
              help='Optional file with multiple prompts (one per line)')
@click.option('--debug', is_flag=True, default=False,
              help='Enable debug logging to stdout and file')
@click.option('--restart', is_flag=True, default=False,
              help='Force restart: regenerate all iterations even if some exist')
@click.option('--format-hardness', 'format_hardness',
              type=click.Choice(['soft', 'hard']),
              default=None,
              help='Format prompt hardness: soft (brief) or hard (detailed)')
@click.option('-y', '--yes', 'assume_yes', is_flag=True, default=False,
              help='Non-interactive: auto-answer yes to confirmations (continue despite '
                   'unavailable models, resume incomplete runs) and use default temperature '
                   'if none given. Used by experiment_server.py.')
@click.option('--start-ollama/--no-start-ollama', 'start_ollama', default=True,
              help='If an Ollama model is selected and Ollama is not running, start "ollama serve" '
                   'in the background (default: start). It is left running afterwards.')
def main(**options):
    """
    Generate LLM outputs with specified format(s), model(s), prompt(s), experiment(s), and temperature(s).
    Logs experiment details and any encoding translations required.
    """
    settings = RunSettings(**options)
    previous_config = load_run_config()
    if previous_config and nothing_specified(settings):
        show_previous_config(previous_config)
    fill_missing_settings(settings, previous_config)

    configure_logging(settings.debug)
    log_batch_start(settings)
    validate_models_or_exit(settings.models)
    resume_mode = decide_resume_mode(settings)

    try:
        run_batch(settings, resume_mode)
    except KeyboardInterrupt:
        logger.warning("Experiment interrupted by user")
        click.echo(format_error("experiment", "Experiment cancelled by user"), err=True)
        sys.exit(1)
    except Exception as e:
        logger.error(f"Unexpected error during experiment: {type(e).__name__}: {e}", exc_info=True)
        click.echo(format_error("experiment", f"{type(e).__name__}: {e}"), err=True)
        sys.exit(1)


if __name__ == '__main__':
    main()
