#!/usr/bin/env python3

import click
import os
import logging
import sys
import time
from datetime import datetime
from pathlib import Path
from dataclasses import dataclass, field
from typing import Any, Callable, List, Dict, Optional, Tuple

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
    """The experiment parameters saved to .experiment_last_run.json for the next run."""
    models: Tuple[str, ...]
    formats: List[str]
    prompts: Tuple[str, ...]
    experiments: Tuple[str, ...]
    iterations: int
    temperatures: Tuple[str, ...]
    batch_file: Optional[str]
    debug: bool
    format_hardness: str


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


def _handle_timeout(model: str, prompt_idx: int, iteration: int, attempt: int) -> None:
    """Report a timed-out attempt and, if retries remain, reinitialize the model."""
    total_attempts = MAX_GENERATION_RETRIES + 1
    timeout_secs = get_model_timeout(model)
    report(f"TIMEOUT: {model} exceeded {timeout_secs}s on prompt {prompt_idx},"
           f" iteration {iteration}, attempt {attempt}/{total_attempts}", logging.ERROR, err=True)
    if attempt <= MAX_GENERATION_RETRIES:
        report(f"Reinitializing {model} before retry {attempt + 1}/{total_attempts}...", logging.WARNING)
        reinitialize_ollama_model(model)


def generate_with_retries(job: FormatJob, prompt: str, prompt_idx: int, iteration: int) -> Generation:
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
            _handle_timeout(model, prompt_idx, iteration, attempt)
        except Exception as e:
            result.failed = True
            report(f"Error processing prompt {prompt_idx}, iteration {iteration}: {type(e).__name__}: {e}",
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


def run_iteration(job: FormatJob, prompt: str, prompt_idx: int, iteration: int, timestamp: str) -> Generation:
    """Generate one output and save it. Returns the Generation (saved_file set if written)."""
    generation = generate_with_retries(job, prompt, prompt_idx, iteration)
    if generation.retries_exhausted or generation.failed:
        return generation  # nothing to save
    logger.debug(f"Generated output, length: {len(generation.output)} characters")
    generation.saved_file = save_output(generate_filename(timestamp, job.key, job.temp_tag, iteration), generation)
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
            generation = run_iteration(job, prompt, prompt_idx, iteration, timestamp)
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


@click.command()
@click.option('-m', '--model', multiple=True, help=get_model_help())
@click.option('-f', '--format', 'format_type', multiple=True, type=click.Choice(VALID_FORMATS + ['all']),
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
def main(model, format_type, prompts, experiments, iterations, temperatures, batch_file, debug, restart, format_hardness, assume_yes, start_ollama):
    """
    Generate LLM outputs with specified format(s), model(s), prompt(s), experiment(s), and temperature(s).
    Logs experiment details and any encoding translations required.
    """
    available = get_available_models()
    all_shortcuts = []
    for provider, models_dict in available.items():
        all_shortcuts.extend(models_dict.keys())

    # Check for previous run configuration
    previous_config = load_run_config()

    if previous_config and not model and not format_type and not prompts and not experiments:
        # Display previous run configuration for reference
        click.echo("\n" + "=" * 70)
        click.echo("PREVIOUS EXPERIMENT CONFIGURATION (available as Option 0)")
        click.echo("=" * 70 + "\n")

        timestamp = previous_config.get("timestamp", "unknown")
        click.echo(f"Last run: {timestamp}\n")

        click.echo("Configuration:")
        click.echo(f"  Models:       {', '.join(previous_config.get('model', []))}")
        # Handle both old-style (string) and new-style (list) format_type
        fmt_config = previous_config.get('format_type', [])
        fmt_display = fmt_config if isinstance(fmt_config, str) else ', '.join(fmt_config)
        click.echo(f"  Formats:      {fmt_display}")
        click.echo(f"  Prompts:      {', '.join(previous_config.get('prompts', []))}")
        click.echo(f"  Experiments:  {', '.join(previous_config.get('experiments', []))}")
        click.echo(f"  Iterations:   {previous_config.get('iterations', 'not set')}")
        click.echo(f"  Temperatures: {', '.join(previous_config.get('temperatures', [])) if previous_config.get('temperatures') else 'default'}")
        click.echo(f"  Format Hardness: {previous_config.get('format_hardness', 'not set')}")
        if previous_config.get('batch_file'):
            click.echo(f"  Batch file:   {previous_config.get('batch_file')}")
        click.echo()

    # Prompt for missing required parameters
    if not model:
        click.echo(f"Available models: {', '.join(sorted(all_shortcuts))}")
        previous_models = tuple(previous_config.get('model', [])) if previous_config else None
        model = prompt_for_multiple("Enter model", validate_fn=validate_model, previous_value=previous_models)
        if not model:
            click.echo(format_error("experiment", "At least one model is required"), err=True)
            sys.exit(1)

    # Test model access times AFTER models have been selected
    click.echo("\n" + "=" * 70)
    click.echo("SANITY CHECK: Testing selected model access times")
    click.echo("=" * 70 + "\n")

    start_ollama_if_needed(list(model), allowed=start_ollama)
    access_times = check_model_access_times(list(model))

    # Present results and ask for confirmation only if there are problems
    problem_models = [m for m, t in access_times.items() if t is None]
    if problem_models:
        if not present_model_access_report(access_times, assume_yes=assume_yes):
            click.echo(format_error("experiment", "Experiment cancelled by user"), err=True)
            sys.exit(0)
    else:
        # All selected models are available, show brief status
        click.echo("All selected models are available.\n")

    click.echo()

    if not format_type:
        # Handle both old-style (string) and new-style (list) format_type in config
        previous_formats = None
        if previous_config:
            fmt_config = previous_config.get('format_type', [])
            if isinstance(fmt_config, str):
                # Old style: single string
                previous_formats = (fmt_config,) if fmt_config else None
            else:
                # New style: list
                previous_formats = tuple(fmt_config) if fmt_config else None
        format_type = prompt_for_format(previous_value=previous_formats)

    # From here on, format_type is always a list of concrete formats ('all' expanded)
    format_type = normalize_formats(format_type)

    if not format_hardness:
        previous_hardness = previous_config.get('format_hardness') if previous_config else None
        format_hardness = click.prompt(
            "Enter format hardness",
            type=click.Choice(['soft', 'hard']),
            default=previous_hardness or 'soft',
            show_default=True
        )

    if not prompts:
        previous_prompts = tuple(previous_config.get('prompts', [])) if previous_config else None
        prompts = prompt_for_multiple("Enter prompt file path", is_path=True, previous_value=previous_prompts)
        if not prompts:
            click.echo(format_error("experiment", "At least one prompt file is required"), err=True)
            sys.exit(1)

    if not experiments:
        previous_experiments = tuple(previous_config.get('experiments', [])) if previous_config else None
        experiments = prompt_for_multiple("Enter experiment name", previous_value=previous_experiments)
        if not experiments:
            click.echo(format_error("experiment", "At least one experiment name is required"), err=True)
            sys.exit(1)

    if iterations is None:
        previous_iterations = previous_config.get('iterations', 1) if previous_config else 1
        iterations = click.prompt("Enter number of iterations (1-99)", type=click.IntRange(1, 99), default=previous_iterations)

    if not temperatures and assume_yes:
        click.echo("No temperature given; using model default temperature [--yes]")
    elif not temperatures:
        click.echo("Enter temperature values (2-digit format like 08 for 0.8, or leave blank for default)")
        previous_temps = tuple(previous_config.get('temperatures', [])) if previous_config else None
        temperatures = prompt_for_multiple("Enter temperature", previous_value=previous_temps)

    # Configure logging based on debug flag
    log_level = logging.DEBUG if debug else logging.WARNING
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(sys.stderr),
            logging.FileHandler('experiment_run.log', mode='a')
        ],
        force=True
    )

    logger.info("=" * 80)
    logger.info(f"EXPERIMENT BATCH START")
    logger.info(f"Models: {', '.join(model)}")
    logger.info(f"Experiments: {', '.join(experiments)}")
    logger.info(f"Prompts: {', '.join(prompts)}")
    logger.info(f"Temperatures: {', '.join(temperatures) if temperatures else 'default'}")
    logger.info(f"Formats: {', '.join(format_type) if format_type else 'all'}, Iterations: {iterations}")
    logger.info(f"Debug mode: {debug}")
    logger.info("=" * 80)

    # Default to [None] if no temperatures specified
    temps_list = list(temperatures) if temperatures else [None]

    # Validate all models
    for m in model:
        is_valid, error_msg = validate_model(m)
        if not is_valid:
            click.echo(format_error("experiment", error_msg), err=True)
            sys.exit(1)

    # Detect incomplete experiments and ask about resuming
    resume_mode = True  # Default to resuming
    if not restart:
        # Check if any experiments are incomplete
        logger.info("Checking for incomplete experiments...")
        incomplete_combos = []
        for m in model:
            actual_model = resolve_model_name(m)
            for exp in experiments:
                for prompt_file in prompts:
                    prompt_name = Path(prompt_file).stem
                    for fmt in format_type:
                        key = OutputKey(actual_model, exp, prompt_name, fmt, hardness_code_for(format_hardness))
                        completed = find_completed_iterations(key)
                        if completed and max(completed.keys()) < iterations:
                            incomplete_combos.append(
                                (m, exp, prompt_file, fmt, max(completed.keys()))
                            )

        if incomplete_combos and not restart:
            click.echo(f"\nFound {len(set((c[0], c[1], c[2]) for c in incomplete_combos))} incomplete experiment combination(s)")
            for combo in incomplete_combos[:3]:
                m, exp, prompt_file, fmt, max_iter = combo
                click.echo(f"  {m} / {exp} / {Path(prompt_file).stem} / {fmt}: up to iteration {max_iter}")
            if len(incomplete_combos) > 3:
                click.echo(f"  ... and {len(incomplete_combos) - 3} more")
            click.echo()

            if not confirm_or_assume("Resume from where you left off?", assume_yes):
                resume_mode = False
                click.echo("Restarting from iteration 1 (may overwrite existing files)\n")
            else:
                click.echo("Resuming incomplete experiments\n")
                logger.info("Resume mode enabled: will skip completed iterations")
    else:
        resume_mode = False
        logger.info("--restart flag set: regenerating all iterations")

    # Track models that timed out and should be skipped
    timed_out_models = set()

    try:
        # Optimization 1: Cache prompt files (read once, reuse across all iterations)
        logger.info("Pre-loading prompts into cache...")
        prompts_cache = {}
        for prompt_file in prompts:
            with open(prompt_file, 'r') as f:
                prompts_cache[prompt_file] = f.read()
        logger.info(f"Cached {len(prompts_cache)} prompt file(s)")

        # Optimization 2: Cache format instructions (compute once)
        # format_type was already normalized to a list of concrete formats
        formats_to_process = format_type
        logger.info(f"Formats to process: {', '.join(formats_to_process)}")

        logger.info("Pre-computing format instructions...")
        format_instructions_cache = {}
        for fmt in formats_to_process:
            format_instructions_cache[fmt] = get_format_instruction(fmt, format_hardness)
        logger.info(f"Cached {len(format_instructions_cache)} format instruction(s)")

        run_context = RunContext(iterations=iterations, format_hardness=format_hardness, batch_file=batch_file,
                                 resume_mode=resume_mode, format_instructions=format_instructions_cache)

        # Optimization 3: Cache model temperature support (check once per model)
        logger.info("Pre-computing model temperature support...")
        model_temp_support_cache = {}

        # Iterate through all combinations, creating provider once per model
        for model_idx, m in enumerate(model, 1):
            # Resolve model shortcut to actual model name (once per model)
            actual_model = resolve_model_name(m)
            logger.info(f"Resolved model shortcut '{m}' to '{actual_model}' ({model_idx}/{len(model)})")

            # Check if this model has already timed out
            if actual_model in timed_out_models:
                skip_msg = f"SKIPPING {actual_model} - previously timed out (all retries exhausted)"
                click.echo(format_error("experiment", skip_msg), err=True)
                logger.warning(skip_msg)
                continue

            # Create provider once per model for efficiency (especially for local models)
            logger.info(f"Creating provider for {actual_model}...")
            provider = get_provider(actual_model)
            logger.info(f"Provider created for {actual_model}")

            # Cache temperature support for this model (Optimization 3)
            model_temp_support_cache[actual_model] = model_supports_temperature(actual_model)

            # Determine which temperatures to use for this model
            supports_temp = model_temp_support_cache[actual_model]
            if supports_temp:
                temps_to_use = temps_list
            else:
                # Models that don't support temperature only run once (use default temperature)
                temps_to_use = ['default']
                click.echo(f"Note: {actual_model} does not support temperature. Running once with default settings.")
                logger.info(f"{actual_model} does not support temperature - will process {len(experiments)} experiment(s) x {len(prompts)} prompt(s) = {len(experiments) * len(prompts)} combinations instead of {len(experiments) * len(prompts) * len(temps_list)}")

            for exp_idx, exp in enumerate(experiments, 1):
                for temp_idx, temperature in enumerate(temps_to_use, 1):
                    # Parse temperature parameter (once per temperature)
                    try:
                        # Handle 'default' temperature for models that don't support temperature
                        if temperature == 'default':
                            temp_float, temp_component = None, None
                            logger.info(f"Temperature: default (model does not support temperature parameter)")
                        else:
                            temp_float, temp_component = parse_temperature(temperature)
                            logger.info(f"Temperature: {temp_float if temp_float is not None else 'default'}")
                    except ValueError as e:
                        err_msg = str(e)
                        click.echo(format_error("experiment", err_msg), err=True)
                        logger.error(err_msg)
                        sys.exit(1)

                    # Check if model supports temperature (use cached value - Optimization 3)
                    supports_temp = model_temp_support_cache[actual_model]
                    logger.info(f"Model supports temperature: {supports_temp}")

                    for prompt_file_idx, prompt_file in enumerate(prompts, 1):
                        logger.info(f"\n--- Processing: Model {model_idx}/{len(model)}: {m}, Experiment {exp_idx}/{len(experiments)}: {exp}, Temp {temp_idx}/{len(temps_to_use)}: {temperature}, Prompt {prompt_file_idx}/{len(prompts)}: {prompt_file} ---")

                        # Get master prompt from cache (Optimization 1 - already loaded upfront)
                        master_prompt = prompts_cache[prompt_file]
                        logger.debug(f"Using cached prompt, length: {len(master_prompt)} characters")

                        # Extract prompt filename without extension for output filenames
                        prompt_name = Path(prompt_file).stem

                        # Collect all processed files and their encoding info for this combination
                        all_processed_files = []
                        first_timestamp = None

                        # Process each format (pass format_instructions_cache for Optimization 2)
                        for fmt in formats_to_process:
                            job = FormatJob(
                                key=OutputKey(actual_model, exp, prompt_name, fmt, hardness_code_for(format_hardness)),
                                master_prompt=master_prompt,
                                temp_tag=temperature_tag(supports_temp, temp_component),
                                provider=provider,
                                prompt_file_idx=prompt_file_idx,
                                total_prompt_files=len(prompts),
                            )
                            result = process_format(job, run_context)

                            if result.timed_out:
                                timed_out_models.add(actual_model)
                                timeout_secs = get_model_timeout(actual_model)
                                timeout_msg = f"TIMEOUT: {actual_model} exceeded {timeout_secs}s (all retries exhausted) - skipping remaining formats and experiments for this model"
                                click.echo(format_error("experiment", timeout_msg), err=True)
                                logger.error(timeout_msg)
                                break  # Break out of format loop

                            all_processed_files.extend(result.processed_files)
                            if first_timestamp is None:
                                first_timestamp = result.timestamp

                        # If model timed out, break out of all remaining loops for this model
                        if actual_model in timed_out_models:
                            break

                    if actual_model in timed_out_models:
                        break

                if actual_model in timed_out_models:
                    break

                # Write experiment log using first format's timestamp (only if we have results)
                if first_timestamp:
                    log_filename = f"{first_timestamp}-{exp}.log"
                    log_path = Path("results") / log_filename

                    logger.debug(f"Writing experiment log to {log_path}")
                    with open(log_path, 'w', encoding='utf-8') as f:
                        f.write(f"Experiment Log\n")
                        f.write(f"==============\n\n")
                        f.write(f"Timestamp: {first_timestamp}\n")
                        f.write(f"Experiment: {exp}\n")
                        f.write(f"Model: {actual_model}\n")
                        f.write(f"Prompt: {prompt_file}\n")
                        f.write(f"Format(s): {', '.join(formats_to_process)}\n")
                        f.write(f"Temperature: {temperature if temperature else 'default'}\n")
                        f.write(f"Iterations: {iterations}\n\n")

                        files_with_translations = [filename for filename, has_non_ascii in all_processed_files if has_non_ascii]

                        if files_with_translations:
                            f.write(f"Files Requiring UTF-8 Encoding (Non-ASCII Characters):\n")
                            f.write(f"-----------------------------------------------------\n")
                            for filename in files_with_translations:
                                f.write(f"  - {filename}\n")
                        else:
                            f.write(f"No files required UTF-8 encoding (all outputs contained only ASCII characters).\n")

                        f.write(f"\nTotal Files Generated: {len(all_processed_files)}\n")
                        f.write(f"Files with Non-ASCII Characters: {len(files_with_translations)}\n")

                    click.echo(f"Experiment log saved: {log_path}")
                    logger.info(f"Completed: {exp} ({actual_model}). Generated {len(all_processed_files)} files.")

        # Save configuration for next run
        save_run_config(RunSettings(model, format_type, prompts, experiments, iterations, temperatures,
                                    batch_file, debug, format_hardness))

        # Display final summary including timeout information
        click.echo("\n" + "=" * 80)
        logger.info("=" * 80)

        if timed_out_models:
            timeout_summary = f"\n!!! EXPERIMENT COMPLETED WITH TIMEOUTS !!!\n\nModels that timed out (all retries exhausted) and were skipped:\n"
            for timed_out_model in sorted(timed_out_models):
                timeout_summary += f"  - {timed_out_model}\n"
            timeout_summary += "\nThese models were not processed for remaining experiments."
            click.echo(format_error("experiment", timeout_summary), err=True)
            logger.error(timeout_summary)
        else:
            logger.info("EXPERIMENT BATCH COMPLETED SUCCESSFULLY")
            click.echo("EXPERIMENT BATCH COMPLETED SUCCESSFULLY")

        click.echo("=" * 80)
        logger.info("=" * 80)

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
