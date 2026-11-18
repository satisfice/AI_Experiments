#!/usr/bin/env python3
"""Run prompts through LLMs in batch and save each response as an output file in results/.

Loops model -> experiment -> temperature -> prompt file -> format -> iteration.
Every model call (request, full reply, timing) is recorded in the MongoDB call log
(call_log.py); the run does not start without it. See README.md for the command-line
parameters. Interactive input lives in experiment_prompts.py; output naming, resume
scanning and saved run settings in experiment_files.py; the run manifest and progress
log (runs/) in run_manifest.py.
"""

import json
import logging
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import click

from call_log import TEST_ROUTINE, CallLogUnavailable, ensure_call_log
from config import (VALID_FORMATS, freeze_models_file, get_available_models, get_format_instruction, get_model_provider,
                    get_model_timeout, model_supports_temperature, parse_temperature,
                    resolve_model_name)
from model_checks import check_models_available
from run_conditions import ModelInRun, condition_lines, record_model_conditions
from providers import CallOptions, ModelNotFound, ModelResponse, generate, get_provider, reinitialize_ollama_model
from utils import format_error
from experiment_files import (RESULTS_DIR, OutputKey, RunSettings, find_completed_iterations, generate_filename,
                              get_first_iteration_timestamp, hardness_code_for, hardness_for_code, iter_series,
                              load_run_config, normalize_hardness,
                              mark_run_completed, normalize_formats, run_config_dict, save_run_config,
                              temperature_tag)
from run_manifest import RUNS_DIR, ProgressLog, build_items, item_id, new_run_id, write_manifest
from experiment_prompts import (ask_hardness, ask_iterations, ask_models, ask_temperatures, confirm_or_assume,
                                nothing_specified, previous_value,
                                prompt_for_format, prompt_for_multiple, require, show_previous_config,
                                validate_model)

logger = logging.getLogger("experiment")  # fixed name, shared by experiment_files / experiment_prompts

MAX_GENERATION_RETRIES = 3  # Number of retries after initial attempt on timeout

@dataclass
class FormatJob:
    """One unit of work for process_format: all iterations of one OutputKey at one temperature."""
    key: OutputKey
    master_prompt: str
    temp_tag: str                # filename temperature component, e.g. 't08' or 'txx'
    temperature: Optional[float] = None      # value sent to the model; None = model default
    provider: Any = None         # provider callable from providers.get_provider
    prompt_file_idx: Optional[int] = None    # position of this prompt file on the command line
    total_prompt_files: Optional[int] = None


@dataclass
class RunContext:
    """Run-wide settings that every FormatJob shares."""
    iterations: int
    resume_mode: bool = False
    format_instructions: Dict[Tuple[str, str], str] = field(default_factory=dict)  # cache: (format, hardness) -> instruction
    progress: Optional[ProgressLog] = None  # runs/<run id>.progress.log; None when not recording
    run_id: Optional[str] = None            # manifest run id; testRunId in the call log
    target: Path = RESULTS_DIR              # folder for output files and run logs (--target)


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
    skip_reason: Optional[str] = None        # set when the model is to be skipped for the rest of the run


@dataclass
class Generation:
    """Outcome of one generate_with_retries call (one trial). Usage, timing and the full
    reply of every attempt are in the call log, not here."""
    output: Optional[str] = None
    response_complete: bool = True
    incomplete_reason: Optional[str] = None
    failed: bool = False       # a non-timeout error occurred (not retried)
    timed_out: bool = False    # at least one attempt timed out
    saved_file: Optional[Tuple[str, bool]] = None  # (filename, has_non_ascii) once written
    model_missing: Optional[str] = None  # the provider's 404 message: the model does not exist

    @property
    def skip_reason(self) -> Optional[str]:
        """Why the model should be skipped for the rest of the run, or None: the provider says
        it does not exist (404), or it timed out on every attempt without producing output."""
        if self.model_missing:
            return f"model not found ({self.model_missing})"
        if self.timed_out and self.output is None:
            return f"timed out on all {MAX_GENERATION_RETRIES + 1} attempts"
        return None


def resolve_resume_state(job: FormatJob, run: RunContext) -> Tuple[Dict[int, tuple], str]:
    """Return (completed_iterations, timestamp) for a job.

    In resume mode, existing files for this key and temperature count as completed,
    and their first timestamp is reused so the set keeps one timestamp. Otherwise
    (or if nothing exists yet) a new timestamp is taken.
    """
    if run.resume_mode:
        completed = find_completed_iterations(job.key, temp_filter=job.temp_tag, results_dir=run.target)
        if completed:
            return completed, completed[min(completed.keys())][1]
    return {}, get_first_iteration_timestamp()


def format_instruction_for(format_type: str, hardness: str, run: RunContext) -> str:
    """Format instruction text appended to every prompt (from the run cache if present)."""
    if (format_type, hardness) in run.format_instructions:
        return run.format_instructions[(format_type, hardness)]
    return get_format_instruction(format_type, hardness)


def build_prompt(job: FormatJob, run: RunContext) -> str:
    """The prompt to send: the prompt file's text plus the format instruction for the
    job's format and hardness."""
    format_instruction = format_instruction_for(job.key.format_type, hardness_for_code(job.key.hardness_code), run)
    logger.debug(f"Format instruction: {format_instruction}")
    return job.master_prompt + "\n\n" + format_instruction


def progress_label(job: FormatJob) -> str:
    """Describe which prompt file is being processed, e.g. 'prompt file 1/2'."""
    if job.prompt_file_idx is None or job.total_prompt_files is None:
        return "prompt"
    return f"prompt file {job.prompt_file_idx}/{job.total_prompt_files}"


def report(message: str, level: int = logging.INFO, err: bool = False, exc_info: bool = False) -> None:
    """Echo a message to the console (as a formatted error if err) and log it."""
    click.echo(format_error("experiment", message) if err else message, err=err)
    logger.log(level, message, exc_info=exc_info)


def _handle_timeout(job: FormatJob, iteration: int, attempt: int) -> None:
    """Report a timed-out attempt and, if retries remain, reinitialize the model. Only a local
    (Ollama) model is unloaded; for a cloud model there is nothing to unload."""
    model = job.key.model
    total_attempts = MAX_GENERATION_RETRIES + 1
    timeout_secs = get_model_timeout(model)
    report(f"TIMEOUT: {model} exceeded {timeout_secs}s on {progress_label(job)},"
           f" iteration {iteration}, attempt {attempt}/{total_attempts}", logging.ERROR, err=True)
    if attempt > MAX_GENERATION_RETRIES:
        return
    if get_model_provider(model) == "ollama":
        report(f"Reinitializing {model} before retry {attempt + 1}/{total_attempts}...", logging.WARNING)
        reinitialize_ollama_model(model)
    else:
        report(f"Retrying {model} ({attempt + 1}/{total_attempts})...", logging.WARNING)


@dataclass
class PreparedJob:
    """A FormatJob ready to run: its full prompt and the timestamp its output files share."""
    job: FormatJob
    run: RunContext
    prompt: str
    timestamp: str


@dataclass
class TrialCall:
    """Everything needed to call the model for one trial: the job, the prompt, and the
    call-log metadata naming the trial (see trial_log_meta)."""
    job: FormatJob
    prompt: str
    log_meta: dict

    @property
    def iteration(self) -> int:
        return self.log_meta["iteration"]


def trial_log_meta(prepared: PreparedJob, filename: str, iteration: int) -> dict:
    """Call-log metadata identifying the trial a call belongs to. outputFile (the output
    file's stem) is how summarize.py finds a trial's calls; testRunId is the run manifest id."""
    key = prepared.job.key
    return {"testRoutine": TEST_ROUTINE, "purpose": "trial", "testRunId": prepared.run.run_id,
            "testId": item_id(key, prepared.job.temp_tag, iteration), "outputFile": Path(filename).stem,
            "experiment": key.experiment, "prompt": key.prompt_name, "format": key.format_type,
            "formatHardness": hardness_for_code(key.hardness_code), "iteration": iteration}


def call_model(call: TrialCall, attempt: int) -> ModelResponse:
    """Make one model call (one attempt); the call log records it. Exceptions propagate."""
    job = call.job
    return generate(job.key.model, call.prompt, provider=job.provider,
                    options=CallOptions(temperature=job.temperature, log_meta={**call.log_meta, "attempt": attempt}))


def generate_with_retries(call: TrialCall) -> Generation:
    """Call the model, retrying (after reinitializing) on timeouts only. Each attempt is
    recorded in the call log with its attempt number.

    Ctrl-C exits the program. CallLogUnavailable propagates (the run must stop). Any other
    error ends this iteration without retry.
    """
    result = Generation()
    run_attempts(call, result)
    return result


def run_attempts(call: TrialCall, result: Generation) -> None:
    """The retry loop of generate_with_retries; fills in result."""
    job, iteration = call.job, call.iteration
    for attempt in range(1, MAX_GENERATION_RETRIES + 2):
        try:
            logger.debug(f"Calling generate() for {job.key.model} (attempt {attempt}/{MAX_GENERATION_RETRIES + 1})")
            response = call_model(call, attempt)
            result.output, result.response_complete, result.incomplete_reason = (
                response.text, response.complete, response.incomplete_reason)
            result.failed = result.timed_out = False
            return
        except KeyboardInterrupt:
            logger.warning("Processing interrupted by user")
            click.echo(format_error("experiment", "Processing cancelled by user"), err=True)
            sys.exit(1)
        except CallLogUnavailable:
            raise
        except TimeoutError:
            result.timed_out = True
            _handle_timeout(job, iteration, attempt)
        except ModelNotFound as e:
            result.model_missing = str(e)
            report(f"MODEL NOT FOUND: {e}", logging.ERROR, err=True)
            return
        except Exception as e:
            result.failed = True
            report(f"Error processing {progress_label(job)}, iteration {iteration}: {type(e).__name__}: {e}",
                   logging.ERROR, err=True, exc_info=True)
            return


def save_output(filename: str, generation: Generation, target: Path) -> Optional[Tuple[str, bool]]:
    """Write one output file to the target folder (the response text; everything else about the
    call is in the call log).

    Returns (filename, has_non_ascii), or None if the file already exists (never overwritten).
    """
    output_path = target / filename
    if output_path.exists():
        report(f"File already exists: {output_path}", logging.ERROR, err=True)
        return None

    logger.debug(f"Writing output to {output_path}")
    with open(output_path, 'w', encoding='utf-8') as f:  # UTF-8 handles any Unicode characters
        f.write(generation.output)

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


def run_iteration(prepared: PreparedJob, iteration: int) -> Generation:
    """Generate one output and save it. Returns the Generation (saved_file set if written).
    The output filename is fixed before the call so the call-log records can name it."""
    job = prepared.job
    filename = generate_filename(prepared.timestamp, job.key, job.temp_tag, iteration)
    generation = generate_with_retries(TrialCall(job, prepared.prompt, trial_log_meta(prepared, filename, iteration)))
    if generation.skip_reason or generation.failed:
        return generation  # nothing to save
    logger.debug(f"Generated output, length: {len(generation.output)} characters")
    generation.saved_file = save_output(filename, generation, prepared.run.target)
    return generation


def record_progress(progress: Optional[ProgressLog], job: FormatJob, iteration: int, generation: Generation) -> None:
    """Append this output's outcome to the run's progress log (runs/<run id>.progress.log)."""
    if progress is None:
        return
    item = item_id(job.key, job.temp_tag, iteration)
    if generation.saved_file:
        reason = None if generation.response_complete else (generation.incomplete_reason or "unknown")
        progress.item_saved(item, generation.saved_file[0], reason)
    elif generation.skip_reason:
        progress.item_failed(item, f"{generation.skip_reason}; model skipped")
    elif generation.failed:
        progress.item_failed(item, "generation error (details in experiment_run.log)")
    else:
        progress.item_failed(item, "not saved: output file already exists")


def process_format(job: FormatJob, run: RunContext) -> FormatResult:
    """
    Process a single format: append the format instruction and generate run.iterations
    output files, skipping iterations already completed when resuming.

    Stops early, with skip_reason set, if the model is to be skipped (see Generation.skip_reason).
    If job.provider is set, it is used for all generations.
    """
    format_type, iterations = job.key.format_type, run.iterations
    logger.info(f"Starting format processing - Format: {format_type}, Model: {job.key.model}, Iterations: {iterations}")

    completed, timestamp = resolve_resume_state(job, run)
    pending = pending_iterations(completed, iterations)
    if not pending:
        return FormatResult([], timestamp)

    prepared = PreparedJob(job, run, build_prompt(job, run), timestamp)
    result = FormatResult([], timestamp)
    for iteration in pending:
        report(f"Processing {progress_label(job)}, iteration {iteration}/{iterations}, format {format_type}...")
        generation = run_iteration(prepared, iteration)
        record_progress(run.progress, job, iteration, generation)
        if generation.skip_reason:
            result.skip_reason = generation.skip_reason
            return result
        if generation.saved_file:
            result.processed_files.append(generation.saved_file)

    logger.info(f"Format {format_type} processing complete. Processed {len(result.processed_files)} files.")
    return result


# ---------------------------------------------------------------------------
# Gathering parameters (command line first, interactive prompts for the rest)
# ---------------------------------------------------------------------------

def fill_missing_settings(settings: RunSettings, previous_config: Optional[dict]) -> None:
    """Prompt for every parameter not given on the command line (in a fixed order)."""
    fill_models_and_formats(settings, previous_config)
    fill_run_parameters(settings, previous_config)


def fill_models_and_formats(settings: RunSettings, previous_config: Optional[dict]) -> None:
    """Models (then the availability check), formats and format hardness."""
    if not settings.models:
        settings.models = ask_models(previous_config)
    check_models_available(list(settings.models), settings.start_ollama, settings.assume_yes)

    if not settings.formats:
        settings.formats = prompt_for_format(previous_value=previous_value(previous_config, 'format_type'))
    settings.formats = normalize_formats(settings.formats)  # always a list of concrete formats from here on

    if not settings.format_hardness:
        settings.format_hardness = ask_hardness(previous_config)
    settings.format_hardness = tuple(normalize_hardness(settings.format_hardness))  # soft before hard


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
    logger.info(f"Format hardness: {', '.join(settings.format_hardness)}")
    logger.info(f"Debug mode: {settings.debug}")
    logger.info("=" * 80)


def validate_models_or_exit(models: tuple) -> None:
    for m in models:
        is_valid, error_msg = validate_model(m)
        if not is_valid:
            click.echo(format_error("experiment", error_msg), err=True)
            sys.exit(1)


def find_incomplete_combos(settings: RunSettings) -> List[tuple]:
    """(model, experiment, prompt_file, format, temp_tag, max_iteration) for every partly-done
    series, checked separately for each temperature this run will use."""
    incomplete = []
    for series in iter_series(run_config_dict(settings)):
        completed = find_completed_iterations(series.key, temp_filter=series.temp_tag, results_dir=settings.target)
        if completed and max(completed.keys()) < settings.iterations:
            incomplete.append((series.model, series.key.experiment, series.prompt_file, series.key.format_type,
                               series.temp_tag, max(completed.keys())))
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
    for m, exp, prompt_file, fmt, tag, max_iter in incomplete[:3]:
        click.echo(f"  {m} / {exp} / {Path(prompt_file).stem} / {fmt} / {tag}: up to iteration {max_iter}")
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
        with open(prompt_file, 'r', encoding='utf-8') as f:  # not the Windows default, cp1252
            cache[prompt_file] = f.read()
    logger.info(f"Cached {len(cache)} prompt file(s)")
    return cache


def build_run_context(settings: RunSettings, resume_mode: bool, progress: Optional[ProgressLog] = None,
                      run_id: Optional[str] = None) -> RunContext:
    """RunContext with format instructions computed once per (format, hardness)."""
    logger.info(f"Formats to process: {', '.join(settings.formats)}")
    logger.info("Pre-computing format instructions...")
    instructions = {(fmt, hardness): get_format_instruction(fmt, hardness)
                    for hardness in settings.format_hardness for fmt in settings.formats}
    logger.info(f"Cached {len(instructions)} format instruction(s)")
    return RunContext(iterations=settings.iterations, resume_mode=resume_mode,
                      format_instructions=instructions, progress=progress, run_id=run_id,
                      target=settings.target)


# ---------------------------------------------------------------------------
# Running the batch: model -> experiment -> temperature -> prompt file -> hardness -> format
# ---------------------------------------------------------------------------

@dataclass
class Batch:
    """Everything the nested run loops share."""
    settings: RunSettings
    run: RunContext
    prompt_texts: Dict[str, str]                    # prompt file -> text
    skipped_models: Dict[str, str] = field(default_factory=dict)  # model -> why it was skipped


@dataclass
class ModelRun:
    """One model's identity and capabilities for this batch."""
    index: int
    shortcut: str
    actual_model: str
    provider: Any
    supports_temp: bool
    temperatures: List[Optional[str]]
    conditions: dict = field(default_factory=dict)  # run conditions (run_conditions.py), for the experiment log


@dataclass
class ComboResult:
    """Files produced for one (temperature, prompt file) across all formats."""
    temperature: Optional[str]
    prompt_file: str
    processed_files: List[Tuple[str, bool]] = field(default_factory=list)
    first_timestamp: Optional[str] = None
    skip_reason: Optional[str] = None  # set when the model is to be skipped for the rest of the run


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
    """Create the model's provider once, pick its temperatures, and record its run conditions
    (a local model is loaded here; see run_conditions.py)."""
    mr = model_run(index, shortcut, actual_model, batch.settings)
    mr.conditions = record_model_conditions(
        batch.run.run_id, ModelInRun(shortcut, actual_model, mr.temperatures, mr.supports_temp))
    return mr


def model_run(index: int, shortcut: str, actual_model: str, s: RunSettings) -> ModelRun:
    """The model's provider and the temperatures it runs at: those given if it takes a
    temperature, else once at its default ('default', filenames txx)."""
    logger.info(f"Creating provider for {actual_model}...")
    provider = get_provider(actual_model)
    logger.info(f"Provider created for {actual_model}")

    temps_list = list(s.temperatures) if s.temperatures else [None]
    if model_supports_temperature(actual_model):
        return ModelRun(index, shortcut, actual_model, provider, True, temps_list)

    # Models that don't support temperature only run once (use default temperature)
    click.echo(f"Note: {actual_model} does not support temperature. Running once with default settings.")
    n_exp, n_prompts = len(s.experiments), len(s.prompts)
    logger.info(f"{actual_model} does not support temperature - will process {n_exp} experiment(s) x {n_prompts} prompt(s)"
                f" = {n_exp * n_prompts} combinations instead of {n_exp * n_prompts * len(temps_list)}")
    return ModelRun(index, shortcut, actual_model, provider, False, ['default'])


def report_model_skipped(model: str, reason: str) -> None:
    """Report that a model is skipped for the rest of the run, and why."""
    if reason.startswith("timed out"):
        reason = f"exceeded {get_model_timeout(model)}s (all retries exhausted)"
    report(f"SKIPPING MODEL: {model} {reason} - skipping remaining formats and experiments for this model",
           logging.ERROR, err=True)


@dataclass
class Slot:
    """One (model, experiment, temperature) position in the batch loops."""
    mr: ModelRun
    exp_idx: int
    exp: str
    temp_idx: int
    temperature: Optional[str]       # as typed, e.g. '08' (or None / 'default')
    temp_component: Optional[str]    # filename component, e.g. '08'
    temp_float: Optional[float]      # value sent to the model, e.g. 0.8


def format_jobs(slot: Slot, prompt_file_idx: int, prompt_file: str, batch: Batch) -> List[FormatJob]:
    """The FormatJobs for one prompt file at one temperature: each hardness, and within
    it each format, in that order."""
    s, mr = batch.settings, slot.mr
    return [FormatJob(
        key=OutputKey(mr.actual_model, slot.exp, Path(prompt_file).stem, fmt, hardness_code_for(hardness)),
        master_prompt=batch.prompt_texts[prompt_file],
        temp_tag=temperature_tag(mr.supports_temp, slot.temp_component),
        temperature=slot.temp_float if mr.supports_temp else None,
        provider=mr.provider,
        prompt_file_idx=prompt_file_idx,
        total_prompt_files=len(s.prompts),
    ) for hardness in s.format_hardness for fmt in s.formats]


def run_prompt_file(slot: Slot, prompt_file_idx: int, prompt_file: str, batch: Batch) -> ComboResult:
    """Run every hardness and format for one prompt file at one temperature."""
    s, mr = batch.settings, slot.mr
    logger.info(f"\n--- Processing: Model {mr.index}/{len(s.models)}: {mr.shortcut}, "
                f"Experiment {slot.exp_idx}/{len(s.experiments)}: {slot.exp}, "
                f"Temp {slot.temp_idx}/{len(mr.temperatures)}: {slot.temperature}, "
                f"Prompt {prompt_file_idx}/{len(s.prompts)}: {prompt_file} ---")
    logger.debug(f"Using cached prompt, length: {len(batch.prompt_texts[prompt_file])} characters")

    combo = ComboResult(slot.temperature, prompt_file)
    for job in format_jobs(slot, prompt_file_idx, prompt_file, batch):
        result = process_format(job, batch.run)
        if result.skip_reason:
            report_model_skipped(mr.actual_model, result.skip_reason)
            combo.skip_reason = result.skip_reason
            return combo
        combo.processed_files.extend(result.processed_files)
        if combo.first_timestamp is None:
            combo.first_timestamp = result.timestamp
    return combo


def run_temperature(mr: ModelRun, exp_ref: Tuple[int, str], temp_idx: int, batch: Batch) -> List[ComboResult]:
    """Run every prompt file at one temperature. Returns one ComboResult per prompt file
    run; when the model is to be skipped the list stops at that one."""
    temperature = mr.temperatures[temp_idx - 1]
    temp_float, temp_component = parse_temperature_or_exit(temperature)
    logger.info(f"Model supports temperature: {mr.supports_temp}")
    slot = Slot(mr, exp_ref[0], exp_ref[1], temp_idx, temperature, temp_component, temp_float)
    combos = []
    for prompt_file_idx, prompt_file in enumerate(batch.settings.prompts, 1):
        combos.append(run_prompt_file(slot, prompt_file_idx, prompt_file, batch))
        if combos[-1].skip_reason:
            break
    return combos


def temperature_label(temperature: Optional[str]) -> str:
    """Display form of a temperature as typed: '08', or 'default' for none."""
    return temperature if temperature and temperature != 'default' else 'default'


def non_ascii_section(files: List[Tuple[str, bool]]) -> List[str]:
    """Log lines listing output files that contain non-ASCII characters."""
    flagged = [name for name, has_non_ascii in files if has_non_ascii]
    if not flagged:
        return ["No files required UTF-8 encoding (all outputs contained only ASCII characters)."]
    return (["Files Requiring UTF-8 Encoding (Non-ASCII Characters):",
             "-----------------------------------------------------"]
            + [f"  - {name}" for name in flagged])


@dataclass
class ExperimentSummary:
    """Everything one model produced for one experiment, across temperatures and prompt files."""
    exp: str
    model: str
    combos: List[ComboResult]
    conditions: dict = field(default_factory=dict)  # the model's run conditions (run_conditions.py)

    @property
    def timestamp(self) -> str:
        """Timestamp of the first combination that has one; names the log file."""
        return next(c.first_timestamp for c in self.combos if c.first_timestamp)

    @property
    def files(self) -> List[Tuple[str, bool]]:
        return [f for combo in self.combos for f in combo.processed_files]


def experiment_log_lines(summary: ExperimentSummary, settings: RunSettings) -> List[str]:
    """Log body: run parameters, files per (temperature, prompt) combination, totals."""
    files = summary.files
    temps = list(dict.fromkeys(temperature_label(c.temperature) for c in summary.combos))
    lines = [
        f"Timestamp: {summary.timestamp}",
        f"Experiment: {summary.exp}",
        f"Model: {summary.model}",
        f"Prompt(s): {', '.join(settings.prompts)}",
        f"Format(s): {', '.join(settings.formats)}",
        f"Format hardness: {', '.join(settings.format_hardness)}",
        f"Temperature(s): {', '.join(temps)}",
        f"Iterations: {settings.iterations}", "",
        "Files generated per combination (this run):",
    ]
    lines += [f"  temperature {temperature_label(c.temperature)}, prompt {c.prompt_file}: {len(c.processed_files)}"
              for c in summary.combos]
    conditions = condition_lines(summary.conditions)
    lines += ([""] + conditions if conditions else []) + [""] + non_ascii_section(files)
    lines += ["", f"Total Files Generated: {len(files)}",
              f"Files with Non-ASCII Characters: {sum(1 for _, has_non_ascii in files if has_non_ascii)}"]
    return lines


def write_experiment_log(summary: ExperimentSummary, settings: RunSettings) -> None:
    """Write <target>/<timestamp>-<experiment>.log covering all of this experiment's combinations.

    A resumed run reuses the original timestamp and so the same log name; its
    section is appended below the earlier one instead of overwriting it.
    """
    log_path = settings.target / f"{summary.timestamp}-{summary.exp}.log"
    appending = log_path.exists()
    header = (["", "", "Experiment Log (later run: resume or re-run)", "=" * 45, ""] if appending
              else ["Experiment Log", "==============", ""])

    logger.debug(f"Writing experiment log to {log_path}")
    with open(log_path, 'a' if appending else 'w', encoding='utf-8') as f:
        f.write("\n".join(header + experiment_log_lines(summary, settings)) + "\n")
    click.echo(f"Experiment log {'updated' if appending else 'saved'}: {log_path}")
    logger.info(f"Completed: {summary.exp} ({summary.model}). Generated {len(summary.files)} files.")


def run_experiment(mr: ModelRun, exp_ref: Tuple[int, str], batch: Batch) -> Optional[str]:
    """Run all temperatures for one experiment, then write its log. Returns the reason if the
    model is to be skipped for the rest of the run, else None."""
    combos = []
    for temp_idx in range(1, len(mr.temperatures) + 1):
        combos += run_temperature(mr, exp_ref, temp_idx, batch)
        if combos[-1].skip_reason:
            return combos[-1].skip_reason
    if any(c.first_timestamp for c in combos):
        write_experiment_log(ExperimentSummary(exp_ref[1], mr.actual_model, combos, mr.conditions), batch.settings)
    return None

def run_model(index: int, shortcut: str, batch: Batch) -> None:
    """Run every experiment for one model; record the model if it is to be skipped."""
    actual_model = resolve_model_name(shortcut)
    logger.info(f"Resolved model shortcut '{shortcut}' to '{actual_model}' ({index}/{len(batch.settings.models)})")
    if actual_model in batch.skipped_models:
        report(f"SKIPPING {actual_model} - {batch.skipped_models[actual_model]} earlier in this run",
               logging.WARNING, err=True)
        return
    mr = prepare_model(index, shortcut, actual_model, batch)
    for exp_ref in enumerate(batch.settings.experiments, 1):
        skip_reason = run_experiment(mr, exp_ref, batch)
        if skip_reason:
            batch.skipped_models[mr.actual_model] = skip_reason
            return


def print_final_summary(skipped_models: Dict[str, str]) -> None:
    click.echo("\n" + "=" * 80)
    logger.info("=" * 80)
    if skipped_models:
        summary = ("\n!!! EXPERIMENT COMPLETED WITH SKIPPED MODELS !!!\n\n"
                   "Models that were skipped for the rest of the run:\n")
        summary += "".join(f"  - {m}: {skipped_models[m]}\n" for m in sorted(skipped_models))
        summary += "\nThese models were not processed for remaining experiments."
        report(summary, logging.ERROR, err=True)
    else:
        logger.info("EXPERIMENT BATCH COMPLETED SUCCESSFULLY")
        click.echo("EXPERIMENT BATCH COMPLETED SUCCESSFULLY")
    click.echo("=" * 80)
    logger.info("=" * 80)


def start_manifest(settings: RunSettings, resume_mode: bool, run_id: str) -> ProgressLog:
    """Write the run manifest, save the settings as an unfinished run, and open the progress log."""
    config = run_config_dict(settings)
    items = build_items(config, resume_mode, results_dir=settings.target)
    present = sum(1 for item in items if item["present_at_start"])
    manifest_path, log_path = write_manifest(run_id, config, items)
    if settings.save_config:   # --no-save-config: leave .experiment_last_run.json as it was
        save_run_config(settings, manifest=manifest_path.as_posix())
    progress = ProgressLog(log_path, total=len(items), done_at_start=present)
    progress.started(manifest_path)
    click.echo(f"Manifest: {manifest_path.as_posix()} ({len(items)} outputs: {present} already present, "
               f"{len(items) - present} to generate)")
    click.echo(f"Progress log: {log_path.as_posix()}")
    return progress


def finish_manifest(progress: ProgressLog, skipped_models: Dict[str, str], save_config: bool) -> None:
    """Mark the run completed (unless --no-save-config) and close the progress log with its outcome."""
    if save_config:
        mark_run_completed()
    if skipped_models:
        progress.finished("RUN COMPLETE WITH MISSING ITEMS", "; models skipped: " + ", ".join(
            f"{m} ({skipped_models[m]})" for m in sorted(skipped_models)))
    else:
        progress.finished("RUN COMPLETE")


def run_batch(settings: RunSettings, resume_mode: bool) -> None:
    """Record the manifest, run every model, mark the run completed, and print the summary.

    If the run is interrupted (Ctrl-C, an error), the progress log gets a RUN INTERRUPTED
    line and the saved settings stay "completed": false, so the run shows as unfinished.
    """
    prompt_texts = load_prompt_files(settings.prompts)
    run_id = new_run_id()
    progress = start_manifest(settings, resume_mode, run_id)
    batch = Batch(settings, build_run_context(settings, resume_mode, progress, run_id), prompt_texts)
    logger.info("Pre-computing model temperature support...")
    try:
        for index, shortcut in enumerate(settings.models, 1):
            run_model(index, shortcut, batch)
    except BaseException as e:  # KeyboardInterrupt and SystemExit included; re-raised below
        progress.finished("RUN INTERRUPTED", f": {type(e).__name__}")
        raise
    finish_manifest(progress, batch.skipped_models, settings.save_config)
    print_final_summary(batch.skipped_models)


def prepare_target(target: Path) -> None:
    """Create the output folder if needed, and name it on the console unless it is results/."""
    if target != RESULTS_DIR:
        click.echo(f"Output folder: {target.as_posix()}")
    target.mkdir(parents=True, exist_ok=True)


def use_utf8_output() -> None:
    """Write console output as UTF-8. On Windows, piped output (experiment_server.py, `| tail`)
    otherwise uses cp1252, which cannot encode the access report's check marks or non-ASCII
    model output, and the run crashed with UnicodeEncodeError."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def save_unlogged_response(error: CallLogUnavailable) -> Optional[Path]:
    """If a reply arrived but its call-log record could not be written, save the reply (status,
    body and the call metadata; no request headers) to runs/unlogged-<output stem>-<time>.json
    so a paid-for response is not lost. Returns the path, or None if there was no reply."""
    response = error.unlogged_response
    if response is None:
        return None
    RUNS_DIR.mkdir(exist_ok=True)
    stem = error.meta.get("outputFile", "call")
    path = RUNS_DIR / f"unlogged-{stem}-{datetime.now().strftime('%Y%m%d%H%M%S')}.json"
    path.write_text(json.dumps({"meta": error.meta, "url": response.url, "response_code": response.status_code,
                                "content": response.text}, indent=2, default=str), encoding="utf-8")
    return path


def stop_for_call_log(error: CallLogUnavailable) -> None:
    """Report that the call log failed, save any unrecorded reply, and exit with status 1."""
    report(f"Call log unavailable; stopping: {error}", logging.ERROR, err=True)
    saved = save_unlogged_response(error)
    if saved:
        report(f"The reply whose record could not be written was saved to {saved.as_posix()}", logging.ERROR, err=True)
    sys.exit(1)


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
@click.option('--debug', is_flag=True, default=False,
              help='Enable debug logging to stdout and file')
@click.option('--restart', is_flag=True, default=False,
              help='Force restart: regenerate all iterations even if some exist')
@click.option('--format-hardness', 'format_hardness', multiple=True,
              type=click.Choice(['soft', 'hard']),
              help='Format prompt hardness: soft (brief) or hard (detailed). Repeat for both '
                   '(--format-hardness soft --format-hardness hard); each prompt runs soft first, then hard')
@click.option('-y', '--yes', 'assume_yes', is_flag=True, default=False,
              help='Non-interactive: auto-answer yes to confirmations (continue despite '
                   'unavailable models, resume incomplete runs) and use default temperature '
                   'if none given. Used by experiment_server.py.')
@click.option('--start-ollama/--no-start-ollama', 'start_ollama', default=True,
              help='If an Ollama model is selected and Ollama is not running, start "ollama serve" '
                   'in the background (default: start). It is left running afterwards.')
@click.option('--target', type=click.Path(file_okay=False, path_type=Path), default=RESULTS_DIR,
              show_default=True,
              help='Folder to write output files and run logs to, and to look in when resuming. '
                   'Created if missing. Use a scratch folder for test or check runs so they stay out of '
                   'results/ (and out of the experiment list summarize.py offers).')
@click.option('--save-config/--no-save-config', 'save_config', default=True,
              help="Save this run's settings to .experiment_last_run.json, which the next run offers "
                   'as its defaults and experiment_server.py shows (default: save). Use --no-save-config '
                   'for test or check runs that should not replace the saved settings.')
def main(**options):
    """
    Generate LLM outputs with specified format(s), model(s), prompt(s), experiment(s), and temperature(s).
    Logs experiment details and any encoding translations required.
    """
    use_utf8_output()
    freeze_models_file()  # edits to models.json during the run do not change its settings
    settings = RunSettings(**options)
    prepare_target(settings.target)
    validate_models_or_exit(settings.models)  # -m models, before any check calls them
    try:
        ensure_call_log(echo=click.echo)  # no model is called unless its calls can be recorded
    except CallLogUnavailable as e:
        stop_for_call_log(e)
    previous_config = load_run_config()
    if previous_config and nothing_specified(settings):
        show_previous_config(previous_config)
    fill_missing_settings(settings, previous_config)  # models typed in are validated as entered

    configure_logging(settings.debug)
    log_batch_start(settings)
    resume_mode = decide_resume_mode(settings)

    try:
        run_batch(settings, resume_mode)
    except CallLogUnavailable as e:  # progress log already ends RUN INTERRUPTED; settings stay unfinished
        stop_for_call_log(e)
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
