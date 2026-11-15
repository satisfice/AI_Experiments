#!/usr/bin/env python3
"""Run conditions: what each model ran under in a run, recorded once per model per run.

experiment.py calls record_model_conditions when a model's turn in the run starts. The
record goes into the call log (MongoDB) as a document with purpose "run-conditions", so
summarize.py can attach it to the model's trials, and its main points go into the
experiment log (results/<timestamp>-<experiment>.log).

Recorded for every model: provider, whether it takes a temperature and which were sent,
output cap, effort, timeout, and which logged_requests code recorded the calls (folder,
git commit, branch, uncommitted changes). For a local (Ollama) model also: Ollama version, the model's
digest (changes when a tag such as :latest is pulled again), family, size, quantization,
maximum context, capabilities, the Modelfile's built-in sampling defaults (temperature,
top_k, top_p, ...; these apply whenever a value is not sent), the num_ctx, think and time
limit sent, how long loading took, and how much of the loaded model is in GPU memory (the
rest runs on the CPU, much more slowly).

Loading: the model is preloaded here with the trials' num_ctx, so the first trial does not
pay for the load, and the GPU share can be read.
"""

from dataclasses import dataclass
from typing import List, Optional

import click

from call_log import TEST_ROUTINE, logged_requests_version, now_iso, record_run_conditions
from config import (get_local_time_limit, get_max_output_tokens, get_model_effort, get_model_num_ctx,
                    get_model_provider, get_model_think, get_model_timeout, parse_temperature)
from ollama_service import (modelfile_parameters, ollama_digest, ollama_loaded, ollama_show, ollama_version,
                            preload_model)
from providers import ollama_context_length

# Modelfile parameters that are not sampling settings (stop sequences are long and model-specific).
NON_SAMPLING_PARAMETERS = {"stop"}


def temperatures_sent(temperatures: List[Optional[str]], supports_temp: bool) -> List[float]:
    """The temperature values a run sends to a model ([] when it sends none: the model takes
    no temperature, or none was given)."""
    if not supports_temp:
        return []
    return [parse_temperature(t)[0] for t in temperatures if t not in (None, "default")]


def ollama_conditions(model: str) -> dict:
    """Conditions specific to a local model; preloads it with the trials' num_ctx."""
    show = ollama_show(model)
    details = show.get("details", {})
    params = modelfile_parameters(show)
    num_ctx = get_model_num_ctx(model)
    load_seconds = preload_model(model, {"num_ctx": num_ctx}, timeout=get_model_timeout(model))
    loaded = ollama_loaded(model) or {}
    gpu_share = round(loaded["size_vram"] / loaded["size"], 2) if loaded.get("size") else None
    return {"ollamaVersion": ollama_version(), "digest": ollama_digest(model), "family": details.get("family"),
            "parameterSize": details.get("parameter_size"), "quantization": details.get("quantization_level"),
            "maxContext": ollama_context_length(show), "capabilities": show.get("capabilities"),
            "modelfileParameters": {k: v for k, v in params.items() if k not in NON_SAMPLING_PARAMETERS},
            "defaultTemperature": params.get("temperature"), "numCtx": num_ctx, "think": get_model_think(model),
            "timeLimitSeconds": get_local_time_limit(model), "loadSeconds": load_seconds,
            "loadedContext": loaded.get("context_length"), "gpuShare": gpu_share}


@dataclass(frozen=True)
class ModelInRun:
    """A model as one run uses it: shortcut, full name, the temperatures it runs at (as typed,
    or 'default' / None), and whether it takes a temperature."""
    shortcut: str
    model: str
    temperatures: List[Optional[str]]
    supports_temp: bool


def model_conditions(run_model: ModelInRun) -> dict:
    """Everything recorded about the conditions one model runs under in this run."""
    model = run_model.model
    provider = get_model_provider(model)
    conditions = {"model": model, "shortcut": run_model.shortcut, "provider": provider,
                  "supportsTemperature": run_model.supports_temp,
                  "temperaturesSent": temperatures_sent(run_model.temperatures, run_model.supports_temp),
                  "maxOutputTokens": get_max_output_tokens(model), "effort": get_model_effort(model),
                  "timeoutSeconds": get_model_timeout(model), "loggedRequests": logged_requests_version()}
    if provider == "ollama":
        conditions.update(ollama_conditions(model))
    return conditions


def record_model_conditions(run_id: Optional[str], run_model: ModelInRun) -> dict:
    """Work out a model's run conditions, record them in the call log, show them on the
    console, and return them (for the experiment log)."""
    conditions = model_conditions(run_model)
    model = run_model.model
    meta = {"testRoutine": TEST_ROUTINE, "purpose": "run-conditions", "testRunId": run_id, "model": model,
            "provider": conditions["provider"], "sentAt": now_iso()}
    record_run_conditions(meta, conditions)
    for line in condition_lines(conditions):
        click.echo(line)
    return conditions


def temperature_line(conditions: dict) -> str:
    """How temperature applied: sent, not accepted (txx), or the model's default."""
    if not conditions["supportsTemperature"]:
        return "  Temperature: not sent; this model accepts none (filenames use txx)"
    if conditions["temperaturesSent"]:
        return "  Temperature: sent " + ", ".join(str(t) for t in conditions["temperaturesSent"])
    default = conditions.get("defaultTemperature")
    source = f"{default}, from the Ollama Modelfile" if default is not None else "not reported by the provider"
    return f"  Temperature: none given, so the model's default applies ({source}); filenames use txx"


def _ollama_lines(c: dict) -> List[str]:
    gpu = f"{c['gpuShare']:.0%} on the GPU" if c.get("gpuShare") is not None else "GPU share unknown"
    sampling = ", ".join(f"{k} {v}" for k, v in sorted(c.get("modelfileParameters", {}).items())) or "none"
    return [f"  Ollama {c.get('ollamaVersion')}; digest {str(c.get('digest'))[:12]}; {c.get('parameterSize')} "
            f"{c.get('quantization')}; context {c.get('loadedContext')} (num_ctx {c.get('numCtx')}, model maximum "
            f"{c.get('maxContext')}); {gpu}; loaded in {c.get('loadSeconds')}s",
            f"  Thinking: {c.get('think')}; time limit {c.get('timeLimitSeconds')}s; output cap {c.get('maxOutputTokens')}",
            f"  Built-in sampling defaults (Modelfile; used when not sent): {sampling}"]


def condition_lines(conditions: dict) -> List[str]:
    """Run-condition lines for the console and the experiment log ([] when there are none)."""
    if not conditions:
        return []
    lines = [f"Run conditions for {conditions['model']} ({conditions['provider']}):", temperature_line(conditions)]
    if conditions["provider"] == "ollama":
        return lines + _ollama_lines(conditions)
    effort = f"; effort {conditions['effort']}" if conditions.get("effort") else ""
    return lines + [f"  Output cap {conditions['maxOutputTokens']}{effort}; timeout {conditions['timeoutSeconds']}s"]
