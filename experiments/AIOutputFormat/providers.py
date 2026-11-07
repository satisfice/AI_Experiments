# Direct API provider implementation (no LangChain)
# Each provider makes direct HTTP calls or uses official SDKs
# Complete transparency - no hidden state or caching

import importlib
import os
import logging
import sys
import json
import urllib.request
import urllib.error
from dataclasses import dataclass
from typing import Callable, Optional
from dotenv import load_dotenv
from config import get_max_output_tokens, get_model_effort, get_model_timeout
from utils import format_error, print_error

# Load environment variables from .env file if it exists
load_dotenv()

# Set up logging
logger = logging.getLogger(__name__)


def get_provider(model_name: str):
    """
    Get provider type for a model name.
    Returns a callable that takes (model_name, prompt) and returns response text.

    Model name formats:
    - Local Ollama: "llama3.1:8b", "gemma3:12b"
    - OpenAI: "gpt-4", "gpt-3.5-turbo"
    - Anthropic: "claude-opus", "claude-haiku" (defaults to haiku)
    """
    logger.debug(f"Getting provider for model: {model_name}")

    if model_name.startswith("gpt-"):
        logger.info(f"Using OpenAI provider for {model_name}")
        return invoke_openai

    elif model_name.startswith("claude-"):
        logger.info(f"Using Anthropic provider for {model_name}")
        return invoke_anthropic

    else:
        # Assume Ollama for all other models
        logger.info(f"Using Ollama provider for {model_name}")
        return invoke_ollama


def reinitialize_ollama_model(model_name: str, base_url: str = "http://localhost:11434") -> bool:
    """
    Reinitialize an Ollama model by unloading it from memory via keep_alive=0.
    The next generation request will reload it fresh.

    Args:
        model_name: Model name to unload (e.g., "llama3.1:8b")
        base_url: Ollama server base URL

    Returns:
        True if the unload request succeeded, False otherwise.
    """
    url = f"{base_url}/api/generate"
    payload = {
        "model": model_name,
        "prompt": "Hi",
        "stream": False,
        "keep_alive": 0
    }
    try:
        logger.info(f"Reinitializing Ollama model {model_name} (keep_alive=0)")
        data = json.dumps(payload).encode('utf-8')
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=60) as response:
            response.read()
        logger.info(f"Ollama model {model_name} unloaded successfully")
        return True
    except Exception as e:
        logger.warning(f"Could not reinitialize Ollama model {model_name}: {type(e).__name__}: {e}")
        return False


OLLAMA_BASE_URL = "http://localhost:11434"


@dataclass(frozen=True)
class CallOptions:
    """Per-call settings for generate(). None means 'use the default'."""
    timeout: Optional[int] = None        # seconds; None = models.json value (Ollama only)
    temperature: Optional[float] = None  # sampling temperature; None = the model's default


# ---------------------------------------------------------------------------
# Ollama (local HTTP API)
# ---------------------------------------------------------------------------

def _ollama_payload(model_name: str, prompt: str, temperature: Optional[float]) -> dict:
    """
    Request body for /api/generate.

    - shift=False: when the context window fills, stop with done_reason "length" instead of
      discarding older tokens (the prompt first) and generating on. With shifting on, a model
      stuck repeating itself never stops (seen with llama3.1:8b at temperature 0.1).
    - options.num_predict: the shared output cap (thinking included), get_max_output_tokens().
    - options.temperature: only when given, so None leaves the model's default.

    Verified on Ollama 0.34.0: both limits return HTTP 200 with done_reason "length".
    """
    options = {"num_predict": get_max_output_tokens()}
    if temperature is not None:  # 0.0 is a real value, so test against None
        options["temperature"] = temperature
    return {"model": model_name, "prompt": prompt, "stream": False, "shift": False, "options": options}


def _post_ollama(payload: dict, timeout: int) -> dict:
    """POST a JSON payload to Ollama's /api/generate and return the decoded JSON reply."""
    req = urllib.request.Request(
        f"{OLLAMA_BASE_URL}/api/generate",
        data=json.dumps(payload).encode('utf-8'),
        headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.loads(response.read().decode('utf-8'))


def _ollama_result(result: dict) -> tuple:
    """(text, complete, incomplete_reason) from an Ollama reply."""
    if "response" not in result:
        raise ValueError(f"Unexpected Ollama response: {result}")
    logger.debug(f"Ollama response length: {len(result['response'])}")
    done_reason = result.get("done_reason", "stop")
    complete = done_reason == "stop"
    return result["response"], complete, done_reason if not complete else None


def _raise_for_url_error(error: urllib.error.URLError, model_name: str, timeout: int):
    """Turn a urllib error into TimeoutError (socket timeout) or ConnectionError."""
    # urllib wraps socket.timeout in URLError; surface it as TimeoutError
    if isinstance(error.reason, TimeoutError):
        logger.error(f"Ollama request timed out after {timeout}s for {model_name}")
        raise TimeoutError(f"Ollama request timed out after {timeout}s") from error
    logger.error(f"Cannot connect to Ollama at {OLLAMA_BASE_URL}")
    print_error("providers", f"Cannot connect to Ollama at {OLLAMA_BASE_URL}\nIs Ollama running? Try: ollama serve")
    raise ConnectionError(f"Cannot reach Ollama at {OLLAMA_BASE_URL}: {error}")


def invoke_ollama(model_name: str, prompt: str, timeout: int = 600, temperature: Optional[float] = None) -> tuple:
    """
    Invoke Ollama model via HTTP API.

    Args:
        model_name: Model name (e.g., "llama3.1:8b")
        prompt: Prompt text to send
        timeout: Request timeout in seconds (default 600)
        temperature: Sampling temperature; None uses the model's default

    Returns:
        (response text, complete, incomplete_reason)

    Raises:
        TimeoutError: If the request times out
        ConnectionError: If cannot connect to Ollama
        ValueError: If Ollama returns an error
    """
    try:
        logger.debug(f"Ollama HTTP POST to {OLLAMA_BASE_URL}/api/generate (timeout={timeout}s)")
        logger.debug(f"Model: {model_name}, Prompt length: {len(prompt)}, Temperature: {temperature}")
        return _ollama_result(_post_ollama(_ollama_payload(model_name, prompt, temperature), timeout))
    except urllib.error.URLError as e:
        _raise_for_url_error(e, model_name, timeout)
    except json.JSONDecodeError as e:
        logger.error("Invalid JSON response from Ollama")
        raise ValueError(f"Ollama returned invalid JSON: {e}")
    except Exception as e:
        logger.error(f"Error invoking Ollama: {type(e).__name__}: {e}")
        print_error("providers", f"{type(e).__name__}: {e}")
        raise


# ---------------------------------------------------------------------------
# Cloud SDKs (OpenAI, Anthropic)
# ---------------------------------------------------------------------------

def temperature_kwargs(temperature: Optional[float]) -> dict:
    """SDK keyword arguments for a temperature: {} when None so the model default applies."""
    return {} if temperature is None else {"temperature": temperature}


def _sdk_client(package: str, class_name: str, label: str, env_var: str):
    """Import an SDK, check its API key environment variable, and return a client."""
    try:
        client_class = getattr(importlib.import_module(package), class_name)
    except ImportError:
        logger.error(f"{package} package not installed. Install with: pip install {package}")
        raise ImportError(f"{package} package required for {label} models")
    api_key = os.getenv(env_var)
    if not api_key:
        logger.error(f"{env_var} environment variable not set")
        raise ValueError(f"{env_var} environment variable not set")
    return client_class(api_key=api_key)


def _call_sdk(label: str, model_name: str, prompt: str, request: Callable[[], tuple]) -> tuple:
    """Run one SDK request with shared debug logging and error reporting."""
    try:
        logger.debug(f"{label} API call for {model_name}")
        logger.debug(f"Prompt length: {len(prompt)}")
        return request()
    except Exception as e:
        logger.error(f"Error invoking {label}: {type(e).__name__}: {e}")
        print_error("providers", f"{type(e).__name__}: {e}")
        raise


def _completion(label: str, content: str, reason: str, complete_reason: str) -> tuple:
    """(text, complete, incomplete_reason) from an SDK reply."""
    logger.debug(f"{label} response length: {len(content)}")
    complete = reason == complete_reason
    return content, complete, reason if not complete else None


def _openai_send(client, model_name: str, prompt: str, extra: dict) -> tuple:
    response = client.chat.completions.create(
        model=model_name,
        messages=[{"role": "user", "content": prompt}],
        max_completion_tokens=get_max_output_tokens(),  # max_tokens is deprecated; counts reasoning tokens
        timeout=600,
        **extra
    )
    choice = response.choices[0]
    return _completion("OpenAI", choice.message.content, choice.finish_reason, "stop")


def anthropic_kwargs(model_name: str) -> dict:
    """Extra messages.create arguments for a Claude model: output_config.effort if models.json sets one."""
    effort = get_model_effort(model_name)
    return {"output_config": {"effort": effort}} if effort else {}


def _anthropic_send(client, model_name: str, prompt: str, extra: dict) -> tuple:
    # No sampling parameters are sent: since Anthropic API version 2026-10-21 (the
    # default from anthropic SDK 2.x), temperature/top_p/top_k return a 400 on every
    # Claude model, and anthropic 2.6.0's messages.create has no temperature
    # argument. invoke_anthropic refuses a temperature before we get here.
    # Source: https://platform.claude.com/docs/en/api/migration-2026-10-21
    #
    # Claude 5.5 models think by default, so content can start with a "thinking"
    # block; only "text" blocks are the answer. Server-side refusal fallbacks are
    # deliberately NOT enabled: they would let a different model answer under this
    # model's name, mislabelling experiment data. A refusal is saved as incomplete
    # (stop_reason "refusal") instead.
    response = client.messages.create(
        model=model_name,
        max_tokens=get_max_output_tokens(),  # shared cap; thinking counts against it
        messages=[{"role": "user", "content": prompt}],
        **extra
    )
    text = "".join(block.text for block in response.content if block.type == "text")
    return _completion("Anthropic", text, response.stop_reason, "end_turn")


@dataclass(frozen=True)
class SdkSpec:
    """How to reach one cloud provider through its official SDK."""
    label: str          # name used in messages, e.g. "OpenAI"
    package: str        # pip/import name
    class_name: str     # client class in that package
    env_var: str        # environment variable holding the API key
    send: Callable      # send(client, model_name, prompt, extra_kwargs) -> (text, complete, reason)


OPENAI = SdkSpec("OpenAI", "openai", "OpenAI", "OPENAI_API_KEY", _openai_send)
ANTHROPIC = SdkSpec("Anthropic", "anthropic", "Anthropic", "ANTHROPIC_API_KEY", _anthropic_send)


def _invoke_sdk(spec: SdkSpec, model_name: str, prompt: str, extra: dict) -> tuple:
    """Create the SDK client and send one prompt with the provider-specific extra arguments."""
    client = _sdk_client(spec.package, spec.class_name, spec.label, spec.env_var)
    return _call_sdk(spec.label, model_name, prompt, lambda: spec.send(client, model_name, prompt, extra))


def invoke_openai(model_name: str, prompt: str, temperature: Optional[float] = None) -> tuple:
    """Invoke an OpenAI model (e.g. "gpt-4") via the OpenAI SDK.

    Returns (response text, complete, incomplete_reason). Raises ValueError if
    OPENAI_API_KEY is not set or the model fails. temperature None = model default.
    """
    return _invoke_sdk(OPENAI, model_name, prompt, temperature_kwargs(temperature))


def invoke_anthropic(model_name: str, prompt: str, temperature: Optional[float] = None) -> tuple:
    """Invoke an Anthropic model (e.g. "claude-haiku-4-5") via the Anthropic SDK.

    Returns (response text, complete, incomplete_reason). Raises ValueError if
    ANTHROPIC_API_KEY is not set or the model fails.

    temperature must be None: Claude models no longer accept sampling parameters
    (see _anthropic_send). A value is refused loudly rather than dropped, so a run
    can never be labelled with a temperature the model did not use.
    """
    if temperature is not None:
        raise ValueError(
            f"Anthropic model {model_name} cannot be sent temperature={temperature}: the Anthropic API "
            "rejects temperature on every Claude model (API version 2026-10-21). "
            "Set \"supports_temperature\": false for \"anthropic\" in models.json.")
    return _invoke_sdk(ANTHROPIC, model_name, prompt, anthropic_kwargs(model_name))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def _invoke(provider, model_name: str, prompt: str, options: CallOptions) -> tuple:
    """Call a provider; only Ollama takes the timeout (the SDKs handle their own)."""
    if provider is invoke_ollama:
        return invoke_ollama(model_name, prompt, timeout=options.timeout, temperature=options.temperature)
    return provider(model_name, prompt, temperature=options.temperature)


def _report_generation_failure(model_name: str, error: Exception) -> None:
    """Log/print a failed generation. Timeouts are left to the caller's retry logic."""
    if isinstance(error, TimeoutError):
        return
    if isinstance(error, ConnectionError):
        logger.error(f"Connection error with {model_name}: {error}")
        print_error("providers", "Cannot connect to model service")
        return
    logger.error(f"Error invoking {model_name}: {type(error).__name__}: {error}")
    print_error("providers", f"{type(error).__name__}: {error}")


def generate(model_name: str, prompt: str, provider=None, options: Optional[CallOptions] = None) -> tuple:
    """
    Invoke LLM with prompt and return (response text, complete, incomplete_reason).

    For Ollama models the per-model timeout from models.json is used (default 600s)
    unless overridden by options.timeout. OpenAI and Anthropic providers use their
    own internal timeout handling. options.temperature is sent to every provider
    (None = the model's default).

    Args:
        model_name: Name of the model to invoke
        prompt: Prompt text to send to the model
        provider: Optional pre-computed provider function
        options: CallOptions(timeout, temperature); None = all defaults

    Raises:
        TimeoutError: If an Ollama request times out
        ConnectionError: If cannot reach model service
        ValueError: If model fails or API key missing
    """
    options = options or CallOptions()
    timeout = options.timeout if options.timeout is not None else get_model_timeout(model_name)
    logger.debug(f"Generating response for model: {model_name}")
    logger.debug(f"Prompt length: {len(prompt)} characters")
    logger.info(f"Timeout: {timeout} seconds")
    logger.info(f"Temperature: {options.temperature if options.temperature is not None else 'model default'}")

    if provider is None:
        provider = get_provider(model_name)
    else:
        logger.debug("Using provided provider function")

    try:
        logger.info(f"Invoking model {model_name}...")
        response = _invoke(provider, model_name, prompt, CallOptions(timeout, options.temperature))
        logger.info(f"Model response received ({len(response[0])} characters)")
        return response
    except KeyboardInterrupt:
        logger.warning("Generation interrupted by user")
        print_error("providers", "Generation cancelled by user")
        raise
    except Exception as e:
        _report_generation_failure(model_name, e)
        raise
