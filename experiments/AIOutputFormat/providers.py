# Direct API provider implementation (no LangChain, no provider SDKs)
# Every model call is a plain HTTP request sent through the call log (call_log.py ->
# logged_requests -> MongoDB), so the full request and reply of each call is kept.
# Complete transparency - no hidden state or caching

import os
import logging
import json
import time
import urllib.request
from dataclasses import dataclass, field
from typing import Callable, Mapping, Optional
from dotenv import load_dotenv
from call_log import Post, logged_post, logged_stream_post, now_iso
from config import (get_local_time_limit, get_max_output_tokens, get_model_effort, get_model_num_ctx,
                    get_model_provider, get_model_think, get_model_timeout)
from utils import print_error

# Load environment variables from .env file if it exists
load_dotenv()

# Set up logging
logger = logging.getLogger(__name__)


def get_provider(model_name: str):
    """
    Provider callable for a model: (model_name, prompt, options) -> ModelResponse.

    The provider is the models.json section the model is listed under ("ollama", "openai",
    "anthropic"), never a guess from the name: gpt-oss:20b is a local Ollama model even though
    its name starts with "gpt-". Raises ValueError for a model not in models.json.
    """
    provider = get_model_provider(model_name)
    if provider not in PROVIDER_FUNCTIONS:
        raise ValueError(f"Model '{model_name}' is not configured in models.json (provider section "
                         f"'{provider}'); add it under \"ollama\", \"openai\" or \"anthropic\".")
    logger.info(f"Using {provider} provider for {model_name}")
    return PROVIDER_FUNCTIONS[provider]


def reinitialize_ollama_model(model_name: str, base_url: str = "http://localhost:11434") -> bool:
    """
    Reinitialize an Ollama model by unloading it from memory via keep_alive=0.
    The next generation request will reload it fresh. (A control request, not a
    generation, so it is not sent through the call log.)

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


def ollama_show(model_name: str, timeout: float = 30) -> dict:
    """Ollama's /api/show description of an installed model (capabilities, model_info,
    parameters, details). A control request, not a generation, so not sent through the call
    log. Raises urllib.error.HTTPError (404) if the model is not installed."""
    req = urllib.request.Request(f"{OLLAMA_BASE_URL}/api/show", data=json.dumps({"model": model_name}).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.loads(response.read())


def ollama_context_length(show: dict) -> Optional[int]:
    """The model's maximum context length from an /api/show reply (model_info.<arch>.context_length)."""
    lengths = [v for k, v in show.get("model_info", {}).items() if k.endswith(".context_length")]
    return lengths[0] if lengths else None


def ollama_setting_problems(model_name: str, show: dict) -> list:
    """Problems with a local model's models.json settings, checked against what Ollama reports:
    num_ctx must hold the output cap and fit the model's maximum context; "think" must be set
    for a model that can think (thinking stays on, and is recorded) and absent for one that can't."""
    return _context_problems(model_name, show) + _think_problems(model_name, show)


def _context_problems(model_name: str, show: dict) -> list:
    """num_ctx must hold the output cap and fit the model's maximum context."""
    problems = []
    num_ctx, cap = get_model_num_ctx(model_name), get_max_output_tokens(model_name)
    maximum = ollama_context_length(show)
    if num_ctx < cap:
        problems.append(f"num_ctx {num_ctx} is smaller than its output cap {cap}")
    if maximum and num_ctx > maximum:
        problems.append(f"num_ctx {num_ctx} exceeds the model's maximum context {maximum}; "
                        f"set \"num_ctx\" (and \"max_output_tokens\" below it) in models.json")
    return problems


def _think_problems(model_name: str, show: dict) -> list:
    """"think" must be set for a model that can think and absent for one that cannot."""
    problems = []
    can_think = "thinking" in (show.get("capabilities") or [])
    think = get_model_think(model_name)
    if can_think and think is None:
        problems.append("it can think but has no \"think\" setting in models.json (true, or "
                        "\"low\"/\"medium\"/\"high\" for gpt-oss)")
    if not can_think and think is not None:
        problems.append(f"it cannot think, but models.json sets \"think\": {json.dumps(think)}")
    return problems
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
ANTHROPIC_BASE_URL = os.getenv("ANTHROPIC_BASE_URL", "https://api.anthropic.com")
# Anthropic API version header; the value anthropic SDK 2.6.0 sent (anthropic/_constants.py).
ANTHROPIC_API_VERSION = "2026-10-21"


# ---------------------------------------------------------------------------
# Provider-neutral result: text, completion status, token usage, timings
# ---------------------------------------------------------------------------

def _sum_known(*values: Optional[int]) -> Optional[int]:
    """Sum the values that are not None; None if all are None (nothing reported)."""
    known = [v for v in values if v is not None]
    return sum(known) if known else None


@dataclass(frozen=True)
class Usage:
    """Token usage normalized across providers. None = the provider did not report it.

    input_tokens:        every prompt token, cached or not (Anthropic reports cache reads and
                         cache writes apart from input_tokens; they are added in here).
    output_tokens:       every generated token, reasoning/thinking included (what is billed).
    reasoning_tokens:    the part of output_tokens spent on reasoning, where reported.
    cached_input_tokens: the part of input_tokens read from a prompt cache, where reported.
    cache_write_tokens:  the part of input_tokens written to a prompt cache (Anthropic only;
                         priced differently from other input).
    estimated:           camelCase names of the fields that are estimates rather than the
                         provider's count (Ollama: reasoningTokens always, from the share of
                         thinking text; outputTokens when a reply was cut off at the time limit).
    Counts use each provider's own tokenizer, so they do not compare across model families.
    """
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    reasoning_tokens: Optional[int] = None
    cached_input_tokens: Optional[int] = None
    cache_write_tokens: Optional[int] = None
    estimated: frozenset = frozenset()

    @property
    def total_tokens(self) -> Optional[int]:
        return _sum_known(self.input_tokens, self.output_tokens)

    def __add__(self, other: "Usage") -> "Usage":
        """Field-by-field sum, used to total a trial's attempts."""
        return Usage(_sum_known(self.input_tokens, other.input_tokens),
                     _sum_known(self.output_tokens, other.output_tokens),
                     _sum_known(self.reasoning_tokens, other.reasoning_tokens),
                     _sum_known(self.cached_input_tokens, other.cached_input_tokens),
                     _sum_known(self.cache_write_tokens, other.cache_write_tokens),
                     self.estimated | other.estimated)

    def to_dict(self) -> dict:
        """camelCase dict for results.json and the token report; unreported fields are null.
        "estimated" lists estimated fields, and is present only when there are any."""
        fields = {"inputTokens": self.input_tokens, "outputTokens": self.output_tokens,
                  "reasoningTokens": self.reasoning_tokens, "cachedInputTokens": self.cached_input_tokens,
                  "cacheWriteTokens": self.cache_write_tokens, "totalTokens": self.total_tokens}
        if self.estimated:
            fields["estimated"] = sorted(self.estimated)
        return fields


@dataclass(frozen=True)
class ModelResponse:
    """One model reply, parsed from the provider's JSON body (live, or later from the call log).

    usage is normalized (see Usage). provider_usage is the provider's own usage record,
    unchanged. provider_timing holds server-side timings in seconds under provider-neutral
    names (only Ollama reports them; empty otherwise). served_model is the model the
    provider says answered (the reply's "model" field), which can differ from the name asked for.
    """
    text: str
    complete: bool = True
    incomplete_reason: Optional[str] = None
    usage: Usage = Usage()
    provider_usage: dict = field(default_factory=dict)
    provider_timing: dict = field(default_factory=dict)
    served_model: Optional[str] = None


@dataclass(frozen=True)
class CallOptions:
    """Per-call settings for generate(). None means 'use the default'.

    log_meta is the caller's metadata for the call-log record (run id, output file,
    attempt, ...); providers add the provider, model, request settings and send time."""
    timeout: Optional[int] = None        # seconds; None = models.json value
    temperature: Optional[float] = None  # sampling temperature; None = the model's default
    log_meta: Mapping = field(default_factory=dict)


def _completion(label: str, content: str, reason: Optional[str], complete_reason: str) -> tuple:
    """(text, complete, incomplete_reason) from a reply."""
    logger.debug(f"{label} response length: {len(content)}")
    complete = reason == complete_reason
    return content, complete, reason if not complete else None


def _detail(raw: dict, group: str, name: str) -> Optional[int]:
    """raw[group][name], or None when the group or field is absent."""
    return (raw.get(group) or {}).get(name)


# ---------------------------------------------------------------------------
# Ollama (local HTTP API)
# ---------------------------------------------------------------------------

def _ollama_payload(model_name: str, prompt: str, temperature: Optional[float]) -> dict:
    """
    Request body for /api/generate (streamed, so a reply can be cut off at the time limit).

    - shift=False: when the context window fills, stop with done_reason "length" instead of
      discarding older tokens (the prompt first) and generating on. With shifting on, a model
      stuck repeating itself never stops (seen with llama3.1:8b at temperature 0.1).
    - options.num_predict: the model's output cap (thinking included), get_max_output_tokens().
    - options.num_ctx: the context window, get_model_num_ctx(); without it Ollama loads the
      model with 4,096 tokens, so the context, not the cap, would end long replies.
    - think: the model's "think" setting from models.json, sent only when set (models without
      thinking reject it). Ollama then returns the reasoning in a separate "thinking" field.
    - options.temperature: only when given, so None leaves the model's default.

    Verified on Ollama 0.34.0: both limits return done_reason "length".
    """
    options = {"num_predict": get_max_output_tokens(model_name), "num_ctx": get_model_num_ctx(model_name)}
    if temperature is not None:  # 0.0 is a real value, so test against None
        options["temperature"] = temperature
    payload = {"model": model_name, "prompt": prompt, "stream": True, "shift": False, "options": options}
    think = get_model_think(model_name)
    if think is not None:
        payload["think"] = think
    return payload


TIME_LIMIT_REASON = "time-limit"   # incompleteReason of a local reply cut off at the time limit


@dataclass
class OllamaStream:
    """Accumulates a streamed Ollama reply. The time limit counts from the first chunk, so
    loading the model and reading the prompt do not count against it."""
    time_limit: float
    response: list = field(default_factory=list)
    thinking: list = field(default_factory=list)
    chunks: int = 0
    final: Optional[dict] = None
    first_chunk_at: Optional[float] = None

    def add(self, event: dict) -> bool:
        """Take one streamed event; False when reading should stop (done, or out of time)."""
        if self.first_chunk_at is None:
            self.first_chunk_at = time.monotonic()
        self.response.append(event.get("response") or "")
        self.thinking.append(event.get("thinking") or "")
        self.chunks += 1
        if event.get("done"):
            self.final = event
            return False
        return time.monotonic() - self.first_chunk_at < self.time_limit

    def body(self, model_name: str) -> dict:
        """The reply as one body: the final event's fields (counts and timings) with the full
        response and thinking text. Cut off at the time limit, there is no final event:
        done_reason is "time-limit" and streamedChunks stands in for the token count."""
        body = dict(self.final) if self.final else {"model": model_name, "done": False,
                                                    "done_reason": TIME_LIMIT_REASON,
                                                    "timeLimitSeconds": self.time_limit}
        body.update(response="".join(self.response), thinking="".join(self.thinking), streamedChunks=self.chunks)
        return body


def _consume_ollama_stream(model_name: str, time_limit: float) -> Callable:
    """A consume(response) function for logged_stream_post: reads Ollama's NDJSON stream until
    it is done or the time limit passes, and returns the body to record and parse. An error
    status returns {"error": <response text>}."""
    def consume(res) -> dict:
        if res.status_code != 200:
            return {"error": res.text}
        stream = OllamaStream(time_limit)
        for line in res.iter_lines():
            if line and not stream.add(json.loads(line)):
                break
        return stream.body(model_name)
    return consume


# Ollama reply fields that are usage or timing (durations are in nanoseconds).
OLLAMA_USAGE_FIELDS = ("prompt_eval_count", "prompt_eval_cached_count", "eval_count", "total_duration",
                       "load_duration", "prompt_eval_duration", "eval_duration", "streamedChunks")
# Ollama duration field -> provider-neutral timing name (seconds).
OLLAMA_TIMING_NAMES = {"total_duration": "serverSeconds", "load_duration": "loadSeconds",
                       "prompt_eval_duration": "promptEvalSeconds", "eval_duration": "evalSeconds"}
# Server-side timing names a ModelResponse can carry; null in results.json when not reported.
SERVER_TIMING_FIELDS = tuple(OLLAMA_TIMING_NAMES.values())


def _reasoning_share(output_tokens: Optional[int], thinking: str, response: str) -> Optional[int]:
    """Estimated reasoning tokens: the output count split by the thinking text's share of all
    generated characters. Ollama counts thinking inside eval_count and does not report it apart."""
    if not output_tokens or not thinking:
        return None
    return round(output_tokens * len(thinking) / (len(thinking) + len(response)))


def ollama_usage(result: dict) -> Usage:
    """Normalize an Ollama reply's counts. Output is eval_count, or for a reply cut off at the
    time limit (no final counts) the number of streamed chunks, about one token each."""
    estimated = {"reasoningTokens"} if result.get("thinking") else set()
    output = result.get("eval_count")
    if output is None and result.get("streamedChunks") is not None:
        output = result["streamedChunks"]
        estimated.add("outputTokens")
    return Usage(result.get("prompt_eval_count"), output,
                 _reasoning_share(output, result.get("thinking") or "", result.get("response") or ""),
                 result.get("prompt_eval_cached_count"), None, frozenset(estimated))


def ollama_response(result: dict) -> ModelResponse:
    """ModelResponse from an Ollama reply (one streamed reply assembled by OllamaStream, or a
    non-streamed reply). The thinking text is not part of the answer; it stays in the call log."""
    if "response" not in result:
        raise ValueError(f"Unexpected Ollama response: {result}")
    done_reason = result.get("done_reason", "stop")
    raw = {name: result[name] for name in OLLAMA_USAGE_FIELDS if name in result}
    timing = {OLLAMA_TIMING_NAMES[name]: round(raw[name] / 1e9, 3) for name in OLLAMA_TIMING_NAMES if name in raw}
    return ModelResponse(*_completion("Ollama", result["response"], done_reason, "stop"),
                         ollama_usage(result), raw, timing, result.get("model"))


# ---------------------------------------------------------------------------
# OpenAI and Anthropic (HTTP APIs)
# ---------------------------------------------------------------------------

def temperature_kwargs(temperature: Optional[float]) -> dict:
    """Request-body fields for a temperature: {} when None so the model default applies."""
    return {} if temperature is None else {"temperature": temperature}


def _api_key(env_var: str) -> str:
    """The API key in environment variable env_var; ValueError if it is not set."""
    api_key = os.getenv(env_var)
    if not api_key:
        logger.error(f"{env_var} environment variable not set")
        raise ValueError(f"{env_var} environment variable not set")
    return api_key


def openai_usage(raw: dict) -> Usage:
    """Normalize OpenAI chat-completion usage. prompt_tokens already includes cached tokens."""
    return Usage(raw.get("prompt_tokens"), raw.get("completion_tokens"),
                 _detail(raw, "completion_tokens_details", "reasoning_tokens"),
                 _detail(raw, "prompt_tokens_details", "cached_tokens"))


def anthropic_usage(raw: dict) -> Usage:
    """Normalize Anthropic usage. input_tokens excludes cache reads and writes, so they are
    added to make input_tokens the whole prompt; output_tokens already includes thinking."""
    cache_read, cache_write = raw.get("cache_read_input_tokens"), raw.get("cache_creation_input_tokens")
    return Usage(_sum_known(raw.get("input_tokens"), cache_read, cache_write),
                 raw.get("output_tokens"), _detail(raw, "output_tokens_details", "thinking_tokens"),
                 cache_read, cache_write)


def _openai_headers() -> dict:
    """Request headers for the OpenAI API, with the optional organization/project headers
    the openai SDK also sends when OPENAI_ORG_ID / OPENAI_PROJECT_ID are set."""
    headers = {"Authorization": f"Bearer {_api_key('OPENAI_API_KEY')}", "Content-Type": "application/json"}
    for env_var, header in (("OPENAI_ORG_ID", "OpenAI-Organization"), ("OPENAI_PROJECT_ID", "OpenAI-Project")):
        if os.getenv(env_var):
            headers[header] = os.getenv(env_var)
    return headers


def _openai_payload(model_name: str, prompt: str, temperature: Optional[float]) -> dict:
    """Chat Completions request body. max_completion_tokens (max_tokens is deprecated)
    counts reasoning tokens too."""
    return {"model": model_name, "messages": [{"role": "user", "content": prompt}],
            "max_completion_tokens": get_max_output_tokens(model_name), **temperature_kwargs(temperature)}


def openai_response(body: dict) -> ModelResponse:
    """ModelResponse from a Chat Completions reply. A refusal has null content; it is saved
    as empty text, and the finish_reason marks it incomplete."""
    choice = body["choices"][0]
    raw = body.get("usage") or {}
    content = choice.get("message", {}).get("content") or ""
    return ModelResponse(*_completion("OpenAI", content, choice.get("finish_reason"), "stop"),
                         openai_usage(raw), raw, served_model=body.get("model"))


def _anthropic_headers() -> dict:
    return {"x-api-key": _api_key("ANTHROPIC_API_KEY"), "anthropic-version": ANTHROPIC_API_VERSION,
            "Content-Type": "application/json"}


def _anthropic_payload(model_name: str, prompt: str, temperature: Optional[float]) -> dict:
    """Messages request body.

    No sampling parameters are sent: since Anthropic API version 2026-10-21, temperature/
    top_p/top_k return a 400 on every Claude model; invoke_anthropic refuses a temperature
    before we get here. Source: https://platform.claude.com/docs/en/api/migration-2026-10-21
    output_config.effort is sent only if models.json sets "effort" for the model.
    max_tokens is the model's output cap; thinking counts against it."""
    payload = {"model": model_name, "max_tokens": get_max_output_tokens(model_name),
               "messages": [{"role": "user", "content": prompt}]}
    effort = get_model_effort(model_name)
    if effort:
        payload["output_config"] = {"effort": effort}
    return payload


def anthropic_response(body: dict) -> ModelResponse:
    """ModelResponse from a Messages reply.

    Claude 5.5 models think by default, so content can start with a "thinking" block; only
    "text" blocks are the answer. Server-side refusal fallbacks are deliberately NOT enabled:
    they would let a different model answer under this model's name, mislabelling experiment
    data. A refusal is saved as incomplete (stop_reason "refusal") instead."""
    text = "".join(block.get("text", "") for block in body.get("content", []) if block.get("type") == "text")
    raw = body.get("usage") or {}
    return ModelResponse(*_completion("Anthropic", text, body.get("stop_reason"), "end_turn"),
                         anthropic_usage(raw), raw, served_model=body.get("model"))


# ---------------------------------------------------------------------------
# Sending a request through the call log
# ---------------------------------------------------------------------------

def _send_plain(post: Post, model_name: str) -> tuple:
    """One non-streamed request through the call log: (response, None); the body is read
    from the response when its status is 200."""
    return logged_post(post), None


def _send_ollama_stream(post: Post, model_name: str) -> tuple:
    """One streamed Ollama request through the call log, cut off at the model's time limit:
    (response, assembled body)."""
    return logged_stream_post(post, _consume_ollama_stream(model_name, get_local_time_limit(model_name)))


def _ollama_meta(model_name: str) -> dict:
    """Call-log settings specific to local models: context window, thinking and time limit."""
    return {"numCtx": get_model_num_ctx(model_name), "think": get_model_think(model_name),
            "timeLimitSeconds": get_local_time_limit(model_name)}


@dataclass(frozen=True)
class ProviderSpec:
    """How to call one provider's HTTP API and read its reply."""
    name: str                                   # meta["provider"] in the call log
    label: str                                  # name used in messages, e.g. "OpenAI"
    url: str
    headers: Callable[[], dict]
    payload: Callable[[str, str, Optional[float]], dict]   # (model, prompt, temperature) -> body
    parse: Callable[[dict], ModelResponse]                 # reply body -> ModelResponse
    send: Callable[[Post, str], tuple] = _send_plain        # (post, model) -> (response, body or None)
    extra_meta: Callable[[str], dict] = lambda model_name: {}   # provider-specific call-log fields


OLLAMA = ProviderSpec("ollama", "Ollama", f"{OLLAMA_BASE_URL}/api/generate",
                      lambda: {"Content-Type": "application/json"}, _ollama_payload, ollama_response,
                      _send_ollama_stream, _ollama_meta)
OPENAI = ProviderSpec("openai", "OpenAI", f"{OPENAI_BASE_URL}/chat/completions",
                      _openai_headers, _openai_payload, openai_response)
ANTHROPIC = ProviderSpec("anthropic", "Anthropic", f"{ANTHROPIC_BASE_URL}/v1/messages",
                         _anthropic_headers, _anthropic_payload, anthropic_response)
PROVIDERS = {spec.name: spec for spec in (OLLAMA, OPENAI, ANTHROPIC)}

# HTTP retries for transient failures, as the openai and anthropic SDKs did before:
# 408, 409, 429 and 5xx are retried twice, waiting retry-after (capped) or 0.5 s, 1 s.
MAX_HTTP_TRIES = 3
RETRYABLE_STATUS = {408, 409, 429}
MAX_RETRY_WAIT_SECONDS = 60


class ProviderHTTPError(RuntimeError):
    """A provider answered with an HTTP error status (after any retries)."""


def response_from_body(provider_name: str, body: dict) -> ModelResponse:
    """Parse a provider's JSON reply (for example from the call log) into a ModelResponse."""
    return PROVIDERS[provider_name].parse(body)


def _call_meta(spec: ProviderSpec, model_name: str, options: CallOptions, http_try: int) -> dict:
    """The call-log metadata for one HTTP request: the caller's log_meta plus the provider,
    the model asked for, the request settings, the HTTP try number and the send time."""
    return {**options.log_meta, "provider": spec.name, "model": model_name, "temperature": options.temperature,
            "effort": get_model_effort(model_name), "maxOutputTokens": get_max_output_tokens(model_name),
            **spec.extra_meta(model_name), "httpTry": http_try, "sentAt": now_iso()}


def _should_retry(response) -> bool:
    """True for a transient status; the server's x-should-retry header overrides."""
    override = response.headers.get("x-should-retry")
    if override in ("true", "false"):
        return override == "true"
    return response.status_code in RETRYABLE_STATUS or response.status_code >= 500


def _retry_wait(response, http_try: int) -> float:
    """Seconds to wait before the next try: retry-after if given (capped), else 0.5 s, 1 s, ..."""
    try:
        return min(float(response.headers.get("retry-after", "")), MAX_RETRY_WAIT_SECONDS)
    except ValueError:
        return 0.5 * 2 ** (http_try - 1)


def _reply_json(spec: ProviderSpec, model_name: str, response) -> dict:
    """The JSON body of a 200 reply; ValueError if it is not JSON."""
    try:
        return response.json()
    except ValueError as error:
        raise ValueError(f"{spec.label} returned invalid JSON for {model_name}: {error}") from error


def _post(spec: ProviderSpec, model_name: str, payload: dict, options: CallOptions) -> dict:
    """POST payload to the provider through the call log, retrying transient HTTP errors.
    Returns the reply body; raises ProviderHTTPError for an error status that is not retried."""
    for http_try in range(1, MAX_HTTP_TRIES + 1):
        meta = _call_meta(spec, model_name, options, http_try)
        logger.debug(f"{spec.label} HTTP POST to {spec.url} for {model_name} (try {http_try}, timeout={options.timeout}s)")
        response, body = spec.send(Post(meta, spec.url, spec.headers(), payload, options.timeout), model_name)
        if response.status_code == 200:
            return body if body is not None else _reply_json(spec, model_name, response)
        if http_try < MAX_HTTP_TRIES and _should_retry(response):
            wait = _retry_wait(response, http_try)
            logger.warning(f"{spec.label} HTTP {response.status_code} for {model_name}; retrying in {wait:.1f}s")
            time.sleep(wait)
            continue
        detail = (body or {}).get("error") if body is not None else response.text
        raise ProviderHTTPError(f"{spec.label} returned HTTP {response.status_code} for {model_name}: "
                                f"{str(detail)[:500]}")


def _send(spec: ProviderSpec, model_name: str, prompt: str, options: CallOptions) -> ModelResponse:
    """Build the request for spec, send it through the call log, and parse the reply."""
    logger.debug(f"Model: {model_name}, Prompt length: {len(prompt)}, Temperature: {options.temperature}")
    return spec.parse(_post(spec, model_name, spec.payload(model_name, prompt, options.temperature), options))


def invoke_ollama(model_name: str, prompt: str, options: CallOptions) -> ModelResponse:
    """
    Invoke an Ollama model (e.g. "llama3.1:8b") via its HTTP API.

    Raises:
        TimeoutError: If the request times out
        ConnectionError: If cannot connect to Ollama
        ValueError: If Ollama returns something other than a generation
    """
    try:
        return _send(OLLAMA, model_name, prompt, options)
    except ConnectionError:
        logger.error(f"Cannot connect to Ollama at {OLLAMA_BASE_URL}")
        print_error("providers", f"Cannot connect to Ollama at {OLLAMA_BASE_URL}\nIs Ollama running? Try: ollama serve")
        raise


def invoke_openai(model_name: str, prompt: str, options: CallOptions) -> ModelResponse:
    """Invoke an OpenAI model (e.g. "gpt-4") via the Chat Completions API.
    Raises ValueError if OPENAI_API_KEY is not set. temperature None = model default."""
    return _send(OPENAI, model_name, prompt, options)


def invoke_anthropic(model_name: str, prompt: str, options: CallOptions) -> ModelResponse:
    """Invoke an Anthropic model (e.g. "claude-haiku-4-5") via the Messages API.
    Raises ValueError if ANTHROPIC_API_KEY is not set.

    options.temperature must be None: Claude models no longer accept sampling parameters
    (see _anthropic_payload). A value is refused loudly rather than dropped, so a run
    can never be labelled with a temperature the model did not use.
    """
    if options.temperature is not None:
        raise ValueError(
            f"Anthropic model {model_name} cannot be sent temperature={options.temperature}: the Anthropic API "
            "rejects temperature on every Claude model (API version 2026-10-21). "
            "Set \"supports_temperature\": false for \"anthropic\" in models.json.")
    return _send(ANTHROPIC, model_name, prompt, options)


# models.json provider section -> provider callable (see get_provider)
PROVIDER_FUNCTIONS = {"ollama": invoke_ollama, "openai": invoke_openai, "anthropic": invoke_anthropic}


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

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


def generate(model_name: str, prompt: str, provider=None, options: Optional[CallOptions] = None) -> ModelResponse:
    """
    Invoke LLM with prompt and return a ModelResponse: text, whether the response is
    complete (and why not), normalized token usage, the provider's raw usage/timings and
    the model that answered. Every HTTP request is recorded in the call log (MongoDB).

    The per-model timeout from models.json is used (default 600s) unless overridden by
    options.timeout; it applies to every provider. options.temperature is sent to every
    provider (None = the model's default). options.log_meta goes into the call-log records.

    Args:
        model_name: Name of the model to invoke
        prompt: Prompt text to send to the model
        provider: Optional pre-computed provider function
        options: CallOptions(timeout, temperature, log_meta); None = all defaults

    Raises:
        TimeoutError: If a request times out
        ConnectionError: If cannot reach model service
        ValueError: If API key missing or the reply is malformed
        ProviderHTTPError: If the provider answers with an HTTP error status
        call_log.CallLogUnavailable: If the call could not be recorded in MongoDB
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
        response = provider(model_name, prompt, CallOptions(timeout, options.temperature, options.log_meta))
        logger.info(f"Model response received ({len(response.text)} characters, usage {response.usage.to_dict()})")
        return response
    except KeyboardInterrupt:
        logger.warning("Generation interrupted by user")
        print_error("providers", "Generation cancelled by user")
        raise
    except Exception as e:
        _report_generation_failure(model_name, e)
        raise
