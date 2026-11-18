# Configuration and constants

import copy
import os
import json
import re
from typing import Optional


def load_formats_config():
    """Load format configuration from formats.json."""
    config_path = os.path.join(os.path.dirname(__file__), 'formats.json')
    with open(config_path, 'r', encoding='utf-8') as f:
        return json.load(f)


# Temperature was not sent to the APIs before this date: tNN files written earlier ran at the
# model's default temperature whatever their name says (set_report.py warns about such trials).
TEMPERATURE_FIX_DATE = "2026-11-05"

# Load format extensions and valid formats from formats.json
_formats_config = load_formats_config()
FORMAT_EXTENSIONS = {fmt: info['extension'] for fmt, info in _formats_config.items()}
VALID_FORMATS = list(FORMAT_EXTENSIONS.keys())

# Model name -> the form used in output filenames. Hyphens must go (filenames are split on
# '-'). Since 2026-11-13 the tag separator ':' and namespace '/' become '_' instead of being
# removed, so qwen3:14b (qwen3_14b) and qwen3.1:4b (qwen31_4b) no longer share a name.
FILENAME_REPLACEMENTS = {':': '_', '/': '_', '\\': '_', '.': '', '-': ''}
# The rule before 2026-11-13 (every one of these removed); older output files use it.
LEGACY_FILENAME_REPLACEMENTS = {'.': '', ':': '', '/': '', '\\': '', '-': ''}


def _replace_all(name: str, replacements: dict) -> str:
    for char, replacement in replacements.items():
        name = name.replace(char, replacement)
    return name


def sanitize_model_name(model_name: str) -> str:
    """Model name as it appears in output filenames, e.g. 'qwen3:8b' -> 'qwen3_8b'."""
    return _replace_all(model_name, FILENAME_REPLACEMENTS)


def legacy_sanitized_name(model_name: str) -> str:
    """Filename form used before 2026-11-13, e.g. 'qwen3:8b' -> 'qwen38b'."""
    return _replace_all(model_name, LEGACY_FILENAME_REPLACEMENTS)


def sanitized_name_collisions() -> list:
    """Groups of configured model names (any provider) that share a filename form; their
    outputs could not be told apart. Empty when there are none."""
    by_name: dict = {}
    for provider_config in load_models_config().values():
        for shortcut, entry in provider_config.get('models', {}).items():
            full_name = entry.get('name', shortcut) if isinstance(entry, dict) else entry
            by_name.setdefault(sanitize_model_name(full_name), set()).add(full_name)
    return [sorted(names) for names in by_name.values() if len(names) > 1]


SETTINGS_KEY = "settings"         # models.json section for run-wide settings; every other top-level key is a provider
# Used when models.json has no settings.max_output_tokens: OpenAI's recommendation for reasoning
# models ("reserving at least 25,000 tokens for reasoning and outputs"), which is also within
# Anthropic's recommended range (about 16,000 non-streaming to 64,000 streaming).
DEFAULT_MAX_OUTPUT_TOKENS = 25000
DEFAULT_LOCAL_TIME_LIMIT_SECONDS = 60   # settings.local_time_limit_seconds: when a local reply is cut off
NUM_CTX_MARGIN = 2048                   # default num_ctx = output cap + this, for the prompt


MODELS_FILE = os.path.join(os.path.dirname(__file__), 'models.json')
_frozen_models_file: Optional[dict] = None   # set by freeze_models_file (experiment.py runs)


def _read_models_file() -> dict:
    with open(MODELS_FILE, 'r', encoding='utf-8') as f:
        return json.load(f)


def freeze_models_file() -> None:
    """Read models.json once and use that copy for the rest of this process, so editing the
    file during an experiment run cannot change a model's settings partway through. Long-running
    tools (experiment_server.py, color_picker.py) do not freeze, and see edits at once."""
    global _frozen_models_file
    _frozen_models_file = _read_models_file()


def load_models_file() -> dict:
    """Whole models.json, including the "settings" section (the frozen copy if
    freeze_models_file was called). For tools that write the file back."""
    if _frozen_models_file is not None:
        return copy.deepcopy(_frozen_models_file)
    return _read_models_file()


def load_models_config() -> dict:
    """Provider sections of models.json ({provider: {supports_temperature, models}}), without "settings"."""
    return {key: value for key, value in load_models_file().items() if key != SETTINGS_KEY}


def _settings() -> dict:
    return load_models_file().get(SETTINGS_KEY, {})


def get_max_output_tokens(model_identifier: Optional[str] = None) -> int:
    """
    Output-token cap for a model: its own "max_output_tokens" in models.json (for a model
    whose maximum is below the shared cap, e.g. gpt-4o-mini's 16,384), else the shared
    settings.max_output_tokens (default DEFAULT_MAX_OUTPUT_TOKENS).

    Sent as Ollama options.num_predict, OpenAI max_completion_tokens and Anthropic
    max_tokens. Thinking/reasoning tokens count against it on every provider.
    """
    shared = _settings().get('max_output_tokens', DEFAULT_MAX_OUTPUT_TOKENS)
    if model_identifier is None:
        return shared
    return (find_model_entry(model_identifier) or {}).get('max_output_tokens', shared)


def get_local_time_limit(model_identifier: str) -> int:
    """Seconds of generation after which a local (Ollama) reply is cut off and saved as
    incomplete ("time-limit"): the model's "time_limit_seconds", else
    settings.local_time_limit_seconds (default 60). Model loading does not count."""
    shared = _settings().get('local_time_limit_seconds', DEFAULT_LOCAL_TIME_LIMIT_SECONDS)
    return (find_model_entry(model_identifier) or {}).get('time_limit_seconds', shared)


def get_model_num_ctx(model_identifier: str) -> int:
    """Context window (prompt + thinking + answer) to load a local model with: its "num_ctx"
    in models.json, else its output cap + NUM_CTX_MARGIN. Ollama's own default (4,096) is
    far below the output cap, so it is always sent."""
    entry = find_model_entry(model_identifier) or {}
    return entry.get('num_ctx', get_max_output_tokens(model_identifier) + NUM_CTX_MARGIN)


def get_model_think(model_identifier: str):
    """Thinking setting sent to a local model: its "think" in models.json (true/false, or
    "low"/"medium"/"high" for models such as gpt-oss), or None to send none."""
    return (find_model_entry(model_identifier) or {}).get('think')


def get_model_provider(model_identifier: str) -> Optional[str]:
    """The models.json provider section ("ollama", "openai", "anthropic") a model is listed
    under (any identifier form), or None if it is not configured."""
    for provider, provider_config in load_models_config().items():
        for shortcut, model_entry in provider_config.get('models', {}).items():
            full_name = model_entry.get('name', '') if isinstance(model_entry, dict) else model_entry
            if _entry_matches(model_identifier, shortcut, full_name):
                return provider
    return None


def resolve_model_name(model_shortcut: str) -> str:
    """
    Resolve a model shortcut to its actual name.
    If shortcut not found, return as-is (assume it's already the actual name).
    """
    config = load_models_config()

    # Search all providers for the shortcut
    for provider, provider_config in config.items():
        if 'models' in provider_config and model_shortcut in provider_config['models']:
            model_entry = provider_config['models'][model_shortcut]
            # Handle both old string format and new dict format
            if isinstance(model_entry, dict):
                return model_entry.get('name', model_shortcut)
            else:
                return model_entry

    # If not found, return as-is
    return model_shortcut


def _entry_matches(model_identifier: str, shortcut: str, full_name: str) -> bool:
    """True if model_identifier is the shortcut, the full name, or the filename form of the
    full name (current or pre-2026-11-13 rule, so older output files still match)."""
    return model_identifier in (shortcut, full_name, sanitize_model_name(full_name), legacy_sanitized_name(full_name))


def find_model_entry(model_identifier: str) -> Optional[dict]:
    """
    Find a model's models.json entry by shortcut, full name, or sanitized filename name.

    The sanitized name is the full model name with punctuation stripped, which is
    how models appear in result filenames (e.g. 'gpt41nano20250414' for
    'gpt-4.1-nano-2025-04-14'). Accepting all three forms means adding a setting
    to a model's entry in models.json is sufficient -- no other code needs to change.

    Returns the entry dict ({} for an old-style string entry, which has no
    settings), or None if the model is not configured.
    """
    for provider_config in load_models_config().values():
        for shortcut, model_entry in provider_config.get('models', {}).items():
            full_name = model_entry.get('name', '') if isinstance(model_entry, dict) else model_entry
            if _entry_matches(model_identifier, shortcut, full_name):
                return model_entry if isinstance(model_entry, dict) else {}
    return None


def get_model_color(model_identifier: str) -> str:
    """Hex color for a model (any identifier form); '#999999' (gray) if not configured."""
    return (find_model_entry(model_identifier) or {}).get('color', '#999999')


def get_model_timeout(model_identifier: str, default: int = 600) -> int:
    """Timeout in seconds for a model (any identifier form): its timeout_seconds, else default."""
    return (find_model_entry(model_identifier) or {}).get('timeout_seconds', default)


def get_model_effort(model_identifier: str) -> Optional[str]:
    """
    Thinking effort for a model (any identifier form): its "effort" setting in
    models.json ('low' ... 'max'), or None to send no effort.

    Only set it for models that accept output_config.effort (Claude 4.6 and later);
    Claude Haiku 4.5 rejects the parameter.
    """
    return (find_model_entry(model_identifier) or {}).get('effort')


def get_all_models_with_colors() -> dict:
    """
    Get all models with their colors grouped by provider.
    Returns: {provider: {shortcut: {name, color, supports_temp}}}
    """
    config = load_models_config()
    result = {}

    for provider, provider_config in config.items():
        result[provider] = {}
        supports_temp = provider_config.get('supports_temperature', True)

        if 'models' in provider_config:
            for shortcut, model_entry in provider_config['models'].items():
                if isinstance(model_entry, dict):
                    result[provider][shortcut] = {
                        'name': model_entry.get('name', shortcut),
                        'color': model_entry.get('color', '#999999'),
                        'supports_temperature': supports_temp
                    }
                else:
                    # Old format
                    result[provider][shortcut] = {
                        'name': model_entry,
                        'color': '#999999',
                        'supports_temperature': supports_temp
                    }

    return result


def _is_retired(model_entry) -> bool:
    """True for a models.json entry marked "retired": true (the provider no longer serves it)."""
    return isinstance(model_entry, dict) and model_entry.get('retired', False)


def get_available_models() -> dict:
    """
    Model shortcuts that can be run, grouped by provider: {provider: {shortcut: entry}}.

    Retired models are left out, so the runner and web front-end no longer offer them.
    Their entries stay in models.json so reports of existing results still find their
    color and temperature support (get_model_color, model_supports_temperature).
    """
    models = {}
    for provider, provider_config in load_models_config().items():
        if 'models' in provider_config:
            models[provider] = {shortcut: entry for shortcut, entry in provider_config['models'].items()
                                if not _is_retired(entry)}
    return models


def get_format_instruction(format_type: str, hardness: str = 'soft') -> str:
    """
    Get the prompt instruction for a specific format.
    Reads the 'soft' or 'hard' key from formats.json.
    Returns the instruction string to append to prompts.
    """
    if format_type in _formats_config:
        fmt_info = _formats_config[format_type]
        if hardness in fmt_info:
            return fmt_info[hardness]
        # Fallback to the other hardness level if requested one missing
        other_hardness = 'hard' if hardness == 'soft' else 'soft'
        if other_hardness in fmt_info:
            return fmt_info[other_hardness]
        # Legacy fallback for old 'prompt' key if it exists
        if 'prompt' in fmt_info:
            return fmt_info['prompt']
    # Generic fallback
    return f"Return the results in {format_type} format"


def model_supports_temperature(model_name: str) -> bool:
    """
    Determine if a model supports temperature parameter.
    Reads from models.json provider configuration.
    """
    provider = get_model_provider(model_name)  # shortcut, full name or sanitized filename name
    if provider is None:
        return True  # not configured: assume it takes a temperature (as before)
    return load_models_config()[provider].get('supports_temperature', True)


def parse_temperature(temp_str: str) -> tuple:
    """
    Parse temperature from 2-digit string format (00-20).
    Returns (temperature_value, filename_component).
    Example: "14" -> (1.4, "14")
    """
    if temp_str is None:
        return None, None
    # Every error below is raised with its own message. (Until 2026-11-13 a catch-all wrapper
    # re-labelled the "contains spaces" message "Invalid temperature: ...", because it looked
    # for the text "contain spaces".)
    if ' ' in temp_str:  # a common mistake: several values in one -t
        raise ValueError(f"Temperature '{temp_str}' contains spaces. To specify multiple temperatures, use "
                         f"separate -t flags. Example: -t 01 -t 04 -t 08  (not -t '01 04 08')")
    if not temp_str.lstrip('-').isdigit():
        raise ValueError(f"Temperature '{temp_str}' must be numeric (00-20). "
                         f"Use 2-digit format: 00 for 0.0, 05 for 0.5, 10 for 1.0, etc.")
    temp_int = int(temp_str)
    if temp_int < 0 or temp_int > 20:
        raise ValueError(f"Temperature must be 00-20, got {temp_str}")
    return temp_int / 10.0, f"{temp_int:02d}"


# A trailing release date YYYYMMDD (2000-2099), with an optional hyphen before it.
_DATE_STAMP_RE = re.compile(r'-?20\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])$')


def abbreviate_model_name(model_name):
    """
    Remove a trailing release date from a model name, for display and as the model key in
    summaries (_quality.json). Only the 8-digit date goes, so a version number written just
    before it is kept.
    E.g., 'claude-3-5-haiku-20241022' -> 'claude-3-5-haiku'
    E.g., 'gpt41nano20250414' -> 'gpt41nano'
    E.g., 'claudehaiku4520251001' -> 'claudehaiku45'
    Before 2026-11-16 every trailing run of 8 or more digits was removed, which also
    removed the version ('claudehaiku'); see legacy_abbreviated_model_name.
    """
    return _DATE_STAMP_RE.sub('', model_name)


def legacy_abbreviated_model_name(model_name):
    """The abbreviation used before 2026-11-16 (every trailing run of 8+ digits removed,
    'claudehaiku4520251001' -> 'claudehaiku'); summaries written then use it as model key."""
    return re.sub(r'-?\d{8,}$', '', model_name)


def summary_model_keys(model_name):
    """The model keys a summary (_quality.json) may use for this model, current form first:
    readers try them in order, so summaries written before 2026-11-16 are still read."""
    keys = [abbreviate_model_name(model_name)]
    legacy = legacy_abbreviated_model_name(model_name)
    return keys if legacy in keys else keys + [legacy]
