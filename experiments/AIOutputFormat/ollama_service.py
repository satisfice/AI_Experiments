#!/usr/bin/env python3
"""Make sure a local Ollama server is running, starting `ollama serve` if needed; and the
control requests experiment.py makes to Ollama (version, model description, digest, loaded
models, preloading a model). Generations go through providers.py and the call log instead.

Used by experiment.py before testing model access. The started server is fully
detached: it keeps running after experiment.py (or experiment_server.py) exits,
so later runs start quickly. Ollama unloads idle models from memory on its own.

Can also be run directly to check/start Ollama:
    python ollama_service.py [--url URL] [--wait SECONDS]
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable, Optional

DEFAULT_OLLAMA_URL = "http://localhost:11434"  # matches providers.invoke_ollama
DEFAULT_WAIT_SECONDS = 30
LOG_FILE = Path(__file__).resolve().parent / "ollama_serve.log"

# Default per-user install location on Windows, used when ollama is not on PATH.
WINDOWS_DEFAULT_EXE = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "ollama.exe"


def is_ollama_running(base_url: str = DEFAULT_OLLAMA_URL, timeout: float = 2.0) -> bool:
    """Return True if the Ollama server answers its /api/version endpoint."""
    try:
        with urllib.request.urlopen(f"{base_url}/api/version", timeout=timeout) as response:
            return response.status == 200
    except (urllib.error.URLError, OSError, ValueError):
        return False


# ---------------------------------------------------------------------------
# Control requests: describing and loading models (not generations, so not call-logged)
# ---------------------------------------------------------------------------

def _get_json(path: str, base_url: str = DEFAULT_OLLAMA_URL, timeout: float = 30) -> dict:
    with urllib.request.urlopen(f"{base_url}{path}", timeout=timeout) as response:
        return json.loads(response.read())


def _post_json(path: str, payload: dict, base_url: str = DEFAULT_OLLAMA_URL, timeout: float = 30) -> dict:
    req = urllib.request.Request(f"{base_url}{path}", data=json.dumps(payload).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.loads(response.read())


def ollama_version(base_url: str = DEFAULT_OLLAMA_URL) -> Optional[str]:
    """The Ollama server's version, e.g. "0.34.0"; None if it does not answer."""
    try:
        return _get_json("/api/version", base_url, timeout=5).get("version")
    except (urllib.error.URLError, OSError, ValueError):
        return None


def ollama_show(model_name: str, base_url: str = DEFAULT_OLLAMA_URL) -> dict:
    """/api/show for an installed model: capabilities, model_info, parameters, details.
    Raises urllib.error.HTTPError (404) if the model is not installed."""
    return _post_json("/api/show", {"model": model_name}, base_url)


def ollama_digest(model_name: str, base_url: str = DEFAULT_OLLAMA_URL) -> Optional[str]:
    """The installed model's digest (from /api/tags), which changes when a tag such as
    :latest is pulled again; None if not found."""
    for model in _get_json("/api/tags", base_url, timeout=10).get("models", []):
        if model.get("name") == model_name or model.get("model") == model_name:
            return model.get("digest")
    return None


def ollama_loaded(model_name: str, base_url: str = DEFAULT_OLLAMA_URL) -> Optional[dict]:
    """The /api/ps entry of a loaded model (size, size_vram, context_length), or None."""
    for model in _get_json("/api/ps", base_url, timeout=10).get("models", []):
        if model.get("name") == model_name or model.get("model") == model_name:
            return model
    return None


def preload_model(model_name: str, options: dict, timeout: float, base_url: str = DEFAULT_OLLAMA_URL) -> float:
    """Load a model with these options (num_ctx must match the trials', or Ollama reloads it
    for the first trial) without generating anything. Returns the seconds it took."""
    start = time.monotonic()
    _post_json("/api/generate", {"model": model_name, "prompt": "", "stream": False, "options": options},
               base_url, timeout)
    return round(time.monotonic() - start, 2)


def modelfile_parameters(show: dict) -> dict:
    """The model's built-in sampling defaults from /api/show "parameters" ("temperature 0.6\\n
    top_k 20 ..."): name -> value (a list when a name repeats, e.g. stop). Numbers are parsed."""
    params: dict = {}
    for line in (show.get("parameters") or "").splitlines():
        name, _, raw = line.strip().partition(" ")
        if not name:
            continue
        value = _number_or_text(raw.strip())
        if name in params:
            params[name] = (params[name] if isinstance(params[name], list) else [params[name]]) + [value]
        else:
            params[name] = value
    return params


def _number_or_text(raw: str):
    try:
        return float(raw) if "." in raw else int(raw)
    except ValueError:
        return raw.strip('"')


def find_ollama_executable() -> Optional[Path]:
    """Locate ollama.exe / ollama: PATH first, then the default Windows install folder."""
    on_path = shutil.which("ollama")
    if on_path:
        return Path(on_path)
    if WINDOWS_DEFAULT_EXE.is_file():
        return WINDOWS_DEFAULT_EXE
    return None


def _detached_popen_kwargs() -> dict:
    """Process options so `ollama serve` has no window and outlives its parent."""
    if os.name == "nt":
        flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
        return {"creationflags": flags}
    return {"start_new_session": True}


def start_ollama_serve(executable: Path) -> subprocess.Popen:
    """Launch `ollama serve` in the background, appending its output to LOG_FILE."""
    with open(LOG_FILE, "a", encoding="utf-8") as log:
        log.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} starting: {executable} serve ===\n")
        log.flush()
        return subprocess.Popen(
            [str(executable), "serve"],
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            close_fds=True,
            **_detached_popen_kwargs(),
        )


def _wait_until_ready(process: subprocess.Popen, base_url: str, wait_seconds: float,
                      echo: Callable[[str], None]) -> bool:
    """Poll until Ollama answers, the process exits, or wait_seconds elapse."""
    start = time.monotonic()
    while time.monotonic() - start < wait_seconds:
        if is_ollama_running(base_url, timeout=1.0):
            echo(f"Ollama is ready after {time.monotonic() - start:.1f}s (PID {process.pid}; left running).")
            return True
        if process.poll() is not None:
            echo(f"ollama serve exited with code {process.returncode} before becoming ready. See {LOG_FILE}")
            return False
        time.sleep(0.5)
    echo(f"Ollama did not respond at {base_url} within {wait_seconds:.0f}s. See {LOG_FILE}")
    return False


def ensure_ollama_running(base_url: str = DEFAULT_OLLAMA_URL, wait_seconds: float = DEFAULT_WAIT_SECONDS,
                          echo: Callable[[str], None] = print) -> bool:
    """Return True if Ollama is (now) running at base_url, starting `ollama serve` if needed.

    echo receives human-readable progress and error messages.
    """
    if is_ollama_running(base_url):
        echo(f"Ollama is already running at {base_url}.")
        return True

    executable = find_ollama_executable()
    if executable is None:
        echo(f"Ollama is not running at {base_url} and no ollama executable was found "
             f"(searched PATH and {WINDOWS_DEFAULT_EXE}). Install it from https://ollama.com")
        return False

    echo(f"Ollama is not running at {base_url}; starting: {executable} serve (log: {LOG_FILE.name})")
    try:
        process = start_ollama_serve(executable)
    except OSError as e:
        echo(f"Could not start {executable}: {e}")
        return False
    return _wait_until_ready(process, base_url, wait_seconds, echo)


def main() -> int:
    """CLI: check for Ollama and start it if needed. Exit code 0 if running, 1 otherwise."""
    parser = argparse.ArgumentParser(description="Check that Ollama is running; start `ollama serve` if not.")
    parser.add_argument("--url", default=DEFAULT_OLLAMA_URL, help=f"Ollama base URL (default {DEFAULT_OLLAMA_URL})")
    parser.add_argument("--wait", type=float, default=DEFAULT_WAIT_SECONDS,
                        help=f"Seconds to wait for startup (default {DEFAULT_WAIT_SECONDS})")
    args = parser.parse_args()
    return 0 if ensure_ollama_running(args.url, args.wait) else 1


if __name__ == "__main__":
    sys.exit(main())
