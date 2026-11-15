#!/usr/bin/env python3
"""The call log: every model API call, recorded in MongoDB through logged_requests.

logged_requests is installed into the virtual environment from its own repository (an
editable install of a clone beside AI_Experiments; see README.md, "The call log").

Each HTTP request to a model (Ollama, OpenAI, Anthropic) is sent with
logged_requests.loggedRequests, which stores one document per request in the
MongoDB collection HTTP_logging.<CALL_LOG_COLLECTION>:

    {"metadata": {"meta": <our call metadata>, "url", "start_time", "method",
                  "kwargs" (the request, credentials redacted), "response_code",
                  "duration" ("1.23 seconds"), "liveness", "response_object"},
     "content": <the provider's JSON reply, unchanged>}

<our call metadata> is built by experiment.py and providers.py: the run id, the output
file the call is for, the model, prompt, format, hardness, temperature, effort and
output-token cap, the attempt and HTTP try numbers, and the local send time.
A request that never got an HTTP response (timeout, connection failure) is recorded
by record_failed_call in the same shape, with response_code null and content null.

MongoDB is required: experiment.py refuses to start without it (ensure_call_log), and a
write failure mid-run raises CallLogUnavailable so the run stops instead of producing
outputs whose calls were not recorded.

Reading the log back is in call_records.py.
"""

import functools
import subprocess
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional, Tuple

import requests
from pymongo import MongoClient
from pymongo.errors import PyMongoError

import logged_requests
from logged_requests import loggedRequests

MONGO_URI = "mongodb://localhost:27017/"
MONGO_TIMEOUT_MS = 5000                    # give up on a MongoDB operation after 5 s
MONGO_SERVICE = "MongoDB"                  # Windows service that runs mongod
CALL_LOG_DATABASE = "HTTP_logging"         # fixed by logged_requests
CALL_LOG_COLLECTION = "AIOutputFormat"
TEST_ROUTINE = "AIOutputFormat"            # meta["testRoutine"] on every record from this project
STARTUP_WAIT_SECONDS = 20                  # how long to wait for MongoDB after starting the service


class CallLogUnavailable(RuntimeError):
    """MongoDB could not be reached or written. unlogged_response is the HTTP response whose
    record could not be written, if there was one; meta is that call's metadata."""

    def __init__(self, message: str, meta: Optional[dict] = None, unlogged_response=None):
        super().__init__(message)
        self.meta = meta or {}
        self.unlogged_response = unlogged_response


def _uri_with_timeout() -> str:
    """MONGO_URI with a short server-selection timeout, so a stopped server fails fast."""
    return f"{MONGO_URI}?serverSelectionTimeoutMS={MONGO_TIMEOUT_MS}"


_requests_logger: Optional[loggedRequests] = None


def new_requests_logger() -> loggedRequests:
    """A loggedRequests instance set up for the call log. VCR is off: every request goes to
    the live service. strict=True: a failed MongoDB write raises (with the HTTP response
    attached as unlogged_response) instead of only warning, so the run stops. Credential
    headers are redacted by logged_requests' default filter_headers."""
    return loggedRequests(logName=CALL_LOG_COLLECTION, vcrmode=False, caching=False, logResponse=True,
                          mongo_uri=MONGO_URI, strict=True, mongo_timeout_ms=MONGO_TIMEOUT_MS)


def requests_logger() -> loggedRequests:
    """The shared call-log loggedRequests instance (created on first use)."""
    global _requests_logger
    if _requests_logger is None:
        _requests_logger = new_requests_logger()
    return _requests_logger


def _git_output(folder: Path, *args: str) -> Optional[str]:
    """Output of a git command run in folder, or None if git fails or is not installed."""
    try:
        result = subprocess.run(["git", "-C", str(folder), *args], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


@functools.lru_cache(maxsize=None)
def logged_requests_version() -> dict:
    """Which logged_requests code records the calls: the folder it is loaded from and, when
    that folder is a git clone, its commit, branch and whether tracked files have
    uncommitted changes. Worked out once per process."""
    folder = Path(logged_requests.__file__).resolve().parent
    version = {"path": str(folder)}
    commit = _git_output(folder, "rev-parse", "HEAD")
    if commit:
        changes = _git_output(folder, "status", "--porcelain", "--untracked-files=no")
        version.update(commit=commit, branch=_git_output(folder, "rev-parse", "--abbrev-ref", "HEAD"),
                       modified=bool(changes))
    return version


def collection():
    """The call-log collection, HTTP_logging.<CALL_LOG_COLLECTION>."""
    return requests_logger().col


def mongo_error() -> Optional[str]:
    """None if MongoDB answers a ping at MONGO_URI, else the error text."""
    try:
        MongoClient(_uri_with_timeout()).admin.command("ping")
        return None
    except PyMongoError as error:
        return f"{type(error).__name__}: {error}"


def _start_mongo_service(echo: Callable[[str], None]) -> None:
    """Ask Windows to start the MongoDB service (needs the right to start services)."""
    echo(f"MongoDB is not answering at {MONGO_URI}; starting the Windows service '{MONGO_SERVICE}'...")
    try:
        result = subprocess.run(["sc", "start", MONGO_SERVICE], capture_output=True, text=True, timeout=30)
        last_line = (result.stdout.strip().splitlines() or [""])[-1].strip()
        echo(f"  sc start {MONGO_SERVICE}: exit code {result.returncode} {last_line}")
    except (OSError, subprocess.SubprocessError) as error:
        echo(f"  could not run 'sc start {MONGO_SERVICE}': {type(error).__name__}: {error}")


def _wait_for_mongo(echo: Callable[[str], None]) -> Optional[str]:
    """Ping MongoDB once a second for up to STARTUP_WAIT_SECONDS; None once it answers."""
    error = mongo_error()
    for waited in range(STARTUP_WAIT_SECONDS):
        if error is None:
            return None
        if waited % 5 == 0:
            echo(f"  waiting for MongoDB at {MONGO_URI} ({waited}s)...")
        time.sleep(1)
        error = mongo_error()
    return error


def ensure_call_log(echo: Callable[[str], None] = print) -> None:
    """Make sure MongoDB is up before any model is called; start its service if it is not.

    Raises CallLogUnavailable if MongoDB still does not answer, so nothing is run unrecorded."""
    if mongo_error() is None:
        echo(f"Call log: MongoDB at {MONGO_URI}, collection {CALL_LOG_DATABASE}.{CALL_LOG_COLLECTION}")
        return
    _start_mongo_service(echo)
    error = _wait_for_mongo(echo)
    if error is not None:
        raise CallLogUnavailable(
            f"MongoDB is not available at {MONGO_URI} ({error}). Every model call is recorded there, so "
            f"nothing was run. Start it (for example 'net start {MONGO_SERVICE}' in an administrator shell) "
            "and try again.")
    echo(f"Call log: MongoDB started; collection {CALL_LOG_DATABASE}.{CALL_LOG_COLLECTION}")


def now_iso() -> str:
    """Local wall-clock time with UTC offset, e.g. 2026-11-09T14:03:07.123-05:00."""
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


def record_run_conditions(meta: dict, conditions: dict) -> None:
    """Record one model's run conditions (see run_conditions.py) as a call-log document:
    metadata.meta = meta (purpose "run-conditions"), content = conditions."""
    try:
        collection().insert_one({"metadata": {"meta": meta}, "content": conditions})
    except PyMongoError as error:
        raise CallLogUnavailable(f"Could not record run conditions for {meta.get('model')} in MongoDB at "
                                 f"{MONGO_URI}: {error}", meta) from error


@dataclass
class Post:
    """One JSON POST to a model API, with the call-log metadata recorded for it."""
    meta: dict
    url: str
    headers: dict
    payload: dict
    timeout: float
    clock_start: float = field(default_factory=time.perf_counter)

    @property
    def elapsed(self) -> float:
        return time.perf_counter() - self.clock_start


def record_failed_call(post: Post, outcome: str, error: Exception) -> None:
    """Record a request that got no HTTP response (outcome "timeout" or "connection-error"),
    in the same document shape logged_requests uses, with response_code and content null and
    the time the request ran before it failed as its duration."""
    started = datetime.now(timezone.utc).strftime("%a, %d %b %Y %H:%M:%S %Z")
    document = {"metadata": {"meta": post.meta, "url": post.url, "start_time": started, "method": "POST",
                             "response_code": None, "duration": f"{post.elapsed:.2f} seconds", "outcome": outcome,
                             "error": f"{type(error).__name__}: {error}", "liveness": "LIVE_DATA"},
                "content": None}
    try:
        collection().insert_one(document)
    except PyMongoError as mongo_failure:
        raise CallLogUnavailable(f"Could not record a failed call to {post.url} in MongoDB at {MONGO_URI}: "
                                 f"{mongo_failure}", post.meta) from mongo_failure


def logged_post(post: Post) -> requests.Response:
    """Send post through logged_requests and return the response, whatever its status.
    Credentials in post.headers are redacted in the log.

    Raises TimeoutError or ConnectionError (after recording the failed call) when there is
    no HTTP response, and CallLogUnavailable when the record cannot be written."""
    return _recorded(post, lambda: requests_logger().logged_request(
        post.meta, "POST", post.url, headers=post.headers, json=post.payload, timeout=post.timeout))


def logged_stream_post(post: Post, consume: Callable) -> Tuple[requests.Response, object]:
    """Send post as a streaming request through logged_requests; consume(response) reads the
    stream (and may stop early) and returns the body to record. Returns (response, body).
    Errors as logged_post."""
    return _recorded(post, lambda: requests_logger().logged_stream(
        post.meta, post.url, consume, headers=post.headers, json=post.payload, timeout=post.timeout))


def _recorded(post: Post, send: Callable):
    """Run send() (a logged_requests call for post), turning a missing response into a recorded
    failed call plus TimeoutError/ConnectionError, and a MongoDB failure into CallLogUnavailable."""
    try:
        return send()
    except requests.Timeout as error:
        record_failed_call(post, "timeout", error)
        raise TimeoutError(f"No response from {post.url} within {post.timeout}s") from error
    except requests.ConnectionError as error:
        record_failed_call(post, "connection-error", error)
        raise ConnectionError(f"Cannot reach {post.url}: {error}") from error
    except PyMongoError as error:
        raise CallLogUnavailable(f"Could not write the call record for {post.url} to MongoDB at {MONGO_URI}: "
                                 f"{error}", post.meta, getattr(error, "unlogged_response", None)) from error
