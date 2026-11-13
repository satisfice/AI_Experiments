"""
HTTP Request Logger with Caching and MongoDB Storage

This module is meant to support API testing by providing a wrapper
around the requests library that logs HTTP requests and responses
to MongoDB while supporting VCR-style caching for when you need to
develop and debug the test code without hitting the server so much.

Each request is logged with testing metadata, timing information, and response data.

The intent of the metadata is to allow you to trace your API calls back to the test
that generated them, and to provide context for why the call was made.

Dependencies:
    - requests: HTTP library
    - vcr: HTTP interaction recording/replay
    - pymongo: MongoDB driver
    - jsonpickle: JSON serialization for complex objects

Usage:

Since this is a wrapper around requests, you use it in much the same way,
but with additional parameters for logging and metadata.

Example:
    Basic usage:
        >>> logger = loggedRequests("my_api_log", caching=True)
        >>> response = logger.logged_request(
        ...     meta={"purpose": "user_lookup"},
        ...     method="GET",
        ...     url="https://api.example.com/users/123"
        ... )

    With parameters:
        >>> response = logger.logged_request(
        ...     meta={"query": "search_users"},
        ...     method="POST",
        ...     url="https://api.example.com/search",
        ...     json={"query": "john doe"},
        ...     headers={"Authorization": "Bearer token123"}
        ... )

Author: James Bach
Created: 09/2025

Local copy for experiments/AIOutputFormat, taken from c:/code/logged_requests and changed
2026-11-12 (Slop coded with the help of Claude Opus 5.5):
    - Credential headers (SECRET_HEADERS) are replaced with "[REDACTED]" in what is logged:
      the logged kwargs and the request inside the pickled response object. The request
      actually sent is unchanged.
    - If the MongoDB insert fails, the exception carries the HTTP response as
      `unlogged_response`, so a caller can still save a response it has paid for.
    - The record-building code shared by the live and VCR paths is in one method (_log), and
      the VCR setup shared by __init__, stop_caching and start_caching in another (_set_caching).
    - Removed an unused import (statistics.mode).
    - logResponse and mongo_uri are keyword-only options (**options), with the same defaults;
      an unknown keyword raises TypeError as before.
    - logged_stream: streaming requests, logged after the caller has read the stream.
"""

import requests
import time
from dataclasses import dataclass
from datetime import datetime, timezone
import vcr
from pymongo import MongoClient
import jsonpickle

# Request headers that carry credentials; never written to the log (compared lowercase).
SECRET_HEADERS = {"authorization", "proxy-authorization", "x-api-key", "api-key", "cookie"}
REDACTED = "[REDACTED]"


def _redacted_headers(headers):
    """Copy of a headers mapping with every SECRET_HEADERS value replaced by REDACTED."""
    return {name: (REDACTED if name.lower() in SECRET_HEADERS else value) for name, value in headers.items()}


def _redacted_kwargs(kwargs):
    """Copy of requests.request() keyword arguments that is safe to log (headers redacted)."""
    if not kwargs.get("headers"):
        return kwargs
    return {**kwargs, "headers": _redacted_headers(kwargs["headers"])}


def _redact_sent_request(res):
    """Blank the credential headers on res.request (the request already sent, kept on the
    response object) so the pickled response object holds no secrets."""
    sent_headers = res.request.headers if res.request is not None else {}
    for name in list(sent_headers):
        if name.lower() in SECRET_HEADERS:
            sent_headers[name] = REDACTED


@dataclass
class _Exchange:
    """One request and how it went, as recorded in the log."""
    meta: dict
    method: str
    url: str
    kwargs: dict
    started: datetime = None      # UTC start time
    seconds: float = 0.0          # request duration
    cache: str = "LIVE_DATA"      # "LIVE_DATA" or "FROM_CACHE"

    def send(self):
        """Send the request with requests.request, timing it; returns the response."""
        self.started = datetime.now(timezone.utc)
        start_time = time.perf_counter()
        res = requests.request(self.method, self.url, **self.kwargs)
        self.seconds = time.perf_counter() - start_time
        return res


class loggedRequests:
    """
    A request logger that combines HTTP caching with MongoDB logging.

    This class wraps HTTP requests with automatic logging to MongoDB and
    optional VCR-based caching for replay during testing and development.
    Each request is logged with metadata, timing information, and response data.

    Attributes:
        cassette_name (str): Name for the VCR cassette file
        logResponse (bool): Whether to log full response objects
        caching (str): VCR caching mode ('all' or 'new_episodes')
        client (MongoClient): MongoDB client connection
        db: MongoDB database reference
        col: MongoDB collection for this log
        my_vcr (VCR): VCR instance for HTTP caching
    """

    def __init__(self, logName="log", vcrmode=True, caching=False, **options):
        """
        Initialize the logged requests handler.

        (Local copy: logResponse and mongo_uri are taken as keyword options, so the constructor
        has fewer positional parameters; calls that pass them by keyword are unchanged.)

        Args:
            logName (str, optional): Name for the log collection and cassette file.
                                   Used as MongoDB collection name and VCR cassette name.
                                   Defaults to "log".
            caching (bool, optional): Enable VCR caching. If False, records all requests.
                                    If True, only records new requests. Defaults to False.
            logResponse (bool, optional): Whether to serialize and store full response
                                        objects. If False, it nevertheless stores metadata,
                                        request information and response content.
                                        Defaults to True.
            mongo_uri (str, optional): MongoDB connection URI. Defaults to "mongodb://localhost:27017/".

        Note:
            Requires MongoDB running on localhost:27017
            Creates VCR cassettes in 'fixtures/cassettes' directory
        """
        unknown = set(options) - {"logResponse", "mongo_uri"}
        if unknown:
            raise TypeError(f"loggedRequests() got unexpected keyword argument(s): {', '.join(sorted(unknown))}")
        self.cassette_name=logName
        self.logResponse=options.get("logResponse", True)
        self.logging=True
        self.vcrmode=vcrmode

        self.client = MongoClient(options.get("mongo_uri", "mongodb://localhost:27017/"))
        self.db = self.client.HTTP_logging
        self.col = self.db[logName]

        self._set_caching("new_episodes" if caching else "all")

    def _set_caching(self, record_mode):
        """Set the VCR record mode ('all' = always live, 'new_episodes' = replay what is
        recorded) and build the VCR instance for it."""
        self.caching = record_mode
        self.my_vcr = vcr.VCR(
            serializer='json',
            cassette_library_dir='fixtures/cassettes',
            record_mode=self.caching,
            match_on=['uri', 'method', 'headers', 'body'],
        )

    def stop_logging(self):
        """
        Disable logging of requests.

        After calling this method, subsequent calls to logged_request()
        will not log any data to MongoDB, but will still perform the HTTP request.

        Note:
            This does not affect VCR caching behavior.
        """
        self.logging=False

    def start_logging(self):
        """
        Enable logging of requests.

        After calling this method, subsequent calls to logged_request()
        will log data to MongoDB as usual.

        Note:
            This does not affect VCR caching behavior.
        """
        self.logging=True

    def stop_caching(self):
        """
        Disable VCR caching.

        After calling this method, subsequent calls to logged_request()
        will always perform live HTTP requests and will not use cached responses.

        Note:
            This does not affect logging behavior.
        """
        self._set_caching("all")

    def start_caching(self):
        """
        Enable VCR caching.

        After calling this method, subsequent calls to logged_request()
        will use cached responses when available and only record new requests.

        Note:
            This does not affect logging behavior.
        """
        self._set_caching("new_episodes")

    def logged_request(self, meta, method, url, **kwargs):
        """
        Execute an HTTP request with logging and optional caching.

        This method performs an HTTP request using the requests library while
        automatically logging all request details, response information, and
        timing data to MongoDB. It also supports VCR-based caching for
        development and testing purposes.

        Args:
            meta (dict): Custom metadata to associate with this request.
                        This can include any contextual information like
                        request purpose, user ID, operation type, etc.
            method (str): HTTP method (GET, POST, PUT, DELETE, etc.)
            url (str): Target URL for the request
            **kwargs: Additional keyword arguments passed to requests.request().
                     Common options include:
                     - headers (dict): HTTP headers
                     - json (dict): JSON data to send in request body
                     - data (dict/str): Form data or raw body content
                     - params (dict): URL query parameters
                     - timeout (int/float): Request timeout in seconds

        Returns:
            requests.Response: The HTTP response object from requests library

        Raises:
            requests.exceptions.RequestException: For HTTP-related errors
            pymongo.errors.PyMongoError: For MongoDB logging errors; the exception's
                        `unlogged_response` attribute holds the HTTP response

        Example:
            >>> logger = loggedRequests("api_calls")
            >>> response = logger.logged_request(
            ...     meta={"user_id": 123, "action": "profile_update"},
            ...     method="POST",
            ...     url="https://api.example.com/users/123",
            ...     json={"name": "John Doe"},
            ...     headers={"Authorization": "Bearer token"}
            ... )
            >>> print(response.status_code)
            200

        Note:
            - MongoDB document includes both metadata and response content
            - VCR caching behavior depends on initialization settings
            - Response serialization can be disabled via logResponse parameter
            - Logs whether or not response was served from cache
            - Credential headers are logged as "[REDACTED]" (see SECRET_HEADERS)
        """
        exchange = _Exchange(meta, method, url, kwargs)
        if self.vcrmode==False:
            res = exchange.send()
            self._log(res, exchange)
            return res
        else:
            with self.my_vcr.use_cassette(self.cassette_name) as cassette:
                res = exchange.send()
                exchange.cache = "FROM_CACHE" if cassette.play_count > 0 else "LIVE_DATA"
                self._log(res, exchange)
                return res

    def logged_stream(self, meta, url, consume, **kwargs):
        """Send a streaming request (method kwargs["method"], default POST), let
        consume(response) read the stream (it may stop early, for example at a time limit),
        then log one document whose content is what consume returned. Returns
        (response, content). Live requests only (no VCR).

        Added in the local copy: logged_request cannot be used for streams, because logging
        reads the whole body before the caller sees the response."""
        method = kwargs.pop("method", "POST")
        exchange = _Exchange(meta, method, url, {**kwargs, "stream": True})
        start_time = time.perf_counter()
        res = exchange.send()
        try:
            content = consume(res)
        finally:
            res.close()
            # The body is stored as content; mark it read so pickling the response object
            # does not try to read a closed (possibly part-read) stream.
            res._content, res._content_consumed = b"", True
        exchange.seconds = time.perf_counter() - start_time
        self._log(res, exchange, content)
        return res, content

    def _log(self, res, exchange, content=None):
        """Insert one {"metadata", "content"} document for a completed request (if logging is on).
        content is the body to store; None means the response's JSON (or text).

        Credential headers are redacted first. If the insert fails, the response is attached
        to the exception as `unlogged_response` before it propagates."""
        if not self.logging:
            return
        _redact_sent_request(res)
        resObject = jsonpickle.encode(res) if self.logResponse else {"logged_response":"not logged"}
        if content is not None:
            save_content = content
        else:
            try:
                save_content = res.json()
            except Exception:
                save_content = res.text
        save_meta = {"meta":exchange.meta,"url":exchange.url ,"start_time":exchange.started.strftime("%a, %d %b %Y %H:%M:%S %Z"), "response_time":res.headers.get("Date","N/A"), "method":exchange.method, "kwargs":_redacted_kwargs(exchange.kwargs), "response_code":res.status_code, "duration":f"{exchange.seconds:.2f} seconds", "liveness":exchange.cache, "response_object":resObject}
        try:
            self.col.insert_one({"metadata":save_meta,"content":save_content})
        except Exception as error:
            error.unlogged_response = res
            raise
