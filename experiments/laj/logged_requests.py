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
"""

from statistics import mode
import requests
import time
from datetime import datetime, timezone
import vcr
from pymongo import MongoClient
import jsonpickle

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

    def __init__(self, logName="log", vcrmode=True, caching=False, logResponse=True, mongo_uri="mongodb://localhost:27017/"):
        """
        Initialize the logged requests handler.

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
        self.cassette_name=logName
        self.logResponse=logResponse
        self.logging=True
        self.vcrmode=vcrmode

        if caching == False:
            self.caching="all"
        else:
            self.caching="new_episodes"

        self.client = MongoClient(mongo_uri)
        self.db = self.client.HTTP_logging
        self.col = self.db[logName]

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
        self.caching="all"
        self.my_vcr = vcr.VCR(
            serializer='json',
            cassette_library_dir='fixtures/cassettes',
            record_mode=self.caching,
            match_on=['uri', 'method', 'headers', 'body'],
        )  

    def start_caching(self):
        """
        Enable VCR caching.

        After calling this method, subsequent calls to logged_request()
        will use cached responses when available and only record new requests.

        Note:
            This does not affect logging behavior.
        """
        self.caching="new_episodes"
        self.my_vcr = vcr.VCR(
            serializer='json',
            cassette_library_dir='fixtures/cassettes',
            record_mode=self.caching,
            match_on=['uri', 'method', 'headers', 'body'],
        ) 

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
            pymongo.errors.PyMongoError: For MongoDB logging errors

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
        """
        if self.vcrmode==False:
            nice_start_time = datetime.now(timezone.utc)
            start_time = time.perf_counter()

            res = requests.request(method, url, **kwargs)

            end_time = time.perf_counter()
            resObject = jsonpickle.encode(res) if self.logResponse else {"logged_response":"not logged"}
            try:
                save_content = res.json()
            except:
                save_content = res.text
            cache = "LIVE_DATA"
            save_meta = {"meta":meta,"url":url ,"start_time":nice_start_time.strftime("%a, %d %b %Y %H:%M:%S %Z"), "response_time":res.headers.get("Date","N/A"), "method":method, "kwargs":kwargs, "response_code":res.status_code, "duration":f"{end_time-start_time:.2f} seconds", "liveness":cache, "response_object":resObject}
            if self.logging:
                self.col.insert_one({"metadata":save_meta,"content":save_content})
            return res
        else:
            with self.my_vcr.use_cassette(self.cassette_name) as cassette:
                nice_start_time = datetime.now(timezone.utc)
                start_time = time.perf_counter()

                res = requests.request(method, url, **kwargs)

                end_time = time.perf_counter()
                cache = "FROM_CACHE" if cassette.play_count > 0 else "LIVE_DATA"
                resObject = jsonpickle.encode(res) if self.logResponse else {"logged_response":"not logged"}
                save_meta = {"meta":meta,"url":url ,"start_time":nice_start_time.strftime("%a, %d %b %Y %H:%M:%S %Z"), "response_time":res.headers.get("Date","N/A"), "method":method, "kwargs":kwargs, "response_code":res.status_code, "duration":f"{end_time-start_time:.2f} seconds", "liveness":cache, "response_object":resObject}
                try:
                    save_content = res.json()
                except:
                    save_content = res.text
                if self.logging:
                    self.col.insert_one({"metadata":save_meta,"content":save_content})
                return res

