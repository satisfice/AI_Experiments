#!/usr/bin/env python3
"""Tests for the call log: credential redaction in logged_requests, the HTTP layer in
providers.py (reply parsing, transient-error retries), reading records back in
call_records.py, and token_report's totals. No network or MongoDB is used.

Run (from experiments/AIOutputFormat):
    python -m unittest tests.test_call_log -v
"""

import json
import sys
import unittest
from pathlib import Path
from unittest import mock

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import call_records  # noqa: E402
import logged_requests  # noqa: E402
import providers  # noqa: E402
import token_report  # noqa: E402
from providers import CallOptions, Usage  # noqa: E402

SECRET = "sk-test-secret-123"


def http_response(status=200, body=None, headers=None, request_headers=None):
    """A requests.Response as the server would return it, with the request that was sent."""
    response = requests.Response()
    response.status_code = status
    response._content = json.dumps(body if body is not None else {}).encode("utf-8")
    response.headers.update(headers or {})
    response.url = "https://api.example.com/v1/messages"
    response.request = requests.Request("POST", response.url, headers=request_headers or {}, json={}).prepare()
    return response


class RedactionTests(unittest.TestCase):
    """Credentials never reach the log; the request sent is not changed."""

    def setUp(self):
        self.log = logged_requests.loggedRequests("test", vcrmode=False)  # MongoClient connects lazily
        self.log.col = mock.Mock()
        self.headers = {"x-api-key": SECRET, "Authorization": f"Bearer {SECRET}", "Content-Type": "application/json"}

    def tearDown(self):
        self.log.client.close()

    def send(self, response):
        with mock.patch.object(logged_requests.requests, "request", return_value=response) as sent:
            self.log.logged_request({"outputFile": "f"}, "POST", response.url, headers=self.headers, json={})
        return sent

    def test_logged_document_has_no_secret(self):
        sent = self.send(http_response(request_headers=self.headers))
        document = self.log.col.insert_one.call_args.args[0]
        self.assertNotIn(SECRET, json.dumps(document, default=str))
        self.assertEqual(logged_requests.REDACTED, document["metadata"]["kwargs"]["headers"]["x-api-key"])
        self.assertEqual("application/json", document["metadata"]["kwargs"]["headers"]["Content-Type"])
        self.assertEqual(SECRET, sent.call_args.kwargs["headers"]["x-api-key"], "the request sent must keep its key")

    def test_insert_failure_carries_the_response(self):
        response = http_response(body={"response": "cat"})
        self.log.col.insert_one.side_effect = RuntimeError("mongo down")
        with self.assertRaises(RuntimeError) as caught:
            self.send(response)
        self.assertIs(response, caught.exception.unlogged_response)


class ReplyParsingTests(unittest.TestCase):

    def test_anthropic_text_blocks_usage_and_served_model(self):
        body = {"model": "claude-opus-5-5-20261001", "stop_reason": "end_turn",
                "content": [{"type": "thinking", "thinking": "hmm"}, {"type": "text", "text": "cat\ndog"}],
                "usage": {"input_tokens": 10, "cache_read_input_tokens": 5, "cache_creation_input_tokens": 2,
                          "output_tokens": 40}}
        reply = providers.anthropic_response(body)
        self.assertEqual("cat\ndog", reply.text)
        self.assertTrue(reply.complete)
        self.assertEqual("claude-opus-5-5-20261001", reply.served_model)
        self.assertEqual(Usage(17, 40, None, 5, 2), reply.usage)

    def test_openai_refusal_is_empty_and_incomplete(self):
        body = {"model": "gpt-5", "choices": [{"message": {"content": None}, "finish_reason": "content_filter"}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 3,
                          "completion_tokens_details": {"reasoning_tokens": 1}}}
        reply = providers.openai_response(body)
        self.assertEqual(("", False, "content_filter"), (reply.text, reply.complete, reply.incomplete_reason))
        self.assertEqual(Usage(12, 3, 1, None), reply.usage)

    def test_ollama_length_stop(self):
        reply = providers.ollama_response({"model": "llama3.1:8b", "response": "cat", "done_reason": "length",
                                           "prompt_eval_count": 7, "eval_count": 9, "total_duration": 2_000_000_000})
        self.assertEqual((False, "length", "llama3.1:8b"), (reply.complete, reply.incomplete_reason, reply.served_model))
        self.assertEqual(2.0, reply.provider_timing["serverSeconds"])


class HttpRetryTests(unittest.TestCase):
    """429/5xx are retried with a new call-log record per try; other errors are not."""

    def post(self, responses):
        with mock.patch.object(providers, "logged_post", side_effect=responses) as sent, \
                mock.patch.object(providers.time, "sleep") as slept:
            reply = providers._post(providers.OLLAMA, "llama3.1:8b", {}, CallOptions(timeout=5, log_meta={"attempt": 1}))
        return reply, sent, slept

    def test_429_then_success(self):
        reply, sent, slept = self.post([http_response(429, headers={"retry-after": "2"}),
                                        http_response(200, {"response": "cat"})])
        self.assertEqual({"response": "cat"}, reply)
        self.assertEqual([1, 2], [c.args[0].meta["httpTry"] for c in sent.call_args_list])
        self.assertEqual({"attempt": 1, "provider": "ollama", "model": "llama3.1:8b"},
                         {k: sent.call_args_list[0].args[0].meta[k] for k in ("attempt", "provider", "model")})
        slept.assert_called_once_with(2.0)

    def test_400_is_not_retried(self):
        with self.assertRaises(providers.ProviderHTTPError) as caught:
            self.post([http_response(400, {"error": "bad request"})])
        self.assertIn("HTTP 400", str(caught.exception))

    def test_gives_up_after_three_tries(self):
        with self.assertRaises(providers.ProviderHTTPError):
            self.post([http_response(529)] * 3)


def document(meta, content=None, **metadata):
    """A call-log document as logged_requests / record_failed_call store it; metadata
    overrides response_code (200) and duration ("1.00 seconds") or adds outcome."""
    return {"metadata": {"meta": meta, "response_code": 200, "duration": "1.00 seconds", **metadata},
            "content": content}


TRIAL_META = {"testRoutine": "AIOutputFormat", "purpose": "trial", "outputFile": "stem", "provider": "ollama",
              "model": "llama3.1:8b", "maxOutputTokens": 4096, "effort": None}


class TrialMetadataTests(unittest.TestCase):
    """A timed-out attempt followed by a reply: usage from the reply, timing over both."""

    def setUp(self):
        records = [
            document({**TRIAL_META, "attempt": 1, "httpTry": 1, "sentAt": "2026-11-12T10:00:00.000-05:00"},
                     response_code=None, duration="600.00 seconds", outcome="timeout"),
            document({**TRIAL_META, "attempt": 2, "httpTry": 1, "sentAt": "2026-11-12T10:10:05.000-05:00"},
                     content={"model": "llama3.1:8b", "response": "cat", "done_reason": "stop",
                              "prompt_eval_count": 7, "eval_count": 9}, duration="2.50 seconds"),
        ]
        self.calls = [call_records.CallRecord.from_document(d) for d in records]
        self.fields = call_records.trial_metadata(self.calls)

    def test_completion_and_served_model(self):
        self.assertEqual((True, "llama3.1:8b", 4096),
                         (self.fields["responseComplete"], self.fields["servedModel"], self.fields["maxOutputTokens"]))
        self.assertNotIn("effort", self.fields)
        self.assertNotIn("incompleteReason", self.fields)

    def test_usage_counts_replies_only(self):
        self.assertEqual((7, 9), (self.fields["usage"]["inputTokens"], self.fields["usage"]["outputTokens"]))

    def test_timing_spans_all_attempts(self):
        timing = self.fields["timing"]
        self.assertEqual((2, 2), (timing["attemptCount"], timing["httpCalls"]))
        self.assertEqual(607.5, timing["wallSeconds"])
        self.assertEqual("2026-11-12T10:10:07.500-05:00", timing["finishedAt"])

    def test_call_rows(self):
        rows = [call_records.call_row(c) for c in self.calls]
        self.assertEqual(["timeout", "ok"], [r["outcome"] for r in rows])
        self.assertEqual([None, 9], [r["outputTokens"] for r in rows])
        self.assertEqual(set(call_records.ROW_FIELDS), set(rows[1]))


class TokenReportTests(unittest.TestCase):

    def test_group_totals(self):
        rows = [{"model": "m", "outputFile": "a", "outcome": "timeout", "outputTokens": None},
                {"model": "m", "outputFile": "a", "outcome": "ok", "inputTokens": 5, "outputTokens": 9},
                {"model": "m", "outputFile": "b", "outcome": "ok", "inputTokens": 5, "outputTokens": 11}]
        totals = token_report.group_totals(rows, ["model"])[("m",)]
        self.assertEqual((2, 3, 1, 10, 20), (len(totals["trials"]), totals["calls"], totals["failed"],
                                             totals["inputTokens"], totals["outputTokens"]))

    def test_query_defaults_to_trials(self):
        self.assertEqual({"metadata.meta.experiment": {"$in": ["e1"]}, "metadata.meta.purpose": "trial"},
                         token_report.build_query((), ("e1",), (), include_checks=False))


if __name__ == "__main__":
    unittest.main()
