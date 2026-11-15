#!/usr/bin/env python3
"""Tests for the call log: its logged_requests set-up (credentials redacted, a failed write
raises with the response; logged_requests' own tests are in its repository), the HTTP layer in
providers.py (reply parsing, transient-error retries), reading records back in
call_records.py, and token_report's totals. No network or MongoDB is used.

Run (from experiments/AIOutputFormat):
    python -m unittest tests.test_call_log -v
"""

import dataclasses
import json
import sys
import unittest
from pathlib import Path
from unittest import mock

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import call_log  # noqa: E402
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
    """The call log's logged_requests set-up: credentials never reach the log, the request
    sent is not changed, and a failed write raises with the response attached."""

    def setUp(self):
        self.log = call_log.new_requests_logger()  # MongoClient connects lazily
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


class LibraryVersionTests(unittest.TestCase):
    """Which logged_requests code recorded the calls (part of the run conditions)."""

    def test_git_clone_reports_commit_branch_and_changes(self):
        answers = {"rev-parse HEAD": "abc123", "status --porcelain --untracked-files=no": " M logged_requests.py",
                   "rev-parse --abbrev-ref HEAD": "aioutputformat"}
        with mock.patch.object(call_log, "_git_output", side_effect=lambda folder, *args: answers[" ".join(args)]):
            version = call_log.logged_requests_version.__wrapped__()
        self.assertEqual(("abc123", "aioutputformat", True),
                         (version["commit"], version["branch"], version["modified"]))
        self.assertEqual(str(Path(logged_requests.__file__).resolve().parent), version["path"])

    def test_without_git_only_the_folder(self):
        with mock.patch.object(call_log, "_git_output", return_value=None):
            self.assertEqual(["path"], list(call_log.logged_requests_version.__wrapped__()))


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

    # A non-streaming spec with no credentials, so no API key or network is involved.
    SPEC = dataclasses.replace(providers.OPENAI, headers=lambda: {})

    def post(self, responses):
        with mock.patch.object(providers, "logged_post", side_effect=responses) as sent, \
                mock.patch.object(providers.time, "sleep") as slept:
            reply = providers._post(self.SPEC, "gpt-4.1-mini-2025-04-14", {},
                                    CallOptions(timeout=5, log_meta={"attempt": 1}))
        return reply, sent, slept

    def test_429_then_success(self):
        reply, sent, slept = self.post([http_response(429, headers={"retry-after": "2"}),
                                        http_response(200, {"choices": []})])
        self.assertEqual({"choices": []}, reply)
        self.assertEqual([1, 2], [c.args[0].meta["httpTry"] for c in sent.call_args_list])
        self.assertEqual({"attempt": 1, "provider": "openai", "model": "gpt-4.1-mini-2025-04-14"},
                         {k: sent.call_args_list[0].args[0].meta[k] for k in ("attempt", "provider", "model")})
        slept.assert_called_once_with(2.0)

    def test_400_is_not_retried(self):
        with self.assertRaises(providers.ProviderHTTPError) as caught:
            self.post([http_response(400, {"error": "bad request"})])
        self.assertIn("HTTP 400", str(caught.exception))

    def test_gives_up_after_three_tries(self):
        with self.assertRaises(providers.ProviderHTTPError):
            self.post([http_response(529)] * 3)


class LocalModelTests(unittest.TestCase):
    """Ollama: routing from models.json, streaming with the time limit, token estimates,
    and the settings check against what Ollama reports."""

    def test_filename_form_keeps_tags_apart(self):
        from config import find_model_entry, sanitize_model_name, sanitized_name_collisions
        self.assertEqual(("qwen3_14b", "qwen31_4b", "deepseekr1_8b"),
                         tuple(sanitize_model_name(n) for n in ("qwen3:14b", "qwen3.1:4b", "deepseek-r1:8b")))
        self.assertEqual([], sanitized_name_collisions())
        self.assertIsNotNone(find_model_entry("llama318b"))   # pre-2026-11-13 filenames still match
        self.assertIsNotNone(find_model_entry("llama31_8b"))

    def test_provider_comes_from_models_json(self):
        self.assertIs(providers.invoke_ollama, providers.get_provider("gpt-oss:20b"))  # name starts "gpt-"
        self.assertIs(providers.invoke_openai, providers.get_provider("gpt41mini"))
        with self.assertRaises(ValueError):
            providers.get_provider("no-such-model:1b")

    def test_stream_completes(self):
        stream = providers.OllamaStream(time_limit=60)
        events = [{"thinking": "hmm"}, {"response": "cat"}, {"response": "", "done": True, "done_reason": "stop",
                                                            "eval_count": 3, "prompt_eval_count": 5}]
        self.assertEqual([True, True, False], [stream.add(e) for e in events])
        body = stream.body("qwen3:8b")
        self.assertEqual(("cat", "hmm", "stop", 3), (body["response"], body["thinking"], body["done_reason"],
                                                     body["eval_count"]))

    def test_stream_cut_off_at_time_limit(self):
        stream = providers.OllamaStream(time_limit=60)
        # first chunk: start the clock (0) and check it (0); then 30 s and 61 s after the first chunk
        with mock.patch.object(providers.time, "monotonic", side_effect=[0.0, 0.0, 30.0, 61.0]):
            self.assertTrue(stream.add({"response": "cat\n"}))   # first chunk starts the clock
            self.assertTrue(stream.add({"response": "dog\n"}))
            self.assertFalse(stream.add({"response": "eel"}))
        reply = providers.ollama_response(stream.body("qwen3:8b"))
        self.assertEqual(("cat\ndog\neel", False, "time-limit"), (reply.text, reply.complete, reply.incomplete_reason))
        self.assertEqual(3, reply.usage.output_tokens)
        self.assertEqual(frozenset({"outputTokens"}), reply.usage.estimated)

    def test_reasoning_estimated_from_thinking_share(self):
        usage = providers.ollama_usage({"response": "a" * 25, "thinking": "t" * 75, "eval_count": 200,
                                        "prompt_eval_count": 9, "prompt_eval_cached_count": 4})
        self.assertEqual((200, 150, 4), (usage.output_tokens, usage.reasoning_tokens, usage.cached_input_tokens))
        self.assertEqual(["reasoningTokens"], usage.to_dict()["estimated"])

    def test_payload_sends_context_and_thinking(self):
        payload = providers._ollama_payload("qwen3:8b", "List animals.", None)
        self.assertEqual((True, True), (payload["stream"], payload["think"]))
        self.assertEqual((8192, 6144), (payload["options"]["num_ctx"], payload["options"]["num_predict"]))
        self.assertNotIn("think", providers._ollama_payload("llama3.1:8b", "List animals.", 0.5))

    def test_setting_problems(self):
        show = {"capabilities": ["completion", "thinking"], "model_info": {"qwen3.context_length": 4096}}
        problems = providers.ollama_setting_problems("qwen3:8b", show)
        self.assertEqual(1, len(problems))
        self.assertIn("exceeds the model's maximum context 4096", problems[0])
        no_think = {"capabilities": ["completion"], "model_info": {"llama.context_length": 131072}}
        self.assertIn("cannot think", providers.ollama_setting_problems("qwen3:8b", no_think)[0])
        self.assertEqual([], providers.ollama_setting_problems("llama3.1:8b", no_think))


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
