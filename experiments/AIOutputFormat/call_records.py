#!/usr/bin/env python3
"""Reading the call log (MongoDB, see call_log.py) back.

Two views of the same records:
  - trial_call_metadata(): per output file, the fields summarize.py puts into each trial's
    metadata in _results.json (responseComplete, incompleteReason, maxOutputTokens, effort,
    servedModel, usage, timing), worked out from the raw replies of all of the trial's calls.
  - call_rows(): one flat row per HTTP call, for token_report.py and for a cost calculator.

Usage is normalized at read time by providers.py from each provider's unchanged reply, so a
change to the normalization applies to all past calls too.
"""

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Dict, Iterable, Iterator, List, Optional

from pymongo.errors import PyMongoError

from call_log import MONGO_URI, TEST_ROUTINE, CallLogUnavailable, collection
from providers import PROVIDERS, SERVER_TIMING_FIELDS, ModelResponse, Usage, response_from_body

# Fields left out when reading: the pickled response object and the request (prompt) are
# large and not needed for analysis; they stay in MongoDB.
PROJECTION = {"metadata.response_object": 0, "metadata.kwargs": 0}
STEMS_PER_QUERY = 1000  # outputFile values per $in query
OPTIONAL_SETTINGS = ("effort", "think", "numCtx", "timeLimitSeconds")  # copied into trial metadata when set
# Run-condition fields copied into each trial's metadata as "runConditions" (local models report most).
RUN_CONDITION_FIELDS = ("ollamaVersion", "digest", "family", "parameterSize", "quantization", "maxContext",
                        "loadedContext", "gpuShare", "loadSeconds", "modelfileParameters", "supportsTemperature")


def _seconds(duration) -> Optional[float]:
    """logged_requests' duration text ("1.23 seconds") as a number; None if absent."""
    try:
        return float(str(duration).split()[0])
    except (ValueError, IndexError):
        return None


def _is_model_reply(provider: Optional[str], status: Optional[int], content) -> bool:
    """True for a 200 reply with a JSON body from a known provider."""
    return status == 200 and provider in PROVIDERS and isinstance(content, dict)


def _parse_reply(provider: Optional[str], status: Optional[int], content) -> Optional[ModelResponse]:
    """The reply as a ModelResponse, if it is a model reply (_is_model_reply) that parses."""
    if not _is_model_reply(provider, status, content):
        return None
    try:
        return response_from_body(provider, content)
    except (KeyError, IndexError, TypeError, ValueError):
        return None


@dataclass
class CallRecord:
    """One call-log document, decoded."""
    meta: dict                       # our call metadata (run, output file, model, attempt, ...)
    status: Optional[int]            # HTTP status; None when no response arrived
    outcome: str                     # "ok", "http-<status>", "timeout", "connection-error"
    seconds: Optional[float]         # request duration
    content: object                  # the provider's reply body, unchanged
    response: Optional[ModelResponse]

    @classmethod
    def from_document(cls, document: dict) -> "CallRecord":
        metadata = document.get("metadata", {})
        meta = metadata.get("meta") or {}
        status = metadata.get("response_code")
        outcome = metadata.get("outcome") or ("ok" if status == 200 else f"http-{status}")
        content = document.get("content")
        return cls(meta, status, outcome, _seconds(metadata.get("duration")), content,
                   _parse_reply(meta.get("provider"), status, content))

    @property
    def sent_at(self) -> Optional[str]:
        return self.meta.get("sentAt")

    @property
    def finished_at(self) -> Optional[str]:
        """sentAt plus the request duration, in the same ISO form; None if either is missing."""
        if not self.sent_at or self.seconds is None:
            return None
        finished = datetime.fromisoformat(self.sent_at) + timedelta(seconds=self.seconds)
        return finished.isoformat(timespec="milliseconds")

    def order(self) -> tuple:
        return self.meta.get("attempt") or 0, self.meta.get("httpTry") or 0, self.sent_at or ""


def _find(query: dict) -> List[dict]:
    """Documents matching query (PROJECTION applied); CallLogUnavailable if MongoDB fails."""
    try:
        return list(collection().find(query, PROJECTION))
    except PyMongoError as error:
        raise CallLogUnavailable(f"Could not read the call log from MongoDB at {MONGO_URI}: {error}") from error


def find_trial_calls(stems: Iterable[str]) -> Dict[str, List[CallRecord]]:
    """Every call-log record for the given output-file stems, grouped by stem, in call order."""
    stems = list(stems)
    calls: Dict[str, List[CallRecord]] = {}
    for start in range(0, len(stems), STEMS_PER_QUERY):
        query = {"metadata.meta.testRoutine": TEST_ROUTINE,
                 "metadata.meta.outputFile": {"$in": stems[start:start + STEMS_PER_QUERY]}}
        for document in _find(query):
            record = CallRecord.from_document(document)
            calls.setdefault(record.meta["outputFile"], []).append(record)
    for records in calls.values():
        records.sort(key=CallRecord.order)
    return calls


def _completion_fields(final: Optional[CallRecord]) -> dict:
    """responseComplete / incompleteReason / servedModel from the call that produced the output."""
    if final is None:
        return {}
    fields = {"responseComplete": final.response.complete, "servedModel": final.response.served_model}
    if not final.response.complete and final.response.incomplete_reason:
        fields["incompleteReason"] = final.response.incomplete_reason
    return fields


def _timing(records: List[CallRecord], final: Optional[CallRecord]) -> dict:
    """Trial timing: first send to the end of the last call (retries and waits included),
    attempt and HTTP-call counts, and the final reply's server-side timings (Ollama only)."""
    server = final.response.provider_timing if final else {}
    started, finished = records[0].sent_at, records[-1].finished_at
    wall = None
    if started and finished:
        wall = round((datetime.fromisoformat(finished) - datetime.fromisoformat(started)).total_seconds(), 3)
    timing = {"startedAt": started, "finishedAt": finished, "wallSeconds": wall,
              "attemptCount": max(r.meta.get("attempt") or 1 for r in records), "httpCalls": len(records)}
    timing.update({name: server.get(name) for name in SERVER_TIMING_FIELDS})
    return timing


def _temperature_fields(meta: dict, conditions: Optional[dict]) -> dict:
    """How temperature applied to the trial: sent (with the value), or the model's default
    (with the default's value where the run conditions know it: Ollama Modelfiles do)."""
    if meta.get("temperature") is not None:
        return {"temperatureSource": "sent", "temperatureSent": meta["temperature"]}
    fields = {"temperatureSource": "model default"}
    if conditions and conditions.get("defaultTemperature") is not None:
        fields["defaultTemperature"] = conditions["defaultTemperature"]
    return fields


def trial_metadata(records: List[CallRecord], conditions: Optional[dict] = None) -> dict:
    """The call-log fields for one trial's metadata in _results.json. Usage is summed over
    every call that returned a reply; the last such reply is the one saved as the output.
    conditions is the model's run-conditions record for the run (run_conditions.py), if any."""
    replies = [r for r in records if r.response is not None]
    final = replies[-1] if replies else None
    meta = records[-1].meta
    fields = {"maxOutputTokens": meta.get("maxOutputTokens")}
    # Settings sent only to some models: effort (Claude); think, numCtx, timeLimitSeconds (local)
    fields.update({key: meta[key] for key in OPTIONAL_SETTINGS if meta.get(key) is not None})
    fields.update(_temperature_fields(meta, conditions))
    fields.update(_completion_fields(final))
    fields["usage"] = sum((r.response.usage for r in replies), Usage()).to_dict()
    fields["timing"] = _timing(records, final)
    if conditions:
        fields["runConditions"] = {k: conditions[k] for k in RUN_CONDITION_FIELDS if conditions.get(k) is not None}
    return fields


def run_conditions(run_ids: Iterable[str]) -> Dict[tuple, dict]:
    """(run id, model) -> that model's run-conditions record (run_conditions.py) for the runs."""
    run_ids = [r for r in set(run_ids) if r]
    if not run_ids:
        return {}
    documents = _find({"metadata.meta.testRoutine": TEST_ROUTINE, "metadata.meta.purpose": "run-conditions",
                       "metadata.meta.testRunId": {"$in": run_ids}})
    return {(d["metadata"]["meta"].get("testRunId"), d["metadata"]["meta"].get("model")): d.get("content") or {}
            for d in documents}


def trial_call_metadata(stems: Iterable[str]) -> Dict[str, dict]:
    """Output-file stem -> trial_metadata() for every stem with call-log records, with the
    model's run conditions attached. Stems with no records (outputs from before the call
    log) are absent."""
    calls = find_trial_calls(stems)
    conditions = run_conditions(r.meta.get("testRunId") for records in calls.values() for r in records)
    return {stem: trial_metadata(records, conditions.get((records[-1].meta.get("testRunId"),
                                                          records[-1].meta.get("model"))))
            for stem, records in calls.items()}


# ---------------------------------------------------------------------------
# Per-call rows (token_report.py)
# ---------------------------------------------------------------------------

# Call metadata copied into each row, in column order.
ROW_META_FIELDS = ("sentAt", "testRunId", "outputFile", "purpose", "provider", "model", "experiment", "prompt",
                   "format", "formatHardness", "temperature", "effort", "think", "numCtx", "timeLimitSeconds",
                   "maxOutputTokens", "attempt", "httpTry")
# Every column of call_rows(), in order. estimatedFields names the token columns that are
# estimates (space-separated), e.g. "reasoningTokens" for Ollama thinking models.
ROW_FIELDS = (ROW_META_FIELDS + ("servedModel", "requestId", "serviceTier", "responseCode", "outcome", "seconds",
                                 "responseComplete", "incompleteReason")
              + tuple(Usage().to_dict().keys()) + ("estimatedFields",))


def _reply_fields(record: CallRecord) -> dict:
    """Row fields read from the reply body: served model, request id, service tier, completion."""
    body = record.content if isinstance(record.content, dict) else {}
    usage = body.get("usage") if isinstance(body.get("usage"), dict) else {}
    response = record.response
    return {"servedModel": response.served_model if response else body.get("model"),
            "requestId": body.get("id"),
            "serviceTier": body.get("service_tier") or usage.get("service_tier"),
            "responseComplete": response.complete if response else None,
            "incompleteReason": response.incomplete_reason if response else None}


def call_row(record: CallRecord) -> dict:
    """One flat row for a call: its metadata, reply fields and normalized usage."""
    row = {name: record.meta.get(name) for name in ROW_META_FIELDS}
    row.update({"responseCode": record.status, "outcome": record.outcome, "seconds": record.seconds})
    row.update(_reply_fields(record))
    usage = (record.response.usage if record.response else Usage()).to_dict()
    row["estimatedFields"] = " ".join(usage.pop("estimated", []))
    row.update(usage)
    return row


def call_rows(query: Optional[dict] = None) -> Iterator[dict]:
    """call_row() for every record of this project matching query (MongoDB filter on the
    document), in send order."""
    records = [CallRecord.from_document(d) for d in _find({"metadata.meta.testRoutine": TEST_ROUTINE, **(query or {})})]
    for record in sorted(records, key=lambda r: r.sent_at or ""):
        yield call_row(record)
