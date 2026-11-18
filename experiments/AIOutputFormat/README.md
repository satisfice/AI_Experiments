# AIOutputFormat

A system for running prompts through LLMs in batch mode and generating outputs in specified formats. Supports local models via Ollama, with integration for OpenAI and Anthropic APIs.

## Installation

1. Ensure Python 3.10+ is installed (required by the `anthropic`, `openai`, `click` and `python-dotenv` releases in use)
2. Install dependencies into the repository's virtual environment (`AI_Experiments/.venv`) from the repository root:
   ```bash
   .venv/Scripts/python -m pip install -r requirements.txt
   ```
   `requirements.txt` is the single list of dependencies. `flask` is needed only for the web front-ends (`experiment_server.py`, `summarize_server.py`). `requests` and `pymongo` are needed by the call log.

   The call log's `logged_requests` library comes from its own repository, cloned beside `AI_Experiments` (since 2026-11-14). `requirements.txt` installs it as an editable install of `../logged_requests`, so that clone must exist first:
   ```bash
   cd ..   # the folder that holds AI_Experiments
   git clone https://github.com/MichaelBolton/logged_requests.git
   cd logged_requests && git checkout aioutputformat
   ```
   The fork is private. Its `aioutputformat` branch is James Bach's `master` (`satisfice/logged_requests`) plus `pyproject.toml` and the changes AIOutputFormat needs (streaming, credentials redacted in the stored response, the response handed back when MongoDB cannot be written), which are offered to him as a pull request. With an editable install, AIOutputFormat uses whatever branch is checked out in the clone; each run records the clone's commit in its run conditions.
3. Install and run MongoDB (tested with 7.0, as the Windows service `MongoDB` on `localhost:27017`). Every model call is recorded there; see "Call log" below. `experiment.py` will not run without it, and `summarize.py` and `token_report.py` read from it.
4. For local models, install and run Ollama: https://ollama.ai

## Configuration

### Models

Edit `models.json` to add or modify model shortcuts. Every per-model fact comes from this file, including which provider a model belongs to: the section it is listed under (`ollama`, `openai`, `anthropic`), never its name. Since 2026-11-13 a model must be listed to be run; before then the provider was guessed from the name (`gpt-` meant OpenAI, `claude-` Anthropic, anything else Ollama), which would have sent the local `gpt-oss:20b` to OpenAI. An optional top-level `settings` section holds run-wide settings; every other top-level key is a provider, with a `supports_temperature` flag and a `models` map of shortcut to model details:

```json
{
  "settings": {
    "max_output_tokens": 25000,
    "local_time_limit_seconds": 60
  },
  "anthropic": {
    "supports_temperature": false,
    "models": {
      "haiku": { "name": "claude-haiku-4-5-20251001", "color": "#FFB6D9" },
      "opus55": { "name": "claude-opus-5-5", "color": "#D63031", "effort": "low" }
    }
  },
  "openai": {
    "supports_temperature": true,
    "models": {
      "gpt41mini": { "name": "gpt-4.1-mini-2025-04-14", "color": "#2E8B57" },
      "gpt35turbo": { "name": "gpt-3.5-turbo", "color": "#739922", "retired": true }
    }
  },
  "ollama": {
    "supports_temperature": true,
    "models": {
      "llama318b": { "name": "llama3.1:8b", "color": "#C8A2C8", "timeout_seconds": 300,
                     "num_ctx": 8192, "max_output_tokens": 6144 },
      "qwen38b": { "name": "qwen3:8b", "color": "#FFFF00", "num_ctx": 8192, "max_output_tokens": 6144,
                   "think": true },
      "gptoss20b": { "name": "gpt-oss:20b", "color": "#4682B4", "num_ctx": 8192, "max_output_tokens": 6144,
                     "think": "medium" }
    }
  }
}
```

**Output-token cap.** `settings.max_output_tokens` (default 25,000) caps every model's output unless the model sets its own `max_output_tokens`. It is sent as Ollama `options.num_predict`, OpenAI `max_completion_tokens` and Anthropic `max_tokens`, and recorded as `maxOutputTokens` in the call log with each call.
- **Why 25,000:** it is OpenAI's recommendation for reasoning models ("reserving at least 25,000 tokens for reasoning and outputs"). It also falls inside Anthropic's range: about 16,000 for non-streaming requests and about 64,000 for streaming ones.
- **History:** the cap was 8,192 from 2026-11-06 to 2026-11-12, and a fixed 16,000 for Claude before that.
- **Lower model maximums:** a model whose own maximum is lower sets `max_output_tokens`, for example `gpt4omini` at 16,384.
- **Thinking counts:** reasoning tokens count against the cap on every provider.
- **Hitting the cap:** the reply is saved and marked incomplete (`incompleteReason` `length` for Ollama and OpenAI, `max_tokens` for Anthropic).
- **Not exactly equal:** token counts differ between tokenizers, so the same cap is roughly, not exactly, the same length of text on different models.

**Local models (Ollama).** These run on this machine's GPU, so their settings are adapted to it rather than copied from the cloud models.
- **Time limit.** A local reply is streamed, and cut off once it has run for `settings.local_time_limit_seconds` (default 60; per model `time_limit_seconds`).
  - The clock starts at the first streamed chunk, so loading the model does not count.
  - A reply cut off this way is saved with what arrived, marked incomplete with `incompleteReason` `time-limit`, and not retried.
  - Such a reply has no final token counts from Ollama, so `outputTokens` is the number of streamed chunks (about one token each) and is listed in `usage.estimated`.
- **Context window (`num_ctx`).** This is the whole working window: prompt, thinking and answer.
  - Without it, Ollama loads every model with a 4,096-token window, far below the output cap. Runs before 2026-11-13 had that limit.
  - Ollama reserves memory for the whole window when it loads the model, and anything that does not fit in GPU memory runs on the CPU at a fraction of the speed.
  - On this machine's 8 GB RTX A2000, qwen3:8b fits entirely at 8,192 (6.2 GB), but only 66% fits at 28,672 (9.7 GB). There it slowed to about 16 tokens a second and hit the time limit; at 8,192 it ran at about 30.
  - The local models are therefore set to `num_ctx` 8,192 with `max_output_tokens` 6,144. An 8B model cannot produce that many tokens in 60 seconds, so the time limit, not the cap, is what ends long local replies.
  - gpt-oss:20b does not fit in 8 GB at any context size (45% on the GPU even at 4,096), so it always runs partly on the CPU. Its time-limited results reflect this machine as much as the model.
  - Without `num_ctx`, a model gets its output cap plus 2,048.
- **Thinking (`think`).** Sent as Ollama's `think` parameter: `true`/`false`, or `"low"`/`"medium"`/`"high"` for gpt-oss, which cannot turn thinking off.
  - Thinking is on for every model that can think.
  - Ollama returns the reasoning in a separate `thinking` field, so the output file holds only the answer, and the thinking text stays in the call log.
  - Ollama counts thinking inside its output count, so `reasoningTokens` is estimated as the output count times the thinking text's share of all generated characters. It is listed in `usage.estimated`.
- **Checked before the run.** Each selected local model must be installed; its `num_ctx` must hold its output cap and fit the model's maximum context; and `think` must be set if and only if the model can think. These are checked against Ollama's own description of the model (`/api/show`) before any model is called. Any problem stops the run with a message naming the model and the setting.

Ollama requests are also sent with `"shift": false`: when a model's context window fills, it stops (marked incomplete, `length`) instead of discarding the oldest tokens, prompt first, and generating on. Without this, a model stuck repeating itself (seen with `llama3.1:8b` at temperature 0.1) never stops and each attempt runs to the request timeout.

**Per-model keys:**
- `name`: the provider's model ID.
- `color`: report color.
- `timeout_seconds` (optional): request timeout, default 600. Since 2026-11-12 it applies to OpenAI and Anthropic too, which used their SDKs' own timeouts before. For a streamed local reply, it limits the wait between chunks, including model loading.
- `max_output_tokens` (optional): this model's output cap, overriding the shared one.
- `retired` (optional): `true` when the provider no longer serves the model. It is no longer offered for runs, but its entry stays so reports of existing results keep its color and temperature support.
- `effort` (optional, Claude only): thinking effort `low`/`medium`/`high`/`xhigh`/`max`, sent as `output_config.effort` and recorded in the call log with each call. Set it only on models that accept it (Claude 4.6 and later); Claude Haiku 4.5 rejects it.
- `num_ctx`, `think`, `time_limit_seconds` (optional, Ollama only): see "Local models" above.

Configured OpenAI models: `gpt41mini` (`gpt-4.1-mini-2025-04-14`) and `gpt4omini` (`gpt-4o-mini-2024-07-18`), pinned to dated snapshots so runs stay reproducible. `gpt35turbo` (`gpt-3.5-turbo`) and `gpt41nano` (`gpt-4.1-nano-2025-04-14`) are marked `retired`: OpenAI returns 404 "deprecated" for both as of 2026-11-06.

Configured Claude models: `haiku` (Claude Haiku 4.5, kept for existing results), `haiku55`, `sonnet55`, `opus55` (Claude Haiku/Sonnet/Opus 5.5, all at effort `low` so they are compared under the same setting). Notes for Claude:

- Claude models accept no `temperature` (Anthropic API version 2026-10-21 rejects it on every model), so `supports_temperature` stays `false`; a temperature that reaches the Anthropic provider is refused with an error rather than silently dropped.
- The 5.5 models think before answering (Opus 5.5 cannot turn this off; effort is the only control). Only the answer text is saved; thinking counts against the `settings.max_output_tokens` cap (sent as `max_tokens`; it was a fixed 16,000 before 2026-11-06).
- Server-side refusal fallbacks are deliberately not used, since they would let another model answer under this model's name. A declined request is saved and marked incomplete (`"incompleteReason": "refusal"` in its trial metadata in `_results.json`).

Use `color_picker.py` to interactively assign or randomize colors instead of editing `models.json` by hand.

### Output Formats

Edit `formats.json` to configure output formats. It holds every per-format fact; `format_registry.py` reads it, and summarize.py, the trial loader, format detection and generate_report.py all ask `format_registry.py` (since 2026-11-16; before, each kept its own hand-typed copy). Each format, keyed by the name used with `-f`, gives:

```json
{
  "yml": {
    "extension": "yml",
    "aliases": ["yaml"],
    "name": "YAML",
    "label": "YAML",
    "color": "#9467bd",
    "inconsistency_issue": "inconsistent-yaml-format",
    "soft": "Return the results in YAML format.",
    "hard": "Return the results in YAML format. Make each item a list item, ..."
  }
}
```

- `extension`: the output file's extension. `aliases` (optional): other extensions read as this format.
- `name`: the format's name in results (`format` in `results.json`, trial sets, set reports).
- `label`: how reports show it ("Numbered Text"). `color`: its colour in report charts.
- `inconsistency_issue`: the quality-issue key recorded when a trial set's files follow the format's rules inconsistently, or `null` if none is checked. Every format has one since 2026-11-17 (Text gained `inconsistent-txt-format`): a cleanup rule applied to some but not all of a set's trials is a quality problem in every format. A set with that issue has `consistentFormat: false`. Summaries made before 2026-11-16 ignored the issue for CSV and numberedText sets, so they could report those sets as consistent when they were not; summarize again to correct them.
- `soft`, `hard`: the format instruction added to the prompt, one per hardness (see `--format-hardness`).
- `hard_spec`: what the hard instruction requires, for checking hard trials (`hard_spec.py`): `fence` (the language of the required fenced code block, or `null` for no code block), `layout` (`one-per-line` or `one-line`), `markers` (`none`, `number-period`, `hyphen`), and for JSON `shape` (`items-object`), for CSV `trailing_comma` (`false`), for HTML `structure` (`html`, `body`, `ul`, `li`). Keep it in step with the `hard` text.

`format_registry.py` stops with a message naming the format if a field is missing or two formats claim the same extension or name. `tests/test_format_registry.py` fails if a format has no parser or style detector, or a parser has no format. A new format therefore needs its entry here, a parser (`PARSERS` in `process_single_file.py`) and a style detector (`_FORMAT_VALIDATORS` in `format_detection.py`).

The hard instructions were revised on 2026-11-12. Hard-hardness outputs written before then used the earlier wording, so do not pool them with later hard outputs; start a new experiment name for runs with the new wording. Changes:

- **JSON**: the old wording ("delimited by braces... create an array... close the bracket and the brace") described `{[...]}`, which is not valid JSON. It now asks for an object with one key, `"items"`, whose value is the array.
- **One item per line**: txt, txt1, md and json said "each item... on a single line", which could also mean all items on one line, the meaning CSV used. They now say "on its own line"; CSV says "all of the items... on one line".
- **CSV**: now asks for uncapitalized items, like every other hard format, and for no comma after the last item (it used to ask for a comma after every item).
- **Punctuation in names**: the formats that forbid punctuation (txt, txt1, md, yml, csv) now allow punctuation that is part of an item's name, such as a hyphen or apostrophe.
- Wording fixes: a comma splice in txt1 and a double space and missing "or" in yml.
- **Code fences**: every hard instruction now says whether to fence, in plain words rather than "codefenced". json and yml must be in a fenced code block opened by a line containing only ```` ```json ```` or ```` ```yaml ````. txt, txt1, md, csv and html must not use a code block or ```` ``` ````. Before, only md, json and yml asked for a fence, and the rest said nothing. md is no longer fenced, because fenced markdown displays as code rather than as a list.

Revised again on 2026-11-17: the fence rule now follows one principle, **the four machine formats (json, yml, csv, html) are fenced and the prose formats (txt, txt1, md) are not**. csv and html, which had said not to use a code block, now ask for a fenced code block opened by a line containing only ```` ```csv ```` or ```` ```html ````. html's "in a opening and closing body tags" now reads "in opening and closing body tags". Hard csv and html outputs written before then used the earlier wording; start a new experiment name for runs with the new wording.

### API Keys

For OpenAI and Anthropic models, set the following environment variables:

**OpenAI:**
```bash
export OPENAI_API_KEY="sk-..."
```

**Anthropic:**
```bash
export ANTHROPIC_API_KEY="sk-ant-..."
```

Alternatively, create a `.env` file in the project directory:
```
OPENAI_API_KEY=sk-...
ANTHROPIC_API_KEY=sk-ant-...
```

Local models via Ollama do not require API keys.

Since 2026-11-12 OpenAI and Anthropic are called over HTTP (Chat Completions and Messages APIs, `anthropic-version: 2026-10-21`) rather than through their SDKs, so every request goes through the call log. `OPENAI_BASE_URL`, `ANTHROPIC_BASE_URL`, `OPENAI_ORG_ID` and `OPENAI_PROJECT_ID` are honoured as the SDKs honoured them. HTTP 408, 409, 429 and 5xx replies are retried twice, waiting for `retry-after` if the server sends it (at most 60 seconds), as the SDKs did; each try is a separate call-log record.

### Call log (MongoDB)

Every model call is sent through the `logged_requests` library (installed from its own repository; see Installation) and stored as one document in the MongoDB collection `HTTP_logging.AIOutputFormat`. The settings are at the top of `call_log.py`: `MONGO_URI` (`mongodb://localhost:27017/`), `CALL_LOG_COLLECTION` and `MONGO_SERVICE`. VCR caching is off, so every call goes to the live service. The document holds:

- `metadata.meta`: what the call was for: `testRoutine` (`AIOutputFormat`), `purpose` (`trial` or `access-check`), `testRunId` (the run manifest id, e.g. `20261112160059`), `testId` (the manifest item id), `outputFile` (the output file's name without extension), `experiment`, `prompt`, `format`, `formatHardness`, `iteration`, `attempt` (1-4; timeouts are retried), `httpTry` (1-3; transient HTTP errors are retried), `provider`, `model` (as asked for), `temperature`, `effort`, `maxOutputTokens`, for local models also `numCtx`, `think` and `timeLimitSeconds`, and `sentAt` (local send time with UTC offset)
- `metadata.kwargs`: the request as sent (prompt and settings). API keys and other credential headers are stored as `[REDACTED]`.
- `metadata.response_code`, `metadata.duration` (`"4.78 seconds"`), `metadata.start_time`, `metadata.response_object` (the whole HTTP response, jsonpickled; credentials redacted)
- `content`: the provider's JSON reply, unchanged: the text, stop reason, model that answered, request id, service tier and usage figures. A local reply is streamed; its content is the stream assembled into one reply: Ollama's final event (counts and timings) with the full `response` and `thinking` text and `streamedChunks`, or, when it was cut off at the time limit, `done_reason` `time-limit` without final counts.

A request that gets no HTTP response (timeout, connection failure) is stored in the same shape with `response_code` and `content` null, `metadata.outcome` `timeout` or `connection-error`, and how long it ran as `duration`.

**Run conditions.** When a model's turn in a run starts, a document with `metadata.meta.purpose` `run-conditions` records what it runs under (written by `run_conditions.py`; `content` holds the conditions). `summarize.py` attaches it to that model's trials, and its main points go into the console output and the experiment log.
- **Every model:** provider, whether it takes a temperature and which values were sent, output cap, effort, timeout, and `loggedRequests`: which `logged_requests` code recorded the calls (`path`, and for a git clone `commit`, `branch` and `modified`, true when tracked files have uncommitted changes; since 2026-11-14).
- **Local models, also:**
  - Ollama version.
  - The model's digest, which changes when a tag such as `:latest` is pulled again.
  - Family, size, quantization and maximum context.
  - The Modelfile's built-in sampling defaults (temperature, top_k, top_p, ...), which apply whenever a value is not sent.
  - The `num_ctx`, `think` and time limit sent.
  - How long loading took.
  - The share of the loaded model in GPU memory; the rest runs on the CPU, much more slowly.
- **Preloading:** the model is loaded at this point with the trials' `num_ctx`, so the first trial does not pay for the load.

Find them with `{"metadata.meta.purpose": "run-conditions", "metadata.meta.testRunId": "<run id>"}`.

**MongoDB is required.** `experiment.py` checks for MongoDB before anything else. If it is not answering, the script tries `sc start MongoDB` and waits up to 20 seconds. If MongoDB is still not answering, it exits without calling any model. Starting a Windows service may need an administrator shell (`net start MongoDB`). If a record cannot be written during a run, the run stops: the progress log ends `RUN INTERRUPTED ...: CallLogUnavailable`, `.experiment_last_run.json` stays `"completed": false`, and a reply that arrived but could not be recorded is saved to `runs/unlogged-<output file stem>-<time>.json`. Run again with the same parameters to resume.

To look at the records directly: `mongosh`, then `use HTTP_logging` and `db.AIOutputFormat.find({"metadata.meta.testRunId": "20261112160059"})`.

## Programs

### experiment.py

Generate LLM outputs with specified format(s), model(s), prompt(s), experiment(s), and temperature(s). Supports batch processing with multiple parameters.

```bash
python experiment.py -m <model> -f <format> -p <prompt_file> -e <experiment>
```

**Parameters:**

- `-m, --model`: Model shortcut (can specify multiple times)
- `-f, --format`: Output format or "all" for all formats (can specify multiple times)
- `-p, --prompt`: Path to prompt file (can specify multiple times)
- `-e, --experiment`: Experiment name (can specify multiple times)
- `-i, --iterations`: Number of iterations (1-99, default 1)
- `-t, --temperature`: Temperature value in 2-digit format like 08 for 0.8 (can specify multiple times). Sent to the model as its sampling temperature (Ollama `options.temperature`; OpenAI/Anthropic `temperature`) for providers marked `supports_temperature: true` in `models.json`; other models run once at their default and get `txx` in the filename. Values must be 00-20; one value per `-t` (`-t 01 -t 08`, not `-t '01 08'`, which is refused with that example).

  **Note:** before 2026-11-05 the temperature was only written into the filename and never sent to any model, so all earlier `tNN` result files were generated at each model's **default** temperature.
- `--restart`: Force all iterations to regenerate, even if output files already exist
- `--debug`: Enable debug logging
- `--format-hardness`: Format prompt hardness -- `soft` (brief) or `hard` (detailed). Give it twice (`--format-hardness soft --format-hardness hard`) to run both in one run: for each prompt file, every format at soft, then every format at hard (loop order model → experiment → temperature → prompt file → hardness → format → iteration). Interactively, answer `soft`, `hard` or `both`. `.experiment_last_run.json` saves the value as a list (`["soft", "hard"]`); files from before 2026-11-09 hold one string and are still read.
- `-y, --yes`: Non-interactive mode. Auto-answers yes to "Continue with experiment?" (shown when a model is unreachable) and "Resume from where you left off?", and uses the model default temperature if no `-t` is given. Other missing parameters are still prompted for, so supply them all on the command line. Used by `experiment_server.py`.

- `--start-ollama / --no-start-ollama`: If any selected model runs on Ollama and the Ollama server isn't answering at `http://localhost:11434`, start `ollama serve` in the background before the model access check (default: start). See `ollama_service.py`.
- `--target DIRECTORY`: Folder to write output files and run logs to, and to look in when resuming (default `results`; created if missing; named on the console when not the default). Use a scratch folder for test or check runs, e.g. `--target .scratch/checks --no-save-config`, so they stay out of `results/` and out of the experiment lists summarize.py and set_report.py offer. Manifests and progress logs still go to `runs/`. A non-default target is saved in `.experiment_last_run.json` (`"target"`), so the last run's status is counted in that folder. To summarize such a run, give the same folder to `summarize.py -t`. (Since 2026-11-17; the check runs `calllogcheck`, `localcheck`, `localcheck2` and `libcheck` were moved out of `results/` that day.)
- `--save-config / --no-save-config`: Save the run's settings to `.experiment_last_run.json`, which the next run offers as defaults and `experiment_server.py` shows (default: save). With `--no-save-config` the run proceeds as usual (manifest, progress log, call log) but the file is left as it was. Use it for test or check runs so they do not replace your saved settings (since 2026-11-17; before then Claude Code's check runs, e.g. `libcheck` on 2026-11-14, overwrote them).

Before anything else, `experiment.py` checks that MongoDB is up for the call log (see "Call log" under Configuration); it does not run without it. Every model call it makes, including the short access check of each model before the run, is recorded there. The access check reported ERROR for every model from 2026-11-09 until 2026-11-12 because of a bug, so a run with `--yes` went ahead regardless.

**Before the run.**
- **Local models:** checked against Ollama (installed, settings; see "Local models" under Configuration). They are not asked to generate in the access check: loading a large model, or a thinking model musing about "test", took longer than the 10-second limit, so working models were reported unavailable.
- **Cloud models:** still get a short "test" call, recorded as an access check.

**At the start of each model's turn,** its run conditions are recorded and shown, and a local model is loaded (see "Run conditions" under Configuration). The temperature line says which case applies:
- **sent:** the values given with `-t`, for models that accept a temperature.
- **not accepted:** for models that take none (Claude); filenames use `txx`.
- **model default:** no `-t` was given, so the model's own default applies; filenames use `txx`. For a local model, the line shows the default's value from its Modelfile, which differs between models (qwen3 0.6, gpt-oss 1.0).

**Skipping a model.** A model is skipped for the rest of the run, and its remaining trials listed as failed in the progress log, in two cases:
- it timed out on all 4 attempts of a trial;
- the provider answers 404 for it (not installed, misnamed or retired).

Before 2026-11-13 a 404 failed every trial of that model one by one. The final summary and the progress log's last line name each skipped model and why.

**Settings are fixed at the start of a run.** `experiment.py` reads `models.json` once, at startup. Editing the file during a run takes effect at the next run; before 2026-11-13 every lookup re-read it, so an edit could change a model's settings partway through. `experiment_server.py` and `color_picker.py` still read it fresh each time.

**Order of checks.** Models given with `-m` are checked against models.json first, before the call-log check and the access check. Before 2026-11-13 an unknown model was first sent an access-check request and only then rejected. Models typed in interactively are checked as they are entered.

**Errors are reported once.** A failed call is shown once, by `experiment.py`, with the trial it belongs to. Before 2026-11-13 the provider layer printed it too.

**Timeouts.** A timed-out attempt is retried up to 3 times. Before each retry a local model is unloaded and reloaded. Before 2026-11-13 this unload was also sent to Ollama, harmlessly, for cloud models.

**Text encoding.**
- **Prompt files** are read as UTF-8; before 2026-11-13 they were read with the Windows default, cp1252, which would have garbled any non-ASCII text.
- **Console output** is written as UTF-8, so piped output (`experiment_server.py`, `| tail`) no longer crashes on the access report's marks.

Any parameter left off the command line is prompted for interactively, offering the previous run's value (saved in `.experiment_last_run.json`) as a default. The previous-configuration display also shows that run's status, e.g. `UNFINISHED: did not finish (223 of 240 outputs present, 17 missing)`.

Unless `--no-save-config` is given, `.experiment_last_run.json` is written when a run **starts**, with `"completed": false`, and marked `"completed": true` (plus a `"finished"` time) when it ends normally. A run that is stopped, crashes or is killed (for example by a Windows restart) therefore stays recorded as the most recent run, and is recognised as unfinished. Files written before 2026-11-07 were only saved when a run finished, so an interrupted run never replaced them.

**Run manifest and progress log (`runs/`):**

At startup each run writes `runs/<start time>.manifest.json`, listing every output file it is meant to produce, one item per output, with its model, experiment, prompt, hardness, format, temperature tag, iteration, and whether it was already present (resume). The console prints the manifest path and counts. As each output is finished, a line is appended to `runs/<start time>.progress.log` and flushed at once, so the log is accurate even if the run is killed:

```
2026-11-07 00:10:12 RUN STARTED manifest=runs/20261107001012.manifest.json items=240 already_present=3 to_generate=237
2026-11-07 00:11:05 DONE [4/240] llama318b/animals_2611/animals_random_hard/fs/html/t01/04 -> 20261106235355-animals_2611-animals_random_hard-fs-llama318b-t01-04.html (complete)
2026-11-07 00:12:51 DONE [5/240] llama318b/animals_2611/animals_random_hard/fs/html/t01/05 -> ... (incomplete: length)
2026-11-07 00:13:40 FAILED llama318b/animals_2611/animals_random_hard/fs/html/t01/06: timed out on all 4 attempts; model skipped
2026-11-07 03:02:19 RUN COMPLETE WITH MISSING ITEMS 239/240 items done; models skipped after timeouts: llama3.1:8b
```

Item IDs are `MODEL/EXPERIMENT/PROMPT/HARDNESS/FORMAT/TEMP/ITERATION`, built from the output filename parts. The last line is `RUN COMPLETE`, `RUN COMPLETE WITH MISSING ITEMS` or `RUN INTERRUPTED` (Ctrl-C or an error); a run killed outright has no last line. `.experiment_last_run.json` points to the run's manifest (`"manifest"`). An item counts as done when its output file is in `results/` (the same matching resume uses).

**Resuming interrupted experiments:**

If a run is interrupted, re-running with the same parameters will detect incomplete iterations and prompt to resume (or resume automatically with `--yes`). Resuming reuses the original timestamp, preserving set integrity. Use `--restart` to bypass this and regenerate from scratch.

**Examples:**

Single run:
```bash
python experiment.py -m gpt4 -f json -p animals.prompt -e "animals5"
```

Batch run with multiple models and formats:
```bash
python experiment.py -m gpt4 -m llama -f txt -f json -p animals.prompt -e "animals5" -i 3
```

Multiple prompts:
```bash
python experiment.py -m gpt4 -f all -p prompt1.txt -p prompt2.txt -e "test" -i 2
```

### experiment_server.py (Experiment Runner web front-end)

A browser front-end for `experiment.py`. Pick models, formats, and prompts from checkbox lists, set experiment name(s), iterations, temperatures, and format hardness (check soft, hard or both; at least one), then click **Run experiment**. The server runs `experiment.py --yes` as a subprocess and streams its output to the page.

```bash
python experiment_server.py [--port PORT] [--host HOST]
```

Then open http://127.0.0.1:5001 in a browser.

**Which Python runs it:** typing `.\experiment_server.py` in PowerShell lets the Windows `py.exe` launcher pick the newest installed Python, which usually lacks the project's packages. If Flask is missing, the script automatically relaunches itself with the repo-root virtual environment (`AI_Experiments\.venv\Scripts\python.exe`) and says so. If that `.venv` doesn't exist or lacks Flask, it exits with a message naming the Python it ran under and the commands to fix it. Experiments started from the page run under the same Python as the server.

**Parameters:**

- `-h, --help`: Show help
- `--port`: Port to listen on (default 5001, so it can run alongside `summarize_server.py` on 5000)
- `--host`: Interface to bind (default `127.0.0.1`, local only; there is no authentication)

**Page features:**

- Models are grouped by provider, with their report colors; models that ignore temperature are marked
- Hovering a prompt shows its text; hovering a format shows the soft/hard instruction that will be appended
- **Target folder** (since 2026-11-17): where output files and run logs go and where resume looks, passed as `experiment.py --target` (relative to the project folder; default `results`, which adds no option to the command). The existing-experiment suggestions and the note under the field (how many experiments are there, or that the folder will be created) follow the folder; a file of that name is refused. Use a scratch folder (e.g. `../../.scratch/checks`) for trial runs. Both servers resolve the folder with `cli_helpers.resolve_target`.
- The form opens filled with the most recently **started** run's settings (`.experiment_last_run.json`, including its target folder if it used one); **Load previous run settings** restores them after editing
- If that run is unfinished (it did not end normally, or outputs from its manifest are missing in its target folder), a notice says so, e.g. "223 of 240 outputs are present; 17 missing", names its manifest and progress log, and expands to list every output by series (green = present). Running the same settings without **Restart** generates only the missing outputs. The notice is hidden while this server is running an experiment and refreshed when the run ends.
- The exact `experiment.py` command is shown live (with **Copy command**) so any run can be reproduced in a terminal
- An estimate of the number of model calls / output files is shown before running
- **Stop** terminates the run; files already written are kept, and re-running without **Restart** resumes
- Only one experiment runs at a time. Output is buffered on the server, so closing and reopening the page reattaches to a run in progress. Stopping the server (Ctrl+C) also terminates a running experiment.

Experiment names are restricted to letters, digits, and underscore, because `-` separates fields in output filenames.

### ollama_service.py

Checks that the local Ollama server is running and starts `ollama serve` if it isn't. `experiment.py` calls it automatically when an Ollama model is selected (so the web runner gets it too); it can also be run by hand.

```bash
python ollama_service.py [--url URL] [--wait SECONDS]
```

**Parameters:**

- `-h, --help`: Show help
- `--url`: Ollama base URL (default `http://localhost:11434`)
- `--wait`: Seconds to wait for Ollama to become ready after starting it (default 30)

Exit code 0 if Ollama is running (or was started), 1 otherwise.

`ollama` is looked up on PATH, then at `%LOCALAPPDATA%\Programs\Ollama\ollama.exe`. The started server is detached with no window and is **left running** after the experiment ends (Ollama unloads idle models on its own); stop it from Task Manager or with `taskkill /IM ollama.exe /F`. Its output is appended to `ollama_serve.log` in the project folder.

### summarize.py

Parse all generated output files and create a results file (`<experiment>_<YYYYMMDDHHMMSS>_results.json`) containing items extracted from each file.

```bash
python summarize.py [OPTIONS]
```

summarize.py works on one **target folder**, `results/` unless `-t` names another. It reads the output files there, looks up each one's calls in the call log (MongoDB, matched on the file name; see "Call log: token usage and timing" under Output Files) and writes its summary files to the same folder. MongoDB must be running; if it cannot be read, summarize.py stops with an error and writes nothing.

**Summary file names.** Every file from one run shares a prefix: `<experiment>_<YYYYMMDDHHMMSS>` when all the summarized trials belong to one experiment (e.g. with `-e`, or a folder holding one experiment), otherwise `all_<YYYYMMDDHHMMSS>`. The stamp is when summarize.py ran, so earlier runs are never overwritten:

- `<prefix>_results.json`: every trial's metadata and items (after cleanup). Duplicate counts per trial: `duplicatedItems` is how many distinct items occur more than once, and `totalDuplicates` counts every occurrence after an item's first (`cat, cat, cat, dog, dog, eel` gives 2 and 3). These replace the single `duplicates` field (equal to `duplicatedItems`) in results files from before 2026-11-09.
- `<prefix>_quality.json` (when there are quality issues)
- `<prefix>_unique_items.txt`: each distinct item after cleanup (lowercased; invisible characters such as zero-width spaces, soft hyphens and variation selectors removed; punctuation, bullets, numbers and quotes stripped), sorted. Rules are documented in `cleanup_rules.json`. Line breaks inside an item are written as `\n`, so each line is one item. Lines end in CRLF on Windows.
- `<prefix>_unique_source_items.txt`: each distinct item exactly as the parser extracted it, before cleanup (original case and stray characters kept), sorted by its first run of letters ignoring case, so variants of one name sit together, then by the whole item, so the order is the same on every run (before 2026-11-16, items with the same first word, such as `77. Aardvark` and `80. Aardvark`, came out in a different order each run). Line breaks inside an item are written as `\n`, so each line is one item. Compare it with `_unique_items.txt` to see what cleanup changed.

`unique_source_items.txt` files written between 2026-08-17 and 2026-11-09 are wrong: a refactoring made them collect the cleaned items, so they hold the same items as `unique_items.txt` in a different order.

`_quality.json` files written before 2026-11-16 are missing issues for models whose stored names end in a date stamp (e.g. `claudehaiku4520251001`, `gpt41nano20250414`): every item-level issue (punctuation, length, preamble leaks, repeated characters and sequences) and every per-file format issue (`non-western-characters`, `single-span-tag`, ...) was recorded under the full model name but looked up under the shortened one, so none appeared. Their set-level issues (inconsistent case and format rules) were unaffected. Summarize again to get the complete file; `animals_100`, for example, gains 28 entries for Claude Haiku 4.5, which previously showed no item-level issues at all.

**Model names in summaries and reports.** Summaries, set reports and the HTML report show each model without its release date: only a trailing 8-digit date (YYYYMMDD) is removed, so `claudehaiku4520251001` is `claudehaiku45`, `gpt41nano20250414` is `gpt41nano` and `claude-3-5-haiku-20241022` is `claude-3-5-haiku` (`config.abbreviate_model_name`). Before 2026-11-16 every trailing run of 8 or more digits was removed, which also dropped a version written just before the date (`claudehaiku4520251001` became `claudehaiku`), so two versions of one model would have been merged. Summaries written before then use the old names as keys in `_quality.json`; `set_report.py` and `generate_report.py` still find them (`config.summary_model_keys`), and summarizing again gives the new names.

**Format styles.** Each trial's `formatStyle` (in `_results.json`, counted per set in `_quality.json` under `formatIssues`) describes how the response is laid out. Two trials in a set with different styles make the set inconsistent. For markdown (`.md`) the style comes from the kinds of line in the response: `bulleted list`, `numbered list`, `plain lines`, `bold lines`, or `mixed (...)` listing the kinds found (`mixed (numbered, plain)` is typically a preamble before a list; `fence` is a stray code-fence line), with ` in markdown backticks` added when the whole response is code-fenced. Summaries written before 2026-11-12 give `unknown` for every markdown output.

**Cleanup counts.** Rules that change individual items store the number changed in each trial's `cleanup` (`"Strip-Leading-Bullets": 12`); rules that act on the whole response store `true`. Since 2026-11-12 `Lowercase`, `Markdown-Strip-Bold-Tags`, `Markdown-Strip-Italic-Tags`, `Markdown-Strip-Bold-And-Italic`, `MD-Header-Removal` (header lines skipped), `HTML-Stray-Tag-Cleanup` and `Blockquote-Marker-Cleanup` store counts too; earlier summaries have `true` for them.

HTML outputs formatted as a table give one item per `<td>`/`<th>` cell (cleanups `Extract-From-Table-Tags`, `Extract-From-TR-Tags`, `Extract-From-TD-Tags`). Summaries written before 2026-11-10 treated table tags as invalid HTML. They counted every cell twice: once on its own and once inside a multi-line item for its row, which spilled over several lines of `unique_items.txt`. Six outputs in `results/` were affected. Re-run `summarize.py` to correct their counts.

For example, `animals_2611_20261109181500_results.json`. Summary files from before 2026-11-09 (plain `results.json`, `quality.json`, ...) are left as they are and can still be read. To summarize a chosen subset without touching `results/`, copy those output files into a folder of their own and pass it with `-t`; their call-log fields come from MongoDB as usual.

**Parameters:**

- `-t, --target DIRECTORY`: Folder to read output files from and write the summary files to (default `results`). It must exist; summarize.py exits with an error naming it otherwise.

- `--filter TEXT`: Filter files by string in filename (legacy)
- `--model TEXT`: Filter to include ONLY this model
- `-x, --exclude-model TEXT`: Exclude models by pattern (supports wildcards: `gpt*`, `*llama*`; can specify multiple times)
- `--format TEXT`: Filter by file format: the format's key, name, label or extension, in any case (`yaml`, `YAML`, `yml`; `numberedtext`, `txt1`). Before 2026-11-16 names had to match case exactly, so `--format yaml` and `--format numberedtext` found nothing.
- `-e, --experiment TEXT`: Include only this experiment; repeat for several (`-e animals_100 -e animals_30`). Before 2026-11-17 only one experiment could be given.
- `--timestamp TEXT`: Filter by timestamp
- `--temperature TEXT`: Include only this temperature; repeat for several. A number (`0.8`, or `08` as in filenames) or `default` for trials where no temperature was sent (`txx` files: Claude models, local models at their default, runs without `-t`). Before 2026-11-17 it took one number and could not select `txx` trials. Note that `t01`/`t08` files written before 2026-11-05 ran at the model default (temperature was not sent).

**Interactive mode** (no filters on the command line, no `--no-prompt`): summarize.py offers the experiments, models to exclude, and temperatures found in the target folder; enter numbers separated by spaces, or press Enter (or `0`) for the stated default (all experiments, exclude none, all temperatures). The temperature list includes "model default (txx: no temperature sent)" and marks values that include trials from before 2026-11-05. Every answer is applied: before 2026-11-17 the temperature choice was ignored (every temperature was summarized), `txx` trials were not listed, "0. (none/skip)" read like "temperature none", and choosing several experiments silently meant all of them. The summarize web front end (`summarize_server.py`) offers the same temperature list and passes every selected experiment and temperature (before 2026-11-17 it passed only the first of each).
- `--max-item-length INT`: Maximum allowed item length in characters (default 25)
- `-a, --analysis`: Generate data analysis report by model and temperature (default on)
- `--no-prompt`: Skip interactive prompting (use defaults or CLI args only)
- `-v, --verbose`: Show detailed summary output
- `-h, --help`: Show the options and exit

**Examples:**

Consolidate all files with analysis:
```bash
python summarize.py -a
```

Summarize the files in another folder, writing the summary files there:
```bash
python summarize.py -t subsets/animals_2611_t08 --no-prompt
```

**Quality issue types.** Every issue type summarize.py records is listed in `quality_issues.json` with its key, level (`item`: an item in a file; `file`: a whole output file; `set`: a trial set across its iterations), group, description and detecting function, in the order `_quality.json` lists them. `issue_registry.py` reads it; summarize.py stops with an error if code records a key the registry does not list, and `tests/test_issue_registry.py` fails if a registered key is no longer produced by any code. Keys are kebab-case (`preamble-leak`, `html-only-bold-tags`, `inconsistent-json-format`) since 2026-11-16; before then they mixed four styles (`preamble_leak`, `single-span-tag`, `HTML_Only_Bold_Tags`, `Markdown-Cleanup-Partially-Bold-Line`). Each renamed entry keeps its `old_key`, and `set_report.py` and `generate_report.py` translate old keys, so summaries written before the change still read correctly. Reports show an issue as its words in title case, with format names written JSON, HTML, CSV, YAML, Markdown, Text and Numbered Text: `inconsistent-json-format` is "Inconsistent JSON Format", `txt1-no-numbers` "Numbered Text No Numbers" (`issue_registry.issue_label`). An entry may give its own `label` where that rule would mislead: the issues about one particular HTML tag name the tag ("Items Not In <li> Tags", "HTML Only <b> Tags", and likewise `<i>`, `<em>`, `<u>`, `<pre>`). The HTML report (`generate_report.py`) and the set report (`set_report.py`, quality-issue table and "Format styles and flags" line) both show these labels; before 2026-11-16 the set report showed the raw keys. A new issue type needs an entry in `quality_issues.json`; `tests/test_issue_registry.py` also fails if a detector emits a key the registry lacks.

**Cleanup or quality problem.** How a model wrapped its items (in `<p>` tags rather than `<li>`, say) is recorded as a cleanup rule (`Extract-From-P-Tags`), not as a quality issue: if all 20 trials of a set did it, extracting the items is cleanup. If only some trials needed a rule, the set's output was inconsistent, and that is a quality problem: the set gets `inconsistent-<format>-format`, listing the rules that varied. A trial that does not produce its requested format at all (`html-no-markup` for an HTML trial, `txt1-no-numbers` for a numbered-text trial) is a quality problem for that format only. For this reason `single-span-tag` (each item in its own `<p>`, `<span>` or `<div>`) is retired since 2026-11-17: the registry keeps it with `"retired"` so older summaries are read, and readers drop it.

**Soft and hard standards.** A soft prompt only names the format, so a soft trial is a quality problem only if the format is missing altogether: `html-no-markup` (HTML), `txt1-no-numbers` (Numbered Text), `yaml-no-markup` (YAML, since 2026-11-17: plain lines with no YAML list) and `parse-failed`. CSV, Markdown and Text have no such check: any rendering is acceptable. A hard prompt is a specification, so every departure from it is a quality problem, recorded per trial as a `hard-spec-*` issue (since 2026-11-17; `hard_spec.py` against `formats.json` `hard_spec`): `capitalized`, `missing-fence` (JSON, YAML, CSV, HTML must be in a ```` ```json ````/```` ```yaml ````/```` ```csv ````/```` ```html ```` block), `unwanted-fence` (Text, Numbered Text, Markdown must not use ```` ``` ````), `items-share-lines`, `multiple-lines` (CSV: all items on one line), `trailing-comma` (CSV), `unwanted-markers` (Text: no bullets or numbers; HTML: unnumbered), `wrong-markers` (Numbered Text `N. `, Markdown and YAML `- `), `wrong-structure` (HTML `<html><body><ul><li>`) and `wrong-json-shape` (one key, `"items"`, holding an array). When the format is missing altogether only capitalization and fences are judged, so one failure is not reported several times. Stray punctuation is covered by the existing punctuation issues. Hard outputs written before the 2026-11-12 and 2026-11-17 revisions followed earlier wording, so they breach parts of today's spec by design (e.g. `"animals"` rather than `"items"` as the JSON key, a comma after every CSV item, fenced Markdown).

**Cleanup in the HTML report.** Each set's Cleanup tooltip lists quality problems in bold, then cleanup rules in words with the number of trials that needed them: `Extract from <p> tags (20)`, `Remove <br> tags (20)`, `Markdown header removal (3)` (`cleanup_labels.py`). A rule applied to fewer than all of the set's trials is listed among the quality problems as `Extract from <p> tags (14 of 20)`, and the indicator is red.

**Recovered failure patterns (quality issues):**

Some outputs are malformed or cut off. summarize.py recovers what items it can and records each pattern as a quality issue in the file's `formatIssues` and in the `_quality.json` file (shown in the report's quality section). Recovered items are kept, so item counts for such files include repeats.

| Quality issue | Pattern | What summarize.py does |
|---|---|---|
| `incomplete-response` | The model did not finish (call log: `responseComplete: false`, e.g. cut off at the output-token cap) | Flags it; items are parsed as usual |
| `repetition-loop` | The list ends in a short cycle (1-10 items) repeated 5+ times, or has 50+ items of which at most half are distinct | Flags it; items are kept |
| `unbalanced-codefence` | A lone code fence: an opening ```` ```json ```` never closed (truncated output) or a closing ```` ``` ```` with no opening one | Strips the fence, then parses (any format) |
| `json-truncated` | JSON cut off before its closing brackets, including mid-string (`..., "Fruit g`) | Drops the partial last item, closes the brackets, parses |
| `json-bracketed-keys` | Object keys wrapped in arrays: `{ ["zebra"]: "zebra" }` | Unwraps the keys; the values become the items |
| `json-string-salvage` | JSON no repair can parse, e.g. `{"[","zebra",...,"kangaroo"]"}` | Last resort: every quoted string containing a letter or digit, in order |
| `invalid-html-tags` | Text inside unrecognized tags, including a made-up tag left open around a whole newline-separated list (`<tongue>` ...) | Extracts the text; one item per line when no other unrecognized tag is nested inside |

A file whose content still yields nothing is reported as `parse-failed` and listed under "Files with 0 items".

Filter to specific experiment:
```bash
python summarize.py --experiment animals5
```

Filter to specific model and format:
```bash
python summarize.py --model gpt4 --format json
```

### color_picker.py

Interactive terminal tool to assign or randomize colors for each model in `models.json`. Colors are used in the HTML report to distinguish model outputs.

```bash
python color_picker.py
```

No command-line parameters. The interactive menu lets you:

- View all current model colors with terminal color swatches
- Edit the color for a specific model (enter hex or pick from a palette)
- Generate random colors for all models

### generate_report.py

Generate an interactive HTML report with visualizations from a summarize.py results file.

```bash
python generate_report.py -i <prefix_results.json> -o <report.html>
```

Without `-i`, the input is the **newest** `*_results.json` in the target folder (by the stamp in its name), or the newest `<experiment>_*_results.json` with `--experiment`; the file chosen is printed. If there is none, a legacy `results.json` is used, and failing that the program exits with an error naming the folder. The quality data comes from the matching `<prefix>_quality.json`, and the report is named after the input: `animals_2611_20261109181500_results.json` gives `animals_2611_20261109181500_report.html`.

**Parameters:**

- `--experiment TEXT`: Report on one experiment: read its newest `<experiment>_<stamp>_results.json` and keep only its trials (optional). With a legacy `results.json` the output is `report_{experiment}.html`.
- `-t, --target DIRECTORY`: Folder holding summarize.py's output (`*_results.json`, `*_quality.json`); the report is written there too (default `results`). Use the same folder as `summarize.py -t`.
- `-i, --input`: Path to a results file (default: the newest one in TARGET, as above); overrides `-t` for the input. The quality file is the one with the same prefix in the same folder (`quality.json` for a legacy `results.json`).
- `-o, --output`: Output HTML report path (default: named after the input, in its folder); overrides `-t` for the output
- `-h, --help`: Show the options and exit

**Viewing the report:**

Open the generated HTML file in a browser. For side-by-side comparison with independent filters, append `?cols=2` to the URL:
```
results/animals_2611_20261109181500_report.html?cols=2
```

Each plot container's header shows, for its combination: the trial count, then the Min, Max, Mean and StDev of items per trial, then the Total and Unique item counts. StDev is the sample standard deviation (n-1). With fewer than two trials it reads `n/a`.

**Examples:**

Default output:
```bash
python generate_report.py
```

Custom output:
```bash
python generate_report.py -i results/animals_2611_20261109181500_results.json -o reports/analysis.html
```

Report on a folder summarized with `summarize.py -t`:
```bash
python generate_report.py -t subsets/animals_2611_t08
```

### summarize_server.py (Summarize Results web front-end)

```bash
python summarize_server.py
```

Serves a browser front-end at http://localhost:5000 that runs `summarize.py --no-prompt -v` with the experiments, excluded models and temperature chosen there. No command-line parameters.

- **Target folder** (default `results`, relative to the project folder) is passed to summarize.py as `-t`. The checkboxes list the experiments, prompts, hardness values, models and temperatures found in that folder; after changing it, press **Reload**. A folder that does not exist is reported under the field.
- The form's settings, including the target folder, are saved in `results/summarize_config.json` regardless of the target.

### results_to_csv.py, results_to_csv_by_format.py, results_to_html.py, results_to_html_by_format.py, results_to_html_by_format_pct.py

Tabulate the items in a summarize.py results file: animals as rows, prompts (`*_csv.py`, `results_to_html.py`) or formats (`*_by_format*.py`) as columns. Each writes its file (`animals_by_prompt.csv`, `animals_by_format.csv`, `animals_by_prompt.html`, `animals_by_format.html`, `animals_by_format_pct.html`) next to the results file it read. These names are fixed, so a later run overwrites them.

```bash
python results_to_html.py -t results -e animals_2611
python results_to_csv.py path/to/animals_2611_20261109181500_results.json
```

**Parameters (all five):**

- `RESULTS_FILE` (optional): Path to a results file. Without it, the newest `*_results.json` in the folder (`-t`, or the current folder) is used, else a legacy `results.json`; the file chosen is printed.
- `-t, --target DIRECTORY`: Look in `DIRECTORY` (the folder `summarize.py -t` wrote to). Cannot be combined with `RESULTS_FILE`.
- `-e, --experiment NAME`: Use the newest `NAME_<stamp>_results.json`. Cannot be combined with `RESULTS_FILE`.
- `-h, --help`: Show the options and exit

### format_runner.py

Exercise format validators and cleanup functions against example files in
`format_examples/` without requiring any experiment infrastructure (no `results/`
directory, no models, no API keys).

```bash
python format_runner.py [--dir DIR] [-v]
```

**Parameters:**

- `--dir`: Directory containing example files (default: `format_examples`)
- `-v, --verbose`: Show cleanup keys, quality issues, and item metadata

**Examples:**

Run against the default `format_examples/` directory:
```bash
python format_runner.py
```

Run with full metadata output:
```bash
python format_runner.py -v
```

Run against a different directory:
```bash
python format_runner.py --dir my_examples -v
```

### format_examples/

Example input files used by `format_runner.py`. Files are named
`<label>.<ext>` where `<ext>` determines the parser and format validator
invoked. Currently contains one valid example per supported format:

| File | Format | Expected style / notes |
|---|---|---|
| `valid.txt` | plain text | plain text |
| `valid.txt1` | numbered text | numbered text |
| `valid.json` | JSON | multiple lines |
| `valid.yml` | YAML | leading hyphen |
| `valid_li_ul.html` | HTML | multiple lines |
| `valid_li_ul_body.html` | HTML | multiple lines |
| `valid_li_ul_body_html.html` | HTML | multiple lines |
| `valid.csv` | CSV | single row |
| `valid.md` | markdown | (unknown — no style validator) |
| `txt_numbered.txt` | plain text | mismatch: numbered items in a .txt file |
| `txt1_plain.txt1` | numbered text | mismatch: plain items in a .txt1 file |
| `json_codefenced.json` | JSON | mismatch: JSON wrapped in markdown backticks |
| `html_codefenced.html` | HTML | mismatch: HTML wrapped in markdown backticks |
| `yaml_codefenced.yml` | YAML | mismatch: YAML wrapped in markdown backticks |

### build_reference_names.py (reference list of organism common names)

Builds a reference list of English common names of organisms, to compare against the items the animals experiment returns. It downloads three free, open taxonomy databases the first time it runs (about 1.3 GB in total) and caches them:

| Source | Archive | Licence |
|---|---|---|
| GBIF Backbone Taxonomy (`gbif`) | `backbone.zip` (~970 MB): `VernacularName.tsv` + `Taxon.tsv` | CC BY 4.0 -- cite "GBIF Secretariat, GBIF Backbone Taxonomy" |
| NCBI Taxonomy (`ncbi`) | `taxdump.tar.gz` (~80 MB): `names.dmp` + `nodes.dmp` | Public domain |
| ITIS (`itis`) | `itisSqlite.zip` (~225 MB): `ITIS.sqlite` | Public domain |

All kingdoms are included (animals, plants, fungi, bacteria, ...). Group names such as "sharks", "birds" or "oaks" are kept unless `--species-only` is given. GBIF vernacular names without a language tag are left out.

Names are normalised the same way experiment items are: Unicode NFC, parenthetical content removed, outer quotes stripped, whitespace collapsed, lowercased. Internal hyphens and apostrophes are kept. Nothing is singularised: the sources often use plurals ("sharks") where models answer in the singular ("shark").

```bash
python build_reference_names.py                      # all sources, all names
python build_reference_names.py --sources gbif,ncbi  # a subset of sources
python build_reference_names.py --species-only       # drop group names
python build_reference_names.py --offline            # cached archives only
```

| Option | Default | Meaning |
|---|---|---|
| `--sources LIST` | `gbif,ncbi,itis` | Comma-separated sources to use |
| `--species-only` | off | Keep only species-level (and lower) names |
| `--output-dir DIR` | `reference/` | Where the outputs are written |
| `--cache-dir DIR` | `reference/downloads/` | Where downloaded archives are kept (excluded from git by `.gitignore`) |
| `--offline` | off | Do not contact the servers; use cached archives only |
| `-h`, `--help` | | Show help |

Outputs in `reference/`:

| File | Contents |
|---|---|
| `organism_common_names.txt` | Unique names, one per line, sorted -- same shape as `results/*_unique_items.txt` |
| `organism_common_names.tsv.gz` | Gzipped TSV (about 18 MB uncompressed): `name`, `kingdom`, `rank`, `sources`, `scientific_name`, one row per distinct name/kingdom/rank. Kingdoms use GBIF names for every source (NCBI's Metazoa becomes `Animalia`, and so on). Read it with `zcat`, or in Python with `gzip.open(path, "rt", encoding="utf-8")` |
| `organism_common_names.meta.json` | Build time, source URLs, licences, archive dates and counts |

Example comparisons (Git Bash):

```bash
# experiment items not found in the reference list (or use list_unmatched_items.py).
# _unique_items.txt files have CRLF line endings and the reference list has LF,
# so strip the CRs or nothing matches.
comm -23 <(tr -d '\r' < results/animals_2611_20261109185249_unique_items.txt) reference/organism_common_names.txt

# animal-only reference list from the TSV
zcat reference/organism_common_names.tsv.gz | awk -F'\t' 'NR>1 && $2=="Animalia" {print $1}' | sort -u > animal_names.txt
```

`comm` needs both files sorted in the same order. If it complains, re-sort both with `LC_ALL=C sort`.

### list_unmatched_items.py (experiment items missing from the reference list)

Prints the items in the newest summarize run's `<prefix>_unique_items.txt` that are not in `reference/organism_common_names.txt`. "Newest" means the same as for `generate_report.py`: the newest stamped `_results.json` in the folder, and that run's `_unique_items.txt`. Items go to stdout (UTF-8), and a summary line naming both files goes to stderr, so redirected output holds only the items.

```bash
python list_unmatched_items.py                     # newest run of any experiment
python list_unmatched_items.py -e animals_2611     # newest run of one experiment
python list_unmatched_items.py > unmatched.txt     # save the list
```

| Option | Default | Meaning |
|---|---|---|
| `-t`, `--folder DIR` | `results` | Results folder to search |
| `-e`, `--experiment NAME` | newest of any | Use the newest run of this experiment |
| `-r`, `--reference FILE` | `reference/organism_common_names.txt` | Reference list to compare against |
| `-h`, `--help` | | Show help |

### set_report.py (per-set cleanup and quality report with a model comparison)

Writes a Markdown report on one experiment. It shows which models seem most capable and which most erratic, and what cleanup and quality problems each trial set (model, temperature, format, hardness, prompt) had.

```bash
python set_report.py                    # list the experiments in results/ and prompt for one
python set_report.py -e animals_2611    # no prompt
```

Steps:

1. Without `-e`, it lists the experiments found in the output file names, with their file counts and newest timestamps, and prompts for a number.
2. It runs `summarize.py -e <experiment> -t <target> --no-prompt` (output streamed), so the report always reflects the current parsers and cleanup rules. This is the slow part: about 2.5 minutes for 6,720 outputs.
3. It reads that run's `<experiment>_<stamp>_results.json` and `_quality.json`.
4. It writes `<target>/<experiment>_<stamp>_set_report.md`. Here `<stamp>` is the timestamp of the experiment's **newest output file**, not the time of the run, so re-running on unchanged data overwrites the same report. Reports are not tracked (`.gitignore`: `*_set_report.md`).

Report contents:

- **Header**: source summary files, trial and set counts, and a warning naming any sets whose `tNN` trials were written before 2026-11-05. Those trials ran at the model's default temperature.
- **Model comparison, aggregated**: one row per model, each measure followed by the model's rank (1 = best; ties share a rank). Measures: clean trials (complete, at least one item, no repair cleanup, no file-level quality issue); trials needing repair; trials needing cosmetic cleanup; incomplete; repetition loop; parse failed (0 items); quality-issue instances per trial; mean item-count coefficient of variation within a set; sets with inconsistent format treatment; share of items in the reference list. The models may not share the same sets, so read this with the subdivided tables.
- **Model comparison, subdivided**: the same table for each format / hardness / prompt group, temperatures pooled, listing only the models with trials in that group.
- **One section per trial set**: items per trial (min, max, mean, StDev); format styles and file-level flags; how temperature applied, with trial counts (`sent 0.3`, `model default 0.6 (Modelfile)`, `model default (value not reported)`; for trials from 2026-11-13 on, which carry the call-log fields); cleanup tables by group with "trials affected / N" and items changed; quality issues with instance counts and up to 3 examples. Items changed reads *whole output* for rules that act on the response as a whole (tag, fence and CSV-row extraction, JSON repair), which have no per-item count.

Cleanup groups (the rule-group constants at the top of `set_report.py`; edit them when `cleanup_rules.json` gains a rule):

| Group | Meaning | Examples |
|---|---|---|
| Repair | The output was defective and had to be recovered | `JSON-Truncated-Recovery`, `HTML-PlainText-Fallback`, `Strip-Unbalanced-Codefence`, items outside list tags (`Extract-From-P-Tags`), invented tags |
| Cosmetic | Items needed tidying | `Lowercase`, `Strip-Leading-Bullets`, `Strip-Quotes`, `Strip-Leading-Numbers` (except numbered text) |
| Expected parsing | Normal extraction for the format | `Extract-From-LI-Tags`, `Extract-from-JSON-Codefence-Markdown`, `CSV-Parse-Single-Row`, `Strip-Leading-Numbers` for `.txt1` |
| Not counted | Detection only, reported as a quality issue | `Non-Western-Characters` |
| Unclassified | A rule missing from the groups; set_report.py prints a warning naming it | |

| Option | Default | Meaning |
|---|---|---|
| `-e`, `--experiment NAME` | prompt | Experiment to report on |
| `-t`, `--target DIR` | `results` | Folder holding the output files; summary files and the report are written there |
| `-r`, `--reference FILE` | `reference/organism_common_names.txt` | Reference list for the in-reference measure; the column is omitted if the file is missing |
| `-h`, `--help` | | Show help |

### token_report.py (token spend from the call log)

Reads the call log (MongoDB), prints token totals per group, and writes one CSV row per HTTP call. No prices are applied. The CSV holds everything a cost calculator needs: provider, the model asked for and the model that answered, service tier, input tokens with their cached and cache-write parts, output tokens with their reasoning part, outcome, duration and time.

```bash
python token_report.py                                 # every trial call in the log
python token_report.py -e animals_2612                 # one experiment
python token_report.py -r 20261112160059 --no-csv      # one run, totals only
python token_report.py --group-by model,prompt --include-checks
```

| Option | Default | Meaning |
|---|---|---|
| `-r`, `--run-id ID` | all | Only calls from this run (its manifest id). Repeatable |
| `-e`, `--experiment NAME` | all | Only calls for this experiment. Repeatable |
| `-m`, `--model NAME` | all | Only calls to this model, full name as sent (e.g. `claude-opus-5-5`). Repeatable |
| `--group-by FIELDS` | `model,formatHardness,format` | Comma-separated fields to total by: `model`, `servedModel`, `provider`, `experiment`, `prompt`, `formatHardness`, `format`, `temperature`, `effort`, `testRunId`, `purpose` |
| `--include-checks` | off | Also count the access-check calls `experiment.py` makes before a run. These carry no run id, so `-r` leaves them out |
| `--csv PATH` | `results/token_calls_<YYYYMMDDHHMMSS>.csv` | Where to write the per-call CSV |
| `--no-csv` | off | Print the totals only |
| `-h`, `--help` | | Show help |

Table columns: the group fields, `trials` (distinct output files), `calls` (HTTP requests), `failed` (calls without a successful reply: timeouts, connection failures, HTTP errors), `input`, `cached`, `cacheWrite`, `output`, `reasoning`, and `output/trial` (mean output tokens per trial). CSV columns: `sentAt`, `testRunId`, `outputFile`, `purpose`, `provider`, `model`, `experiment`, `prompt`, `format`, `formatHardness`, `temperature`, `effort`, `think`, `numCtx`, `timeLimitSeconds`, `maxOutputTokens`, `attempt`, `httpTry`, `servedModel`, `requestId`, `serviceTier`, `responseCode`, `outcome`, `seconds`, `responseComplete`, `incompleteReason`, `inputTokens`, `outputTokens`, `reasoningTokens`, `cachedInputTokens`, `cacheWriteTokens`, `totalTokens`, `estimatedFields` (token columns that are estimates, e.g. `reasoningTokens` for local thinking models). An unreported value is an empty cell.

## Output Files

Output files are named with the pattern:
```
YYYYMMDDHHmmss-experimentname-promptname-hardness-modelname-tNN-ii.ext
```

Where:
- `YYYYMMDDHHmmss`: Timestamp with seconds
- `experimentname`: Experiment name
- `promptname`: Prompt file name without extension
- `hardness`: Format hardness -- `fs` (soft) or `fh` (hard); see `--format-hardness` under experiment.py
- `modelname`: The model's full name in filename form.
  - `:` and `/` become `_`; `.` and `-` are removed (filenames are split on `-`). For example `qwen3:8b` becomes `qwen3_8b`, `deepseek-r1:8b` becomes `deepseekr1_8b`, and `gpt-4.1-mini-2025-04-14` becomes `gpt41mini20250414`.
  - Before 2026-11-13, `:` and `/` were removed too (`qwen38b`). That let `qwen3:14b` and `qwen3.1:4b` share a name, so local models' new outputs are named differently from their old ones (`llama3.1:8b`: `llama318b` before, `llama31_8b` now).
  - Reports still recognise both forms for colors and settings. A resume does not find old-form files, so start new runs under a new experiment name.
  - `experiment.py` stops before running if two models in models.json would share a filename form.
- `tNN`: Temperature component (2 digits for supported models, "xx" for unsupported)
- `ii`: Iteration number (01-99)
- `ext`: File extension based on format

Example:
```
20260216175230-animals5-animals-fs-gpt4-t10-01.json
20260216175231-animals5-animals-fh-llama-txx-02.txt
```

### Call log: token usage and timing

Since 2026-11-12 an output file is only the response text. Everything else about the calls that produced it is in the MongoDB call log (see "Call log" under Configuration): one record per HTTP request, with the request, the provider's full reply and its timing, keyed by the output file's name (`metadata.meta.outputFile`).

`summarize.py` works out these fields from a trial's records and puts them into its metadata in `_results.json`:

| Field | Meaning |
|---|---|
| `responseComplete`, `incompleteReason` | Whether the model finished, and why not (`length`, `max_tokens`, `refusal`, ...) |
| `servedModel` | The model the provider says answered (the reply's `model` field), which can differ from `model`, the name asked for (new 2026-11-12) |
| `temperatureSource`, `temperatureSent`, `defaultTemperature` | How temperature applied (since 2026-11-13). `temperatureSource` is `sent`, with the value in `temperatureSent`; or `model default`, with the default's value in `defaultTemperature` where known (local models, from the Modelfile) |
| `runConditions` | The model's run conditions for the run (since 2026-11-13; see "Run conditions" under Configuration): `ollamaVersion`, `digest`, `family`, `parameterSize`, `quantization`, `maxContext`, `loadedContext`, `gpuShare`, `loadSeconds`, `modelfileParameters`, `supportsTemperature` (cloud models have only the last) |
| `maxOutputTokens` | The output-token cap sent |
| `effort` | The thinking effort sent (Claude models with `effort` in models.json only) |
| `think`, `numCtx`, `timeLimitSeconds` | For local models: the thinking setting, context window and time limit sent (see "Local models" under Configuration) |
| `usage` | Tokens for the trial, normalized across providers and summed over every call that got a reply: `inputTokens` (the whole prompt, cached or not), `outputTokens` (everything generated, reasoning included; what is billed), `reasoningTokens` (the reasoning part, where reported), `cachedInputTokens` (the part of the prompt read from a cache), `cacheWriteTokens` (the part written to a cache; Anthropic only), `totalTokens`, `outputChars` (length of the saved text), and `estimated` (the fields that are estimates rather than counts, present only when there are any: `reasoningTokens` for local thinking models, `outputTokens` for a local reply cut off at the time limit) |
| `timing` | `startedAt` (first send) and `finishedAt` (end of the last call), local time with UTC offset; `wallSeconds` between them (retries and the waits between them included); `attemptCount`; `httpCalls` (HTTP requests, transient-error retries included); and the provider's server-side timings for the final reply: `serverSeconds`, `loadSeconds` (model load), `promptEvalSeconds`, `evalSeconds` |

Usage is normalized when it is read, from the provider's unchanged reply, so a change to the normalization applies to all past calls. Fields a provider does not report are `null`:

| | Ollama | OpenAI | Anthropic |
|---|---|---|---|
| `inputTokens` | `prompt_eval_count` | `prompt_tokens` | `input_tokens` + cache reads + cache writes |
| `outputTokens` | `eval_count` | `completion_tokens` | `output_tokens` |
| `reasoningTokens` | null (not reported apart) | `completion_tokens_details.reasoning_tokens` | `output_tokens_details.thinking_tokens` |
| `cachedInputTokens` | null | `prompt_tokens_details.cached_tokens` | `cache_read_input_tokens` |
| `cacheWriteTokens` | null | null | `cache_creation_input_tokens` |
| server timings | from Ollama's durations | null | null |

Notes:
- **Token counts:** each provider counts with its own tokenizer, so counts measure spend but do not compare text length across model families; use `outputChars` for that.
- **Timed-out attempts:** these report no tokens, so they add only time to the trial.
- **First trial after a model load:** on Ollama, `loadSeconds` makes up most of the time (about 9.5 of 9.9 seconds for a short llama3.1:8b reply). Leave it out when comparing generation speed.
- **Cloud models:** `wallSeconds` includes network delay and queueing.

`token_report.py` gives token totals by model, format and hardness, and a per-call CSV for working out cost.

**Outputs from before 2026-11-12** have no call-log records, so their trials in `_results.json` have none of these fields: `responseComplete` is absent (set_report.py counts that as complete) and there is no usage or timing. The sidecars they used to have (`results/meta/*.meta.json`, written from 2026-06-09) are no longer read or written.

### Experiment logs

For each model and experiment, `experiment.py` also writes `results/<timestamp>-<experiment>.log`. It lists the prompts, formats, temperatures, and iterations, the number of files generated per (temperature, prompt) combination, the model's run conditions (since 2026-11-13: how temperature applied, and for a local model the Ollama version, digest, quantization, context, GPU share, load time, thinking, time limit and Modelfile sampling defaults), the files containing non-ASCII characters, and totals. A resumed run reuses the original timestamp, so it **appends** a "later run" section to the same log instead of overwriting it. Logs are ignored by `summarize.py`.

Logs written before 2026-11-05 describe only the **last** temperature/prompt combination of each experiment (and a resumed run could overwrite them), so their file counts undercount what was generated.

## Workflow

1. Create prompt files (e.g., `animals.prompt`)
2. Run experiments to generate output files:
   ```bash
   python experiment.py -m gpt4 -f all -p animals.prompt -e "animals5" -i 5
   ```
   or use the browser front-end: `python experiment_server.py`
3. Consolidate results from output files:
   ```bash
   python summarize.py -a
   ```
4. Generate HTML report from the newest results file:
   ```bash
   python generate_report.py
   ```

To work on a subset of outputs in a separate folder, pass the same `-t FOLDER` to `summarize.py`, `generate_report.py` and the `results_to_*.py` scripts.

## Tests

`tests/test_experiment.py` holds end-to-end characterization tests for `experiment.py`. Each scenario runs the real CLI in a temporary folder with a fake model (no network or API cost) and compares the console output, every file written under `results/`, the saved run config, and each run's manifest items and progress log against a recorded snapshot in `tests/snapshots/`. Further tests check unfinished-run detection (`run_manifest.manifest_status`) for an interrupted run, a killed run, and a pre-manifest `.experiment_last_run.json`.

```bash
python -m unittest discover -s tests -v
```

After an **intended** behaviour change, re-record the snapshots and review the diff before committing:

```bash
UPDATE_SNAPSHOTS=1 python -m unittest discover -s tests
```

(PowerShell: `$env:UPDATE_SNAPSHOTS=1; python -m unittest discover -s tests`, then `Remove-Item Env:UPDATE_SNAPSHOTS`.)

`tests/test_build_reference_names.py` holds unit tests for `build_reference_names.py`: name normalisation, the `--species-only` filter, NCBI kingdom lookup and argument checking. They need no network access or archives.

`tests/test_item_cleanup.py` checks the Strip-Invisible-Characters rule, on its own and within `process_and_track`.

`tests/test_format_registry.py` checks `formats.json` and `format_registry.py`: every format has a parser and a style detector and every parser a format, the `.yaml` alias, every format name used by code tables (style detectors, codefenced formats, set_report exceptions) exists, a missing field or shared extension is reported, lookups ignore case with one fallback (`unknown`), the `--format` filter accepts a key, name, label or extension, generate_report's extensions, labels and colours, and that a format-rule inconsistency makes a trial set inconsistent for every checked format (CSV and numberedText included).

`tests/test_temperature_filters.py` checks summarize.py's experiment and temperature filters: filter spellings (`0.8`, `08`, `default`, `txx`), the temperature menu (model default listed, pre-2026-11-05 values marked), filtering on several experiments and temperatures, the interactive menu applying its answers (with the new skip wording), a bad `--temperature` value refused, and the summarize server passing every selection.

`tests/test_server_target.py` checks the target folder in the web front-ends: `resolve_target` (relative, absolute, default) is shared by both servers; the experiment server passes `--target` only for a non-default folder, refuses a file, and lists existing experiments from the chosen folder.

`tests/test_hard_spec.py` checks that every format has a hard spec that a correct response meets, that a breach of each requirement is caught (capitals, fences present or missing, layout, trailing comma, markers, HTML structure, JSON shape), that a missing format is judged only on capitals and fences, that only hard trials are checked, and that YAML with no list is `yaml-no-markup`.

`tests/test_issue_registry.py` checks `quality_issues.json` and `issue_registry.py`: every registered issue type is produced by some code and no code still uses an old key, format-inconsistency issues are set-level, malformed entries are rejected, recording an old key fails, labels follow the display rule, and both reports read summaries with old keys.

`tests/test_blank_lines.py` checks that no tracked Python file in this folder has excess blank lines (PEP 8: at most 2 before top-level code, 1 before indented code, none at the end of a file); a failure names each file and line. Refactors that remove a function tend to leave its blank lines behind.

`tests/test_trial_keys.py` checks the trial key and the aggregation tables keyed by it: the key shortens the model name (only the 8-digit release date is removed, so `claudehaiku4520251001` gives `claudehaiku45`) and makes the temperature a string; `set_report.py` and `generate_report.py` read summaries keyed by the current or the pre-2026-11-16 model name; a date-stamped model's item-level issue, per-file format issue, format-style counts, cleanup-rule counts and item counts all reach the quality output; reading the quality tables creates no entries; the first source file of an issue is kept; and an unknown issue type is rejected.

`tests/test_summary_order.py` checks that summary output does not depend on set order: source items with the same first word, and quality-issue instances that differ only in case, come out in one fixed order.

`tests/test_set_report.py` checks `set_report.py`: rule grouping (including the `.txt1` exception and the fallback for unlisted tags), rule tallies, the clean-trial test, ranking with ties, the measures, loading and report assembly.

`tests/test_markdown_style.py` checks markdown style detection (single-kind, mixed and code-fenced responses). `tests/test_item_cleanup.py` also checks the item counts recorded by `Lowercase`, the markdown rules and the stray-tag/blockquote rules.

`tests/test_call_log.py` checks the call log without network or MongoDB: with the call log's `logged_requests` set-up, credentials are redacted in what is stored (and the request sent keeps them) and a failed insert raises with the response attached; the `logged_requests` commit is reported (`logged_requests`' own tests are in its repository); replies from each provider are parsed (text, completion, usage, served model), 429/5xx are retried and 400 is not, a trial's metadata is worked out from its records (a timeout then a reply), and `token_report.py` totals and filters. Its local-model tests check that the provider comes from models.json (gpt-oss:20b goes to Ollama), that a streamed reply is assembled and cut off at the time limit (saved as incomplete, with output tokens estimated), that reasoning tokens are estimated from the thinking text, that `num_ctx` and `think` are sent, and the settings check against Ollama's model description. `tests/test_experiment.py` also checks that each call carries its trial's call-log metadata, that `experiment.py` calls no model when MongoDB is unavailable, and that a call-log failure mid-run stops the run and saves the unrecorded reply.

`tests/test_run_conditions.py` checks temperature parsing messages, that a frozen models.json ignores later edits, run conditions (a local model's digest, Modelfile defaults, GPU share and load time; the temperature line for sent, not accepted and model-default cases), the temperature fields summarize.py adds to trials, the set report's temperature note, and reading Modelfile parameters. `tests/test_experiment.py` also checks that a model answering 404 is skipped after one call while the other model runs.

`tests/test_html_tables.py` checks that HTML tables give one item per cell (header cells included, bold inside cells, lists still taking priority) and that `_unique_items.txt` escapes line breaks inside items.

## Architecture

- `experiment.py`: CLI entry point for batch LLM generation using Click; runs the model → experiment → temperature → prompt file → hardness → format → iteration loops
- `experiment_prompts.py`: Interactive input for `experiment.py` (prompts for missing parameters with the previous run's values as Option 0, yes/no confirmations, model access report)
- `experiment_files.py`: Output filename construction, resume scanning of `results/`, the list of output series a run produces, and saving/loading `.experiment_last_run.json` (saved at run start, marked completed at the end)
- `run_manifest.py`: Run manifest (`runs/<start>.manifest.json`, one item per output), the per-output progress log (`runs/<start>.progress.log`), and the status of the most recent run (done/missing outputs) used by the web front-end and the CLI
- `experiment_server.py` + `experiment_frontend.html`: Flask web front-end that builds and runs `experiment.py` commands and streams their output
- `summarize.py`: Parser for output files, consolidates results into JSON with quality analysis
- `trial_loading.py`: Reads output files into trials for summarize.py and adds each trial to the aggregation tables
- `data_models.py`: Shared data types: `TrialKey` (model, temperature, format, hardness, experiment, prompt; built only by `TrialKey.from_metadata` / `of_trial`), `ItemCountKey`, `QualityContext` (quality issues and their source files, per trial set), `Trial`, `TrialSet` and summarize.py's option bundles. The aggregation tables are flat dicts keyed by `TrialKey`.
- `reporting.py`: summarize.py's verbose analysis report (`-a -v`)
- `file_io.py`: Writes summarize.py's summary files, and names and finds them (`<experiment|all>_<stamp>_` prefix, newest-file lookup used by `generate_report.py` and the `results_to_*.py` scripts)
- `process_single_file.py`: Orchestrates single-file parsing (format detection, per-format parser dispatch via `PARSERS`, item cleanup/quality pipeline, filename metadata extraction)
- `hard_spec.py`: Checks of a hard-prompt trial against its format's hard specification (`formats.json` `hard_spec`), recorded as `hard-spec-*` issues
- `cleanup_labels.py`: Cleanup rule names as the HTML report shows them (`Extract-From-P-Tags` -> "Extract from <p> tags")
- `issue_registry.py`: The quality issue types from `quality_issues.json`: kebab-case keys, labels for reports, old keys translated
- `format_registry.py`: Every per-format fact (extension, aliases, name, label, colour, inconsistency issue), read from `formats.json` and checked on load; lookups by extension or name ignore case
- `format_detection.py`: Detects a file's intended format from its extension and validates/detects its actual content style
- `json_parser.py`, `csv_parser.py`, `yaml_parser.py`, `html_parser.py`, `text_parser.py`, `markdown_parser.py`: Format-specific item extraction, one module per output format
- `parsing_common.py`: Parsing helpers shared by two or more format parsers (nested-list flattening, single-row/one-per-line extraction)
- `item_quality.py`: Format-agnostic item-level quality detectors (punctuation, markup artifacts, repeated characters, case)
- `item_cleanup.py`: Format-agnostic item cleanup transforms (strip punctuation/bullets/numbers/quotes, lowercase)
- `set_report.py`: Markdown report per trial set (cleanup by group, quality issues) with a model comparison; runs `summarize.py` first
- `generate_report.py`: Generates interactive HTML reports using Plotly with dual-column comparison mode
- `color_picker.py`: Interactive terminal tool for assigning and randomizing model colors in `models.json`
- `ollama_service.py`: Detects whether the local Ollama server is up and starts `ollama serve` (detached) if not; Ollama control requests (version, model description, digest, loaded models and GPU share, preloading a model, Modelfile parameters)
- `run_conditions.py`: Records each model's run conditions at the start of its turn (call log, console, experiment log) and preloads local models
- `providers.py`: Providers for Ollama, OpenAI and Anthropic, all called over HTTP through the call log (with retries for transient HTTP errors); each call returns a `ModelResponse` with token usage normalized across providers, the raw provider figures and the model that answered. Ollama replies are streamed and cut off at the time limit; `num_ctx` and `think` come from models.json. The reply parsers are also used to read the call log back
- `model_checks.py`: Checks before a run: starts Ollama if needed, checks local models' settings against Ollama, and the access check of each model
- `call_log.py`: The call log: sends each model request through `logged_requests` (set up with `strict=True`, so a failed write stops the run), records requests that got no response, checks that MongoDB is up (starting its service if needed), raises `CallLogUnavailable` when it is not, and reports which `logged_requests` commit is in use
- `call_records.py`: Reads the call log back: per-trial fields for `summarize.py` (completion, served model, usage, timing) and per-call rows for `token_report.py`
- `token_report.py`: Token totals and per-call CSV from the call log
- `config.py`: Configuration loading from `models.json` and `formats.json`, shared utilities
- `utils.py`: Shared utility functions (error formatting, stderr output)
- `check_for_models.py`: Ollama connection checker and model tester
- `query_models.py`: Quick model query tool for Ollama and configured shortcuts
- `analyze_isolation.py`: Developer diagnostic script; analyzes `experiment.py` for state carryover risks
- `models.json`: JSON configuration file with model shortcuts, colors, and provider settings
- `formats.json`: The output formats: every per-format fact and the format instructions (see "Output Formats")
- `quality_issues.json`: The quality issue types: key, old key, level, group, description, detecting function (see "Quality issue types")
