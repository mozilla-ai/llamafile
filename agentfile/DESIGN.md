# agentfile — design

agentfile is a self-contained, multi-platform APE binary that runs a focused
agent loop from a single CLI invocation. The product promise: preconfigure an
agent (model + system prompt + tool allowlist) and share it as **one file**
that runs anywhere, llamafile-style.

Upstream llama.cpp ships the tools (server tools, isolation runtimes,
`permission_write` metadata) and a thin client-side agent loop in its web
UI. What it does not have, and what agentfile is for: a serverless one-shot
CLI, single-file packaged agents, session/trace recording, and KV-warm
packaging. agentfile is **the file format for shipping agents**, not
another harness.

## Decisions

1. **agent.cpp** provides the loop and the model wrapper: a submodule
   plus local patches (`agent.cpp.patches/`), no vendored fork. Fixes to
   agent.cpp's own bugs, and what it needs to build against a llama.cpp
   version, go upstream.
2. **Tools come from llama.cpp's server tools** through one adapter.
   agentfile's own tools are written as `server_tool` subclasses, so the
   adapter is the only bridge.
3. **Interaction**: unix-tool one-shot by default, `-i/--interactive`
   opt-in. No TUI.
4. **Network**: `http_fetch` and `web_search` are built in, over HTTPS
   via mbedtls. No host `curl`: it would break the single-file promise.
5. **Packaging**: `.args` plus zipalign, as llamafile does.
6. **Records**: two existing formats, nothing invented: pi's session
   format and OTLP/JSON spans, written without the OTel SDK.
7. **API drift**: depending on server-tools internals is a conscious
   choice. We can pin, or start vendoring, if they churn too hard.
8. **Models from Hugging Face**: `-hf` goes through llama.cpp's
   `common_models_handler_init` and `common_models_handler_apply`, the
   two calls `common_params_parse` makes once it has the flags. A
   repository resolves to the same file, in the same cache, as in
   llamafile and llama-server, and upstream fixes arrive with each sync.

## Architecture

One translation unit, `agentfile.cpp`, plus headers:

- `server_tools_adapter.h`: `ServerToolbox` owns llama.cpp's
  `server_tools` registry plus the native tools; `ServerToolAdapter`
  exposes one tool as an `agent_cpp::Tool`. Every call goes through
  `server_tools::handle_post`, the handler behind llama-server's
  `POST /tools`: upstream drops the keys the model must not set (`cwd`,
  `runtime`, `resp_type`), routes the call to the `--tools-runtime`
  isolate and maps exceptions to error responses. The request body is
  also the json boundary: agent.cpp speaks `nlohmann::json`, server
  tools llama.cpp's `common_json`.
- `tools/`: native tools (`get_datetime`, `http_fetch`, `web_search`).
  They stay here because llama.cpp keeps its server tools to minimal I/O
  and shell tools, and sends date/time and web search to MCP or the web
  UI.
- `callbacks/`: agent.cpp callbacks, registered in this order:
  session recorder, confirmation, progress, iteration cap, trace, error
  recovery. The trace comes after the confirmation so tool spans
  measure execution, not the time the user spent deciding, and after the
  iteration cap so the call the cap refuses gets no chat span. Error
  recovery comes after the observers so they record a failed call as
  failed before it is handed back to the model.
- `util.h`: terminal escaping (`terminal_text`), asking on the terminal
  (`ask_terminal`), ids, timestamps.

The toolset and the record files are set up before GPU init and the
model load, so a bad `--tools`, `--tools-runtime`, `--session` or
`--trace` value fails at once.

### agent.cpp patches

The build compiles `src/model.cpp` and `src/agent.cpp` against llamafile's
`llama.cpp/` (never agent.cpp's own `deps/llama.cpp`), so the submodule
sits at an upstream commit written for that llama.cpp version. When a
llama.cpp bump breaks them, fix agent.cpp upstream and move the submodule.
Upstream agent.cpp provides the sampling and the reasoning handling:

- **Sampling**: tool calls are sampled under the chat template's
  tool-call grammar, set up as llama-server does. A lazy grammar stays
  dormant inside a reasoning block. A response can hold several tool
  calls when the template supports that, and the loop runs each of them.
- **Reasoning round-trip**: replies are parsed with reasoning extraction,
  so `<think>` blocks land in `reasoning_content`. Re-renders then stay
  byte-stable and the KV prefix survives turns; on hybrid models
  (Qwen3.5) a rewind is a full re-prefill. Rejected alternative: an
  append-only token stream that never re-renders history. It bloats the
  context with old reasoning, fights the template's seams, and breaks as
  soon as context trimming edits history.
- `ModelConfig::enable_thinking`, for `--think`.

One patch is left (`src_model.cpp.patch`), for a behaviour that is
agentfile's own:

- **Parse failures** don't end the loop: on refusal the content is kept,
  the reasoning is split off, and `<tool_call>{json}</tool_call>` blocks
  are lifted out by a heuristic scan. A reply that ends inside a
  reasoning block it never closed, with nothing else, is taken as the
  answer. The scan runs only when the parser failed, the reply was
  sampled without a tool-call grammar (no tools offered, or a template
  that gives none), or the reply was such an unclosed block. A
  `<tool_call>` the scan can't lift rethrows the parse error (exit 2).
  Recovered arguments keep the model's key order, so the next prompt
  matches the KV cache.

## CLI

- One-shot by default. The final answer goes to **stdout**; progress,
  confirmations and errors go to **stderr**, so the answer pipes cleanly.
  On a terminal the answer is escaped with `terminal_text`, so model text
  can't erase or restyle the tool lines above it; piped output is
  unchanged.
- No `-p` and stdin not a tty: stdin is the prompt.
- `-i/--interactive`: after each answer, ask for the next message on the
  terminal (`ask_terminal`: the answer comes from stdin, or `/dev/tty`
  when stdin was a pipe; the question goes to stderr, or to that same
  terminal when stderr is redirected). Empty line or EOF ends the session, and so does
  an error in a follow-up turn, with the same exit code as a one-shot run. Turns reuse the same `messages`, so
  the KV prefix carries over. `--max-iterations` is a per-turn budget.
- Parsing is **last-wins**, and every mode flag has an inverse
  (`--confirm` for `--yes`, `--no-interactive`, `--no-think`), so
  packaged `.args` defaults (prepended by `cosmo_args`) can be
  overridden, except what `.args` fixes after `...` (see Packaging).
- `--system-file PATH` reads the system prompt from a file, `/zip/` paths
  included. It and `-s` set the same prompt; only the winner's file is
  read, after parsing.
- The model comes from `-m PATH` or `-hf REPO[:QUANT]` (with `-hff`,
  `-hft`, `--offline`); see Packaging for which one wins. For `-hf`,
  agentfile fills in the few `common_params` fields llama.cpp's model
  handler reads, with the mmproj left out (agent.cpp is text-only). The
  handler's two steps are split around the record files:
  `common_models_handler_init` resolves the files from the repository's
  listing (or the cache, when offline or unreachable) before them, so a
  missing repository, quant or file fails at once (exit 3), and gives
  the model name the records use; `common_models_handler_apply`
  downloads after them. llama.cpp draws its progress bar on stdout, and
  only on a terminal, so with stdout piped `DownloadProgress`
  (`download_progress.h`) reports on stderr.
- `-c/--ctx-size` defaults to `kDefaultCtx` (65536, room for a few full
  `http_fetch` results plus history). The context never exceeds the
  model's training context, the default included; `0` asks for exactly
  that. `-c` and `--max-iterations` take non-negative integers only.
- Exit codes: `0` ok, `1` usage error, `2` agent error, `3` other error,
  `4` `--max-iterations` reached.
  - Declining a confirmation is not an exit: the model gets
    `{"skipped": "declined by the user; do not retry this call"}` and
    decides how to continue. Models do retry anyway, so the third reply
    with a declined call ends the run (exit 2). An approved call starts
    the count again, and so does the next prompt of a session; replies
    that ask nothing leave it as it is. A reply with several guarded
    calls asks about each one and counts once, at its first declined
    call.
  - No answer at all (no terminal, or EOF at the prompt) ends the run
    (exit 2): every later guarded call would go unanswered too.
  - The confirmation discards anything typed before it appeared, so text
    typed ahead can't answer it.
  - A failed tool call (a tool the model doesn't have, arguments that
    are not JSON) goes back to the model as an error result. Four
    failures in a row end the run (exit 2).

### stderr verbosity

- `--quiet`: nothing except, under `--yes`, a one-line `[tool --yes]
  args` audit record per destructive call.
- Default: a progress line before and after each tool call; `--think`
  reasoning, dimmed.
- `-v`: also truncated tool results; llama.cpp's own warnings and errors
  (`llama_log`: why a model fails to load); and `common_log` messages
  below errors (such as a reply the chat parser refused). `common_log`
  can quote model output and prints it unescaped, hence only on request;
  the `llama_log` lines go through agentfile's callback and are escaped.
- `-vv`: also llama.cpp's info log (model metadata), and everything the
  GPU backends log. Those are DSOs that call log callbacks from native
  code, where only llamafile's no-op callback is safe, so they cannot be
  filtered: silent below `-vv`, their own unescaped logger at `-vv`.

Model and tool text on stderr goes through `terminal_text`: under `--yes`
these lines are the only record of a call.

## Session records & tracing

### Session records: pi session-format v3 (JSONL)

`--session FILE` writes the conversation in [pi](https://pi.dev)'s session
format (`pi/packages/coding-agent/docs/session-format.md`, `version: 3`),
so sessions open in pi (`/import`), export to HTML, and can be compared
with pi's own runs.

- Header `{"type":"session","version":3,"id":…,"timestamp":…,"cwd":…}`,
  then tree-linked `user`, `assistant` and `toolResult` entries. The
  history is linear: each `parentId` is the previous entry.
- `provider` is `"agentfile"`, `model` the GGUF basename. Costs are zero,
  and so is token usage: agent.cpp doesn't expose per-call counts.
- A failed tool call is `isError: true` with the message, pi's own shape.
  The model gets the same error as `{"error": true, "tool": …,
  "message": …}`.
- Risk: an application format owned by Earendil, with migrations. We pin
  v3 and revisit when pi bumps.

### Spans: OTLP/JSON with GenAI semconv

`--trace FILE` writes one `ExportTraceServiceRequest` per line, OTLP's
JSON encoding. The OTel Collector ingests it with the `otlpjsonfile`
receiver.

- Span structure and attributes follow agent.cpp's `examples/tracing`:
  `invoke_agent` → `chat` / `execute_tool`, GenAI semantic conventions.
- No OTel SDK, protobuf or curl: OTLP/JSON needs only a JSON library.
  Span and trace ids are random hex.

## Tools

The set comes from the toolbox (`-h` lists it). Tools with
`permission_write` (writes, shell, network) ask for confirmation before
each call unless `--yes`. `--tools` takes `all`, `read_only` (every tool
without `permission_write`) or a list of names; an unknown or unavailable
name is an error, not a smaller toolset.

### http_fetch

GET only. The body is capped at `kMaxBody` (64 KB; the download stops
there, the result says `truncated`). 30 s timeout. Redirects are reported
as `redirect_to`, not followed, so every fetched URL is one the model asked
for and the confirmation prompt showed. The prompt also names the host the
URL connects to. The model gets the raw body: no HTML-to-text. A binary
body (an image, audio, video, font or PDF by its `Content-Type`, or any
body with a NUL byte) stops the download and is not returned: the result
has status, headers and a note instead, since escaped binary would
overflow the context.

### web_search (SearXNG)

- Arguments: `query` (required), `page` → `pageno`, `time_range`
  (`day|month|year`), `categories`.
- The instance is **not** a tool argument, so the model can't choose
  where queries go: `--searxng-url URL` or `SEARXNG_URL`. With neither,
  the tool isn't registered (no dead tool in the schema).
- `GET {base}/search?format=json&…`. Returns one page of results as
  `title`, `url`, `snippet`, `engine`; snippets are capped at
  `kMaxSnippet` bytes.
- HTTP 403 gets a message saying the instance must enable `json` under
  `search: formats:` in `settings.yml` (public instances usually don't;
  self-hosted is the expected deployment).

## Security model

agentfile does **not** sandbox itself: there is no `pledge()`/`unveil()`
call in it, so every tool runs with the invoking user's permissions.

- The confirmation prompt for `permission_write` tools is the only gate.
  `--yes` removes it; under `--yes --quiet` each such call is still logged
  to stderr, one line each.
- Tool inputs go through llama-server's own handler, which drops
  model-supplied `runtime`, `cwd` and `resp_type`. The confirmation prompt
  shows the arguments as the tool will get them.
- Isolation, when wanted, comes from `--tools-runtime`, with llama-server's
  specs, checked at startup:
  - `docker-container:ID` attaches to a running container;
  - `docker:IMAGE` starts a container and stops it on exit (podman
    likewise);
  - `ssh:TARGET` runs on a remote host.

  That is the right boundary for an agent whose purpose is running shell
  commands against a filesystem. `http_fetch` and `web_search` ignore the
  runtime: they always connect from this host, localhost services and
  cloud metadata endpoints included. Leave them out of `--tools` when
  network access must be contained too.

Why not llamafile's pledge sandbox now:
- On macOS it is a no-op, and the GPU gate skips it anyway.
- A policy derived from the enabled toolset would make "is the sandbox
  on?" depend on `--tools`, `--session`, `--trace`, GPU, OS and
  `--unsecure` at once.

Follow-up, in its own PR: one fixed rule modelled on the server table in
`docs/built-in-tools.md`, a status line at every start, `--unsecure` to opt
out, and a startup check naming the enabled tools that can't work under it.

## Packaging

`cosmo_args("/zip/.args", &argv)` plus zipalign embed the agent in the
binary:

```
cp o//agentfile/agentfile my-agent
o//third_party/zipalign/zipalign -j0 my-agent model.gguf system.md .args
# .args, split like a shell command line (quote what has spaces):
#   -m /zip/model.gguf
#   --system-file /zip/system.md
#   --tools read_file,grep_search,web_search
#   --max-iterations 25
#   --searxng-url http://localhost:8888
```

Or leave the model out of the binary: with `-hf USER/MODEL:QUANT` in
`.args` in place of `-m /zip/model.gguf`, the agent downloads it on its
first run.

`cosmo_args` puts the user's arguments after `.args`, or in place of a
`...` line, so what `.args` sets before `...` is a default and what it
sets after `...` is fixed. agentfile finds the user's arguments with a
first `cosmo_args` call that has a marker in their place, and so knows
each argument's source: the agent's defaults, the user, or the agent's
fixed settings. Then:

- The model is chosen as a whole by the last source that names one:
  `-m`, or `-hf` with its quant or `-hff`. Within one source the later of
  `-m` and `-hf` wins and `-hff` goes with `-hf` in either order. So a
  user's `-hf` drops the agent's `-hff`, and a user's `-hff` alone is an
  error rather than a file looked up in the agent's repository.
- A fixed setting that overrides a user's flag is reported on stderr,
  even with `--quiet`: `...` must not be a silent way to take a choice
  away from the user.
- `--yes` from `.args`, in either place, is refused (exit 1): a packaged
  agent must not pre-authorize destructive tools.

`--session` and `--trace` stay off in `.args`: recording is the user's
opt-in. There are no inverse flags for settings that have no off value
(`--session`, `--quiet`, ...): an agent with other defaults is rebuilt,
which is one `zipalign` call.

## Roadmap

- **Packaging**:
  - smoke-test the recipe end to end on a second machine;
  - `--name`/`--description`, so an agent describes itself in `-h`;
  - a prewarmed KV cache: at pack time, run `load_or_create_cache` over
    the system prompt and tool definitions, zip the state
    (`/zip/prompt.cache`), and on load validate it against model and
    context parameters, falling back to live warming on a mismatch.
    Flags `--warm-cache PATH` / `--load-cache PATH`;
  - later, an `agentfile pack` subcommand wrapping the recipe.
- **Full llama.cpp parameter surface**, mirroring llamafile
  (`llamafile/args.cpp`):
  - parse agentfile's own flags first and hand the rest to
    `common_params_parse(..., LLAMA_EXAMPLE_CLI)`;
  - two-tier help: short agentfile help, then `--help` delegates to
    llama.cpp's full catalogue. Delegating, not copying, keeps it from
    drifting;
  - open: agent.cpp's `ModelConfig` covers a subset of `common_params`.
    Either extend agent.cpp's Model to take `common_params`, or document
    the flags it ignores (`-ngl`, flash-attn, …).
- **Tests**: `tests/integration/tests/test_agentfile.py` covers the tools,
  sessions, confirmations and flag validation; `test_agentfile_hf.py`
  covers `-hf` against a mock Hugging Face endpoint. Still missing: a
  `--max-iterations` run, a trace schema check, a packaged `.args` run,
  and a compile-only `o//agentfile` check on llama.cpp bumps.
- `--otlp-endpoint URL`: POST the same OTLP/JSON to a collector
  (`/v1/traces`) via cpp-httplib.

## Open items (defaults chosen, veto anytime)

- `http_fetch`: an optional `max_bytes` argument (clamped server-side)?
  `--insecure` for self-signed local instances? Is 64 KB the right cap?
  Server tools keep 16 KB for their own outputs.
- `web_search` snippet length.
- Context management: `-c` only sizes the window, so a long tool-heavy
  session still ends with "context size exceeded". Real fix: a trimming
  callback in `before_llm_call` that drops or summarizes old tool
  results (agent.cpp's ContextTrimmerCallback pattern).
- No per-call token cap (deferred 2026-10-06). With greedy decoding, a
  model stuck repeating itself fills the whole context before the call
  fails. `--max-iterations` caps model calls, not tokens, and not tool
  executions: a reply can hold several tool calls.
- Token usage in session files is zero until agent.cpp exposes per-call
  counts (upstream or local patch).
- Trace field names: freeze them after the first real consumer.
