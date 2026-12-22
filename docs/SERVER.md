# Server and MCP

Serving a model to programs: over HTTP with an API compatible with
Jev's and the OpenAI API's structured output (`server`), and to AI
agents over the Model Context Protocol (`mcp`).

- [Server](#server), [several models](#several-models)
- [OpenAI API](#openai-api): [the schema](#the-schema),
  [messages](#messages), [the response](#the-response),
  [libraries](#libraries)
- [Agents: MCP](#agents-mcp): [Claude Code](#claude-code),
  [Claude Desktop](#claude-desktop), [over HTTP](#over-http)

## Server

```bash
mlx-decision server -m Cloudflare/clef-flash --port 8000
```

Serves `POST /v1/systemone`, compatible with the Jev API's request and
response bodies, plus `GET /v1/models` and `GET /health` (and the
[OpenAI API](#openai-api)'s structured output). Clients written
for that API work by changing the base URL, for example with its Python
SDK:

```bash
TYPESAFE_BASE_URL=http://127.0.0.1:8000 TYPESAFE_API_KEY=unused python my_script.py
```

The server binds to localhost by default (`--host` to change), answers
one request at a time (others queue),
returns `422` with the API's error body for invalid requests, and sets
`X-MLX-Decision-Truncated: true` when the state was truncated. Request
bodies larger than 64 MB get `413`. Bodies may be zstd-compressed
(`Content-Encoding: zstd`), as the SDK sends them on Python 3.14 or with
its `zstd` extra; the limit applies to the decoded body.

Images go in the request's `images` list as base64 data URLs
(`data:image/png;base64,...`; PNG, JPEG or WebP). The server reads no files
and fetches no URLs, so anything else is refused with `422` naming the
image (`images.0`). With the SDK, pass them as
`extra_body={"images": [...]}`, or put them in the state as data URLs
([images inside the state](PYTHON.md#images)). The Jev API's own image format
(`assets`, the SDK's image uploads) and its `box` questions are not
served yet: such requests are refused (`422` or `415`), not answered
without them.

To require a key, start it with `--api-key KEY` (or set
`MLX_DECISION_API_KEY`). Requests to `/v1/*` then need
`Authorization: Bearer KEY`, which is what the SDK sends from
`TYPESAFE_API_KEY`; others get `401`. `/health` stays open. Use a long
random key (`python -c "import secrets; print(secrets.token_urlsafe(24))"`):
after 10 wrong keys in a row a client waits, from one second doubling up
to a minute (`429` with `Retry-After`), and each wrong key is logged
with the client's address.

A web page in your browser cannot use the server: requests must name the
server's address in `Host` (so DNS rebinding does not work), and those
sent by another site's pages (with a foreign `Origin`) get `403`.
Clients that send no `Origin`, such as the SDK and curl, are unaffected.

### Several models

One server can serve several models: repeat `-m`, or pass a folder of
models (each subfolder a model, named after it; folders no model family
loads are skipped). The request's `model` field picks one, which is what
the SDK sends with `model=`:

```bash
mlx-decision server -m ~/Models --default-model clef-flash --memory-budget 30
```

Models load on their first request and stay loaded while they fit in
`--memory-budget` (in GB; default: the GPU's recommended working set);
when the next one would not fit, the least recently used are unloaded
first. Sizes are estimated from the weights, plus the memory Clef,
H2O-Lightning and d1 keep for recent states. A request without a `model`, or with one the server
does not have (such as the SDK's default `jev-latest`), goes to
`--default-model`, which also loads at startup. With a single model that
model is the default; with several and no `--default-model`, such
requests get `422` listing the models. `GET /v1/models` lists them
(`release_date` is empty: a local model has none), and
`/health` names the default and the loaded ones. A model too large for
the budget gets `422` with the memory check's message.

## OpenAI API

The same server (and the Studio's, under `web`) answers the OpenAI API's
Chat Completions and Responses when the request asks for structured
output: a JSON schema in `response_format` (`text.format` on Responses),
or a function call the request forces. A decision model fills the
schema whole, so code that classifies with an LLM through the OpenAI SDK
gets its answers from a local decision model by changing the base URL:

```python
from typing import Literal

from openai import OpenAI
from pydantic import BaseModel, Field


class Triage(BaseModel):
    """Triage a support ticket."""

    department: Literal["billing", "technical", "sales"] = Field(
        description="Which team should handle this"
    )
    is_urgent: bool = Field(description="The message conveys urgency or time-sensitivity")
    priority: int = Field(ge=1, le=5, description="Priority from 1 (low) to 5 (drop everything)")


client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="unused")
completion = client.chat.completions.parse(
    model="clef-flash",
    messages=[
        {"role": "system", "content": "You triage support tickets for a payments company."},
        {"role": "user", "content": "The Stripe integration keeps failing. Please help ASAP."},
    ],
    response_format=Triage,
)
triage = completion.choices[0].message.parsed  # a Triage
```

`client.responses.parse(model=..., instructions=..., input=...,
text_format=Triage)` does the same through the Responses API, and a
forced function call (`tools=[openai.pydantic_function_tool(Triage)]`
with `tool_choice` naming it, or `"required"` with that one tool) gets
the answer as the call's arguments. The routes take the server's API
key, limits and model choice as `/v1/systemone` does: `model` picks a
model, and a name the server does not have (`gpt-4o`) goes to the
default model; the response's `model` names the one that answered.
`GET /v1/models` lists the models in OpenAI's shape too (and
`GET /v1/models/{id}` one of them).

### The schema

Each property of the schema is a question, keyed by its name:

- a string `enum` (a `Literal` or an `Enum` of strings) is a choice; as
  `oneOf` / `anyOf` of `const`s, each `const`'s `description` describes
  its option (pydantic: a union of `Annotated[Literal["billing"],
  Field(description="Payments or invoices")]`), which helps the model;
- a boolean is a yes/no question; as `oneOf` of the consts `true` and
  `false`, their descriptions say what counts as yes and as no;
- an integer with `minimum` and `maximum` (pydantic's `ge` and `le`),
  or an integer `enum` or `const`s of consecutive values, is a score
  whose levels are those numbers in order (described the same way);
  the answer is the most likely level;
- a property with one possible value (a single `const`) is filled
  without asking;
- a nested object is asked field by field and answered in its shape.

A property's `description` (else its `title`) is the question's
instructions. Properties outside `required` are answered too, and
`$ref` into `$defs` is followed. Anything a decision model cannot
answer is refused with `400` before the model runs, `param` naming the
field in the request, such as
`response_format.json_schema.schema.properties.summary`: free text,
numbers, arrays, integers without both bounds, nullable fields
(`Optional[...]`, a type list with `null`), more options or levels than
the model takes, keys not known in advance (`additionalProperties` with
a schema, `patternProperties`) and recursive schemas.

A request with no schema is refused too (`json_object` and plain text
output, `tool_choice` `auto` or `none`), as are built-in tools,
`previous_response_id`, `conversation` and stored `prompt`s (nothing is
stored), and `n` above 1. Sampling settings (`temperature`, `top_p`,
`seed`, `max_tokens` and the like) are accepted and ignored: nothing is
sampled.

### Messages

System and developer messages (and Responses' `instructions`) are the
task text: it goes before every question's instructions, followed by
the schema's own `description` (pydantic: the class docstring). User
and assistant messages are the state: one message's text as it is,
several as a JSON list of `{"role", "content"}`. So a system message
and a user message ask exactly what `/v1/systemone` asks with the system
text as instructions and the user text as the state. To have the task
read as part of the state instead, send it in the user message. Images
go as `image_url` parts (Responses: `input_image`) holding data URLs, in
order, for the models that read images; remote URLs, files, audio, tool
messages and earlier tool calls are refused, naming the part.

### The response

The answer is the JSON object the schema describes, written compactly in
the schema's property order: the message's content (`finish_reason`
`stop`), or a function call's arguments (`finish_reason` `tool_calls`);
on Responses, an `output_text` message or a `function_call` item. Usage
counts the input tokens; output tokens are 0. An extra top-level field,
`decision`, holds the full answers as `/v1/systemone` gives them: every
option's probability, the confidence, the expected score level.

With `logprobs: true` (Responses: `include:
["message.output_text.logprobs"]`) and `top_logprobs` up to 20, the
content comes in pieces: each answered value (`"billing"`, `true`, `4`)
is one piece with the log of its probability, its alternatives the
field's other options by probability; the JSON around the values has
log probability 0. A forced function call gets none, as on OpenAI.
`stream: true` works on both APIs: the whole answer arrives in one
delta, then the end of the stream; the SDK's `stream` helpers read it.
Errors use OpenAI's error body with `400` for anything the request or
the model cannot do (`/v1/systemone` keeps its `422`), and `401`, `413`,
`415`, `429` and `503` as described above.

### Libraries

Checked against the server (`scripts/openai_libraries.py`): every
structured-output mode that sends a schema returns the class:
[Instructor](https://python.useinstructor.com) (tools, strict tools,
json_schema, Responses tools), [pydantic-ai](https://ai.pydantic.dev)
(tool and native output, Chat and Responses) and
[LangChain](https://python.langchain.com)'s `with_structured_output`
(function calling and json_schema, Chat and Responses). The modes that
send no schema (Instructor's JSON and Markdown JSON, pydantic-ai's
prompted output, LangChain's `json_mode`) are refused with a `400` that
says where the schema goes. With Instructor:

```python
import instructor
from openai import OpenAI

client = instructor.from_openai(
    OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="unused"), mode=instructor.Mode.TOOLS
)
triage = client.chat.completions.create(
    model="clef-flash",
    messages=[{"role": "user", "content": "The Stripe integration keeps failing. Please help ASAP."}],
    response_model=Triage,  # the class above
    max_retries=0,  # a refusal does not change by asking again
)
```

## Agents: MCP

`mlx-decision mcp` serves a model to AI agents over the
[Model Context Protocol](https://modelcontextprotocol.io), so an agent in
Claude Code, Claude Desktop, Cursor or any other MCP client can call a
decision as a tool, answered on your Mac. It needs the `mcp` extra.

The server has two tools:

- `decide` takes the fields of a request body (`state`, `questions`, and
  `images` for Clef, pplx, d3, Base Labs, H2O-Lightning and d1 LFM3) and
  returns the response body as structured content, plus `truncated`. An invalid request comes back as a tool
  error naming the field, which the agent can read and correct.
- `model_info` describes the loaded model: family, precision,
  Nemotron's or H2O-Lightning's reading, input limit, option limits and whether it
  reads images.

The tool descriptions explain decision models to an agent that has never
heard of them, with an example, and add what matters for the loaded
model: its input limit and how to split longer texts, its option limit,
and for Julia that options need short descriptions. `decide` refuses
more options than the model tells apart (16 to 21 for Laya, 20 for
Julia) and tells the agent to choose among groups first; `run`, `server`
and the Python API keep Laya's own behaviour of shortening the list.

### Claude Code

```bash
claude mcp add decision -- mlx-decision mcp -m convaiinnovations/laya
```

`--scope user` makes it available in all your projects. Then ask
something like "Use the decision tool to sort these five tickets by
team", and the agent calls `decide` once per ticket.

### Claude Desktop

Add the server to `claude_desktop_config.json` (Settings, Developer,
Edit Config) and restart the app. Claude Desktop does not search your
shell's `PATH`, so give the full path that `which mlx-decision` prints:

```json
{
  "mcpServers": {
    "decision": {
      "command": "/Users/you/.venv/bin/mlx-decision",
      "args": ["mcp", "-m", "convaiinnovations/laya"]
    }
  }
}
```

Other clients take the same command and arguments. On stdio, each client
starts its own process with its own copy of the model, loaded before the
client's handshake is answered (about a second, longer the first time
the weights are read from disk). A repo id that is not downloaded yet is
downloaded first, which can take longer than a client waits, so fetch
the model beforehand with `mlx-decision download` or pass a local
folder. Logs go to stderr, which clients show in their MCP log.

`images` takes data URLs and, on stdio only, absolute file paths, which
the server reads.

### Over HTTP

To share one loaded model between several agents (or keep Clef loaded
once), start one process with `--http`:

```bash
mlx-decision mcp --http -m Cloudflare/clef-flash --port 8001 --api-key KEY
claude mcp add --transport http decision http://127.0.0.1:8001/mcp \
  --header "Authorization: Bearer KEY"
```

It serves streamable HTTP at `http://HOST:PORT/mcp`, binds to localhost
by default (`--host` to change; port 8000 by default, as `server`),
answers one call at a time (others queue), and takes images as data URLs
only: it reads no files on behalf of a client. The API key works as for
[`server`](#server) (`--api-key` or `MLX_DECISION_API_KEY`); without one,
requests are not checked.
