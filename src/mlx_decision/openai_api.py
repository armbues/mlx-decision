"""The OpenAI API's structured output, answered by a decision model.

``POST /v1/chat/completions`` and ``POST /v1/responses`` take a schema
(``response_format``'s ``json_schema`` or ``text.format``, or the parameters
of a function the request forces) and answer it whole: the schema reader
turns its fields into questions, the messages become the state (and the task
text), and the answers come back as the JSON object the schema describes.
Anything a decision model cannot answer is refused with a 400 naming the
field, before any model work.
"""

import json
import logging
import math
import re
import time
import uuid
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, StreamingResponse

from .errors import DecisionError
from .gpu import Busy, Gpu
from .images import check_data_urls
from .memory import ModelTooLargeError
from .pool import ModelPool
from .schema import SchemaField, SchemaQuestions, at, join_text, read_schema, top_option
from .types import Answer, NoulAnswer

logger = logging.getLogger(__name__)

# Where the task text (system and developer messages, the schema's
# description) goes: before every question's instructions, or into the state
# with the rest of the conversation.
PLACEMENTS = ("instructions", "state")
DEFAULT_PLACEMENT = "instructions"
# An undocumented request field that picks the placement, for measuring both.
PLACEMENT_FIELD = "mlx_decision_placement"

OWNER = "mlx-decision"
TASK_ROLES = ("system", "developer")
CONVERSATION_ROLES = ("user", "assistant")
NO_SCHEMA = (
    "a decision model answers a JSON schema: give {} a json_schema, or force a function "
    "call with tool_choice"
)
# The most alternatives a logprob piece lists (the OpenAI API's limit).
MAX_TOP_LOGPROBS = 20
# The log probability given for a probability of zero (the OpenAI API's floor).
LOGPROB_FLOOR = -9999.0
# What a Responses request names in include to get the output text's logprobs.
INCLUDE_LOGPROBS = "message.output_text.logprobs"
# Responses API fields that need state this server does not keep.
STORED = {
    "previous_response_id": "earlier responses are not stored here; send the conversation in input",
    "conversation": "conversations are not stored here; send the conversation in input",
    "prompt": "stored prompts are not served here; send the instructions and input",
}


@dataclass
class Conversation:
    """The messages read: each one's role and text, the images in order and
    where each image was in the request."""

    messages: list[dict[str, str]] = field(default_factory=list)
    images: list[str] = field(default_factory=list)
    image_params: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Translated:
    """An OpenAI request read: the questions, the ``/v1/systemone`` body that asks
    them, and what is needed to answer in OpenAI's shape and to name a field."""

    body: dict[str, Any]
    request: Mapping[str, Any]
    read: SchemaQuestions
    schema: Any
    schema_param: str
    function: str | None
    conversation: Conversation
    messages_param: str

    def check(self, capabilities) -> None:
        """Refuse what the model with ``capabilities`` cannot answer, by field."""
        try:
            read_schema(self.schema, capabilities)
        except DecisionError as error:
            raise at(self.schema_param, error) from None

    def relocate(self, error: DecisionError) -> DecisionError:
        """An error about the ``/v1/systemone`` body, naming the OpenAI request's
        field instead (the schema field, the message, the image part)."""
        param = error.param or ""
        located: str | None = param or None
        if param == "state" or param.startswith("state."):
            located = self.messages_param
        elif match := re.fullmatch(r"images(?:\.(\d+))?(?:\..*)?", param):
            index = int(match[1]) if match[1] is not None else 0
            params = self.conversation.image_params
            located = params[index] if index < len(params) else self.messages_param
        elif param.startswith("questions."):
            item = self.read.field_for(param)
            located = self.schema_param if item is None else f"{self.schema_param}.{item.path}"
        return DecisionError(error.message, param=located, code=error.code)


# -- reading a Chat Completions request --------------------------------------


def read_chat(body: Any) -> Translated:
    """Read a Chat Completions request; raises ``DecisionError`` naming the field."""
    if not isinstance(body, Mapping):
        raise DecisionError("the request body must be a JSON object")
    _refuse_common(body)
    if body.get("logprobs") not in (None, True, False):
        raise DecisionError("logprobs must be true or false", param="logprobs")
    schema, schema_param, function, described = _chat_schema(body)
    conversation = _chat_messages(body.get("messages"))
    return _translate(body, schema, schema_param, function, conversation, "messages", described)


def read_responses(body: Any) -> Translated:
    """Read a Responses API request; raises ``DecisionError`` naming the field."""
    if not isinstance(body, Mapping):
        raise DecisionError("the request body must be a JSON object")
    _refuse_common(body)
    for key, message in STORED.items():
        if body.get(key) is not None:
            raise DecisionError(message, param=key)
    include = body.get("include")
    if include is not None and (
        not isinstance(include, list) or not all(isinstance(item, str) for item in include)
    ):
        raise DecisionError("include must be a list of strings", param="include")
    schema, schema_param, function, described = _responses_schema(body)
    conversation = _responses_input(body.get("instructions"), body.get("input"))
    return _translate(body, schema, schema_param, function, conversation, "input", described)


def _refuse_common(body: Mapping[str, Any]) -> None:
    n = body.get("n")
    if n is not None and n != 1:
        raise DecisionError("only one answer (n = 1) is given per request", param="n")
    if body.get("stream") not in (None, True, False):
        raise DecisionError("stream must be true or false", param="stream")
    options = body.get("stream_options")
    if options is not None and not isinstance(options, Mapping):
        raise DecisionError("stream_options must be an object", param="stream_options")
    model = body.get("model")
    if model is not None and not isinstance(model, str):
        raise DecisionError("model must be a string", param="model")
    placement = body.get(PLACEMENT_FIELD, DEFAULT_PLACEMENT)
    if placement not in PLACEMENTS:
        raise DecisionError(f"expected one of {', '.join(PLACEMENTS)}", param=PLACEMENT_FIELD)
    top = body.get("top_logprobs")
    if top is not None and (
        not isinstance(top, int) or isinstance(top, bool) or not 0 <= top <= MAX_TOP_LOGPROBS
    ):
        raise DecisionError(
            f"top_logprobs must be a whole number from 0 to {MAX_TOP_LOGPROBS}",
            param="top_logprobs",
        )


def _chat_schema(body: Mapping[str, Any]) -> tuple[Any, str, str | None, str | None]:
    """The schema, where it is in the request and, for a forced function call,
    the function's name and description."""
    tools = _function_tools(body.get("tools"), "tools", lambda tool: tool.get("function"))
    forced = _forced_tool(body.get("tool_choice"), tools, nested=True)
    response_format = body.get("response_format")
    from_format = format_described = None
    if response_format is not None:
        if not isinstance(response_format, Mapping):
            raise DecisionError("response_format must be an object", param="response_format")
        kind = response_format.get("type")
        if kind == "json_schema":
            spec = response_format.get("json_schema")
            if not isinstance(spec, Mapping):
                raise DecisionError(
                    "json_schema must be an object with the schema",
                    param="response_format.json_schema",
                )
            if "schema" not in spec:
                raise DecisionError(
                    "the json_schema has no schema", param="response_format.json_schema.schema"
                )
            from_format = spec["schema"]
            format_described = _description(spec, "response_format.json_schema.description")
        elif kind not in ("text", "json_object"):
            raise DecisionError(
                f"unknown response_format type {kind!r}", param="response_format.type"
            )
    if from_format is not None and forced is not None:
        _same_schema(from_format, forced[2], "response_format")
        from_format = None  # the forced call is the answer's form
    if from_format is not None:
        return from_format, "response_format.json_schema.schema", None, format_described
    if forced is not None:
        index, name, parameters, described = forced
        return parameters, f"tools.{index}.function.parameters", name, described
    raise DecisionError(NO_SCHEMA.format("response_format"), param="response_format")


def _responses_schema(body: Mapping[str, Any]) -> tuple[Any, str, str | None, str | None]:
    """As ``_chat_schema``, for the Responses API (``text.format``, flat tools)."""
    tools = _function_tools(body.get("tools"), "tools", lambda tool: tool)
    forced = _forced_tool(body.get("tool_choice"), tools, nested=False)
    text = body.get("text")
    if text is not None and not isinstance(text, Mapping):
        raise DecisionError("text must be an object", param="text")
    form = (text or {}).get("format")
    from_format = format_described = None
    if form is not None:
        if not isinstance(form, Mapping):
            raise DecisionError("format must be an object", param="text.format")
        kind = form.get("type")
        if kind == "json_schema":
            if "schema" not in form:
                raise DecisionError("the format has no schema", param="text.format.schema")
            from_format = form["schema"]
            format_described = _description(form, "text.format.description")
        elif kind not in ("text", "json_object"):
            raise DecisionError(f"unknown text format type {kind!r}", param="text.format.type")
    if from_format is not None and forced is not None:
        _same_schema(from_format, forced[2], "text.format")
        from_format = None  # the forced call is the answer's form
    if from_format is not None:
        return from_format, "text.format.schema", None, format_described
    if forced is not None:
        index, name, parameters, described = forced
        return parameters, f"tools.{index}.parameters", name, described
    raise DecisionError(NO_SCHEMA.format("text.format"), param="text.format")


def _description(spec: Mapping[str, Any], param: str) -> str | None:
    """The description next to a schema (a format's or a function's): libraries
    put the class docstring there and leave it out of the schema."""
    described = spec.get("description")
    if described is not None and not isinstance(described, str):
        raise DecisionError("a description must be a string", param=param)
    return described


def _same_schema(from_format: Any, parameters: Any, where: str) -> None:
    """A schema in both places is answered once, as the forced call, when the
    two are the same (Instructor's Responses tools mode sends it so)."""
    if from_format != parameters:
        raise DecisionError(
            f"different schemas in {where} and the forced function call: send one",
            param="tool_choice",
        )


def _function_tools(
    tools: Any, param: str, function_of: Callable[[Mapping], Any]
) -> list[tuple[int, str, Any, str | None]]:
    """The function tools as (index, name, parameters, description); built-in
    tools refused."""
    if tools is None:
        return []
    if not isinstance(tools, list):
        raise DecisionError("tools must be a list", param=param)
    functions = []
    for index, tool in enumerate(tools):
        where = f"{param}.{index}"
        if not isinstance(tool, Mapping):
            raise DecisionError("a tool must be an object", param=where)
        if tool.get("type") != "function":
            raise DecisionError(
                f"only function tools are answered, not {tool.get('type')!r} tools",
                param=f"{where}.type",
            )
        function = function_of(tool)
        if not isinstance(function, Mapping) or not isinstance(function.get("name"), str):
            raise DecisionError("a function tool needs a name", param=where)
        # A function without parameters takes an empty object: nothing to answer.
        key = "description" if function is tool else "function.description"
        described = _description(function, f"{where}.{key}")
        functions.append((index, function["name"], function.get("parameters", {}), described))
    return functions


def _forced_tool(
    choice: Any, tools: list[tuple[int, str, Any, str | None]], nested: bool
) -> tuple[int, str, Any, str | None] | None:
    """The tool ``tool_choice`` forces, or None when it forces none."""
    if choice is None or choice in ("auto", "none"):
        return None
    if choice == "required":
        if len(tools) != 1:
            raise DecisionError(
                f"tool_choice required with {len(tools)} function tools: name the one to "
                "call (a decision model answers one forced call)",
                param="tool_choice",
            )
        return tools[0]
    if isinstance(choice, Mapping) and choice.get("type") == "function":
        function = choice.get("function") if nested else choice
        name = function.get("name") if isinstance(function, Mapping) else None
        where = "tool_choice.function.name" if nested else "tool_choice.name"
        for tool in tools:
            if tool[1] == name:
                return tool
        raise DecisionError(f"no function tool is named {name!r}", param=where)
    raise DecisionError(
        "tool_choice must be auto, none, required or a function to call", param="tool_choice"
    )


def _chat_messages(messages: Any) -> Conversation:
    if not isinstance(messages, list) or not messages:
        raise DecisionError("messages must be a non-empty list", param="messages")
    conversation = Conversation()
    for index, message in enumerate(messages):
        _message(message, f"messages.{index}", conversation)
    return conversation


def _responses_input(instructions: Any, items: Any) -> Conversation:
    """``instructions`` (as a system message) and ``input``: a string (one user
    message) or a list of message items."""
    conversation = Conversation()
    if instructions is not None:
        if not isinstance(instructions, str):
            raise DecisionError("instructions must be a string", param="instructions")
        if instructions:
            conversation.messages.append({"role": "system", "content": instructions})
    if items is None or isinstance(items, str):
        if items:
            conversation.messages.append({"role": "user", "content": items})
        return conversation
    if not isinstance(items, list):
        raise DecisionError("input must be a string or a list of items", param="input")
    for index, item in enumerate(items):
        where = f"input.{index}"
        kind = item.get("type", "message") if isinstance(item, Mapping) else "message"
        if kind != "message":
            raise DecisionError(
                f"{kind!r} items are not answered: a decision model reads messages and "
                "makes no tool calls",
                param=where,
            )
        _message(item, where, conversation)
    return conversation


def _message(message: Any, where: str, conversation: Conversation) -> None:
    """One message: its role and text to ``conversation``, its images too."""
    if not isinstance(message, Mapping):
        raise DecisionError("a message must be an object", param=where)
    role = message.get("role")
    if role in ("tool", "function"):
        raise DecisionError(
            f"{role} messages (tool results) are not answered: a decision model makes "
            "no tool calls",
            param=where,
        )
    if role not in (*TASK_ROLES, *CONVERSATION_ROLES):
        raise DecisionError(f"unknown role {role!r}", param=f"{where}.role")
    for key in ("tool_calls", "function_call"):
        if message.get(key):
            raise DecisionError(
                "assistant tool calls are not answered: a decision model makes no tool calls",
                param=f"{where}.{key}",
            )
    text = _content(message.get("content"), f"{where}.content", conversation)
    conversation.messages.append({"role": role, "content": text})


def _content(content: Any, where: str, conversation: Conversation) -> str:
    """A message's text (its text parts joined by line breaks); its images go to
    ``conversation``."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        raise DecisionError("content must be a string or a list of parts", param=where)
    texts = []
    for index, part in enumerate(content):
        part_param = f"{where}.{index}"
        kind = part.get("type") if isinstance(part, Mapping) else None
        if kind in ("text", "input_text", "output_text"):
            text = part.get("text")
            if not isinstance(text, str):
                raise DecisionError("a text part needs its text", param=f"{part_param}.text")
            texts.append(text)
        elif kind in ("image_url", "input_image"):
            url = part.get("image_url")
            if isinstance(url, Mapping):  # Chat: {"url": ...}; Responses: the URL itself
                url = url.get("url")
            if not isinstance(url, str):
                raise DecisionError(
                    "an image part needs its URL (a data URL; file ids are not served)",
                    param=part_param,
                )
            conversation.images.append(url)
            conversation.image_params.append(part_param)
        else:
            raise DecisionError(
                f"{kind!r} parts are not answered; send text and images (as data URLs)",
                param=part_param,
            )
    return "\n".join(texts)


# -- the /v1/systemone request ----------------------------------------------


def _translate(
    body: Mapping[str, Any],
    schema: Any,
    schema_param: str,
    function: str | None,
    conversation: Conversation,
    messages_param: str,
    described: str | None = None,
) -> Translated:
    """The ``/v1/systemone`` body: ``described`` (the description beside the
    schema, a format's or a forced function's, which libraries fill with the
    class docstring and leave out of the schema) counts as the schema's own
    description does."""
    try:
        read = read_schema(schema)
    except DecisionError as error:
        raise at(schema_param, error) from None
    from_function = [described] if described and described != read.description else []
    placement = body.get(PLACEMENT_FIELD, DEFAULT_PLACEMENT)
    if placement == "instructions":
        task = [m["content"] for m in conversation.messages if m["role"] in TASK_ROLES]
        task.extend(from_function)
        state = _state([m for m in conversation.messages if m["role"] in CONVERSATION_ROLES])
    else:
        task, state = from_function, _state(conversation.messages)
    questions = read.body_questions(join_text(task))
    request: dict[str, Any] = {"state": state, "questions": questions}
    if conversation.images:
        request["images"] = list(conversation.images)
    translated = Translated(
        request, body, read, schema, schema_param, function, conversation, messages_param
    )
    try:
        check_data_urls(request)
    except DecisionError as error:
        raise translated.relocate(error) from None
    return translated


def _state(messages: list[dict[str, str]]) -> Any:
    """One message's text as it is; several as a list of role and content."""
    if not messages:
        return ""
    if len(messages) == 1:
        return messages[0]["content"]
    return [dict(message) for message in messages]


# -- the response -----------------------------------------------------------


def _arguments(translated: Translated, result) -> str:
    return _compact(translated.read.build(result.answers))


def logprob_pieces(translated: Translated, result, top: int) -> list[dict[str, Any]]:
    """The answer text as logprob pieces that concatenate to it: each answered
    value one piece with the log of its probability and up to ``top`` of the
    field's options by probability, the JSON around the values pieces with log
    probability 0."""
    pieces: list[dict[str, Any]] = []
    around: list[str] = []

    def flush() -> None:
        if around:
            pieces.append(_piece("".join(around), 0.0))
            around.clear()

    def walk(node: Any) -> None:
        if isinstance(node, SchemaField):
            if node.kind == "const":
                around.append(_compact(node.value))
                return
            flush()
            pieces.append(_value_piece(node, result.answers[node.key], top))
            return
        around.append("{")
        for index, (name, child) in enumerate(node.items()):
            around.append(("," if index else "") + _compact(name) + ":")
            walk(child)
        around.append("}")

    walk(translated.read.shape())
    flush()
    return pieces


def _value_piece(item: SchemaField, answer: Answer, top: int) -> dict[str, Any]:
    if isinstance(answer, NoulAnswer):
        probabilities = {"true": answer.noul, "false": 1 - answer.noul}
    else:
        probabilities = answer.probabilities
    chosen = top_option(answer)
    # By probability; on a tie in the field's own order (the top answer first).
    ranked = sorted(item.options, key=lambda option: -probabilities[option])
    alternatives = [
        _alternative(_compact(item.options[option]), _log(probabilities[option]))
        for option in ranked[:top]
    ]
    return _piece(_compact(item.options[chosen]), _log(probabilities[chosen]), alternatives)


def _piece(token: str, logprob: float, alternatives: list | None = None) -> dict[str, Any]:
    return {**_alternative(token, logprob), "top_logprobs": alternatives or []}


def _alternative(token: str, logprob: float) -> dict[str, Any]:
    return {"token": token, "logprob": logprob, "bytes": list(token.encode("utf-8"))}


def _log(probability: float) -> float:
    return math.log(probability) if probability > 0 else LOGPROB_FLOOR


def _compact(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _top(request: Mapping[str, Any]) -> int:
    return request.get("top_logprobs") or 0


def chat_response(translated: Translated, model: str, result) -> dict[str, Any]:
    """A ``chat.completion`` holding the answers (plus ``decision``, the
    ``/v1/systemone`` response for the same questions)."""
    text = _arguments(translated, result)
    message: dict[str, Any] = {"role": "assistant", "content": text, "refusal": None}
    finish = "stop"
    if translated.function is not None:
        message["content"] = None
        message["tool_calls"] = [
            {
                "id": f"call_{uuid.uuid4().hex[:24]}",
                "type": "function",
                "function": {"name": translated.function, "arguments": text},
            }
        ]
        finish = "tool_calls"
    logprobs = None
    if translated.request.get("logprobs") and translated.function is None:
        pieces = logprob_pieces(translated, result, _top(translated.request))
        logprobs = {"content": pieces, "refusal": None}
    tokens = result.usage.input_tokens
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {"index": 0, "message": message, "logprobs": logprobs, "finish_reason": finish}
        ],
        "usage": {"prompt_tokens": tokens, "completion_tokens": 0, "total_tokens": tokens},
        "decision": result.to_wire(),
    }


def responses_response(translated: Translated, model: str, result) -> dict[str, Any]:
    """A ``response`` holding the answers as one output item: a message with an
    ``output_text`` part, or a ``function_call`` (plus ``decision``). The
    request's settings are echoed as the OpenAI API does."""
    text = _arguments(translated, result)
    request = translated.request
    if translated.function is None:
        logprobs = []
        if INCLUDE_LOGPROBS in (request.get("include") or ()):
            logprobs = logprob_pieces(translated, result, _top(request))
        item = {
            "type": "message",
            "id": f"msg_{uuid.uuid4().hex}",
            "status": "completed",
            "role": "assistant",
            "content": [
                {"type": "output_text", "text": text, "annotations": [], "logprobs": logprobs}
            ],
        }
    else:
        item = {
            "type": "function_call",
            "id": f"fc_{uuid.uuid4().hex}",
            "call_id": f"call_{uuid.uuid4().hex[:24]}",
            "name": translated.function,
            "arguments": text,
            "status": "completed",
        }
    tokens = result.usage.input_tokens
    return {
        "id": f"resp_{uuid.uuid4().hex}",
        "object": "response",
        "created_at": int(time.time()),
        "status": "completed",
        "background": False,
        "error": None,
        "incomplete_details": None,
        "instructions": request.get("instructions"),
        "max_output_tokens": request.get("max_output_tokens"),
        "metadata": request.get("metadata") or {},
        "model": model,
        "output": [item],
        "parallel_tool_calls": request.get("parallel_tool_calls", True),
        "previous_response_id": None,
        "store": False,
        "temperature": request.get("temperature"),
        "text": request.get("text") or {"format": {"type": "text"}},
        "tool_choice": request.get("tool_choice", "auto"),
        "tools": request.get("tools") or [],
        "top_p": request.get("top_p"),
        "usage": {
            "input_tokens": tokens,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens": 0,
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": tokens,
        },
        "decision": result.to_wire(),
    }


# -- streaming ----------------------------------------------------------------
#
# The answers are whole before anything is sent, so a stream carries each in
# one delta, and an error is a plain error response, never a broken stream.


def _event(data: Any, name: str | None = None) -> str:
    head = f"event: {name}\n" if name else ""
    return f"{head}data: {json.dumps(data, ensure_ascii=False)}\n\n"


def chat_stream(completion: dict[str, Any], request: Mapping[str, Any]) -> Iterator[str]:
    """A ``chat.completion`` as ``chat.completion.chunk`` events: the role and the
    whole content (or tool call) in one chunk, the finish reason (with
    ``decision``) in the next, the usage when ``stream_options.include_usage``
    asks for it, then ``[DONE]``."""
    usage = bool((request.get("stream_options") or {}).get("include_usage"))
    head = {
        "id": completion["id"],
        "object": "chat.completion.chunk",
        "created": completion["created"],
        "model": completion["model"],
        "system_fingerprint": None,
    }
    if usage:
        head["usage"] = None
    (choice,) = completion["choices"]
    message = choice["message"]
    delta: dict[str, Any] = {"role": "assistant", "content": message["content"]}
    if "tool_calls" in message:
        delta["tool_calls"] = [{"index": 0, **call} for call in message["tool_calls"]]
    yield _event(
        {
            **head,
            "choices": [
                {"index": 0, "delta": delta, "logprobs": choice["logprobs"], "finish_reason": None}
            ],
        }
    )
    yield _event(
        {
            **head,
            "choices": [
                {
                    "index": 0,
                    "delta": {},
                    "logprobs": None,
                    "finish_reason": choice["finish_reason"],
                }
            ],
            "decision": completion["decision"],
        }
    )
    if usage:
        yield _event({**head, "choices": [], "usage": completion["usage"]})
    yield "data: [DONE]\n\n"


def responses_stream(response: dict[str, Any], request: Mapping[str, Any]) -> Iterator[str]:
    """A ``response`` as the Responses API's events, from ``response.created`` to
    ``response.completed``, the whole text (or arguments) in one delta."""
    sequence = iter(range(1_000))

    def event(kind: str, /, **data: Any) -> str:
        return _event({"type": kind, "sequence_number": next(sequence), **data}, kind)

    started = {**response, "status": "in_progress", "output": [], "usage": None}
    started.pop("decision")
    yield event("response.created", response=started)
    yield event("response.in_progress", response=started)
    (item,) = response["output"]
    where = {"item_id": item["id"], "output_index": 0}
    if item["type"] == "message":
        (part,) = item["content"]
        yield event(
            "response.output_item.added",
            output_index=0,
            item={**item, "status": "in_progress", "content": []},
        )
        empty = {**part, "text": "", "logprobs": []}
        yield event("response.content_part.added", **where, content_index=0, part=empty)
        yield event(
            "response.output_text.delta",
            **where,
            content_index=0,
            delta=part["text"],
            logprobs=part["logprobs"],
        )
        yield event(
            "response.output_text.done",
            **where,
            content_index=0,
            text=part["text"],
            logprobs=part["logprobs"],
        )
        yield event("response.content_part.done", **where, content_index=0, part=part)
    else:
        yield event(
            "response.output_item.added",
            output_index=0,
            item={**item, "status": "in_progress", "arguments": ""},
        )
        yield event("response.function_call_arguments.delta", **where, delta=item["arguments"])
        yield event(
            "response.function_call_arguments.done",
            **where,
            name=item["name"],
            arguments=item["arguments"],
        )
    yield event("response.output_item.done", output_index=0, item=item)
    yield event("response.completed", response=response)


def model_entry(name: str) -> dict[str, Any]:
    return {"id": name, "object": "model", "created": 0, "owned_by": OWNER}


# -- the routes ---------------------------------------------------------------


def add_openai_routes(
    api: APIRouter,
    gpu: Gpu,
    max_body_bytes: int,
    on_answer: Callable | None,
) -> None:
    """Add ``POST /v1/chat/completions``, ``POST /v1/responses`` and
    ``GET /v1/models/{id}`` to ``api``
    (the Jev API's router: the same key, guards and GPU queue)."""
    from .server import TRUNCATED_HEADER, answer, busy_response, error_response, read_json

    pool = gpu.pool

    def invalid(error: DecisionError) -> JSONResponse:
        return error_response(400, error.message, "invalid_request_error", error.param, error.code)

    async def respond(
        request: Request, read: Callable[[Any], Translated], build, stream
    ) -> JSONResponse | StreamingResponse:
        try:
            gpu.check()  # before reading the body
        except Busy as error:
            return busy_response(error)
        body = await read_json(request, max_body_bytes)
        if isinstance(body, JSONResponse):
            return body
        try:
            translated = read(body)
        except DecisionError as error:
            return invalid(error)
        name = body.get("model")
        try:
            answered = await gpu.run(
                answer,
                pool,
                name,
                translated.body,
                lambda chosen, _: _check_limits(pool, chosen, translated),
            )
        except Busy as error:
            return busy_response(error)
        except ModelTooLargeError as error:
            return error_response(400, str(error), "invalid_request_error", "model")
        except DecisionError as error:
            return invalid(translated.relocate(error))
        except Exception:
            logger.exception("request failed")
            return error_response(500, "the model failed to answer the request", "api_error")
        if on_answer is not None:
            try:
                on_answer(answered)
            except Exception:
                logger.exception("the answer callback failed")
        result = answered.result
        headers = {TRUNCATED_HEADER: "true"} if result.truncated else None
        built = build(translated, answered.model, result)
        if translated.request.get("stream"):
            return StreamingResponse(
                stream(built, translated.request), media_type="text/event-stream", headers=headers
            )
        return JSONResponse(built, headers=headers)

    @api.post("/chat/completions")
    async def chat_completions(request: Request):
        return await respond(request, read_chat, chat_response, chat_stream)

    @api.post("/responses")
    async def responses(request: Request):
        return await respond(request, read_responses, responses_response, responses_stream)

    @api.get("/models/{model_id:path}")
    async def model(model_id: str):
        if model_id not in pool.names:
            return error_response(
                404,
                f"the model {model_id!r} does not exist here; GET /v1/models lists them",
                "invalid_request_error",
                "model",
                "model_not_found",
            )
        return model_entry(model_id)


def _check_limits(pool: ModelPool, chosen: str, translated: Translated) -> None:
    """The model's question types and limits, read from its folder, so a schema
    it cannot answer loads nothing (when its family reports them before loading;
    otherwise the model refuses when it answers)."""
    from .registry import static_capabilities

    spec = pool.specs[chosen]
    try:
        capabilities = static_capabilities(spec.path, **spec.options)
    except (ValueError, OSError):
        return  # checked when the model answers
    translated.check(capabilities)
