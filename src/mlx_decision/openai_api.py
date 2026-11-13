"""The OpenAI API's structured output, answered by a decision model.

``POST /v1/chat/completions`` takes a schema (``response_format``'s
``json_schema``, or the parameters of a function the request forces) and
answers it whole: the schema reader turns its fields into questions, the
messages become the state (and the task text), and the answers come back as
the JSON object the schema describes. Anything a decision model cannot
answer is refused with a 400 naming the field, before any model work.
"""

import json
import logging
import re
import time
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from .errors import DecisionError
from .gpu import Busy, Gpu
from .images import check_data_urls
from .memory import ModelTooLargeError
from .pool import ModelPool
from .schema import SchemaQuestions, at, read_schema
from .types import Question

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
    "a decision model answers a JSON schema: give response_format a json_schema, or "
    "force a function call with tool_choice"
)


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
            rest = param.removeprefix("questions.")
            keys = [
                item.key
                for item in self.read.fields
                if rest == item.key or rest.startswith(f"{item.key}.")
            ]
            if keys:
                path = self.read.path(max(keys, key=len))
                located = f"{self.schema_param}.{path}"
            else:
                located = self.schema_param
        return DecisionError(error.message, param=located, code=error.code)


# -- reading a Chat Completions request --------------------------------------


def read_chat(body: Any) -> Translated:
    """Read a Chat Completions request; raises ``DecisionError`` naming the field."""
    if not isinstance(body, Mapping):
        raise DecisionError("the request body must be a JSON object")
    _refuse_common(body)
    if body.get("stream"):
        raise DecisionError("streaming is not supported yet", param="stream")
    schema, schema_param, function = _chat_schema(body)
    conversation = _chat_messages(body.get("messages"))
    return _translate(body, schema, schema_param, function, conversation, "messages")


def _refuse_common(body: Mapping[str, Any]) -> None:
    n = body.get("n")
    if n is not None and n != 1:
        raise DecisionError("only one answer (n = 1) is given per request", param="n")
    model = body.get("model")
    if model is not None and not isinstance(model, str):
        raise DecisionError("model must be a string", param="model")
    placement = body.get(PLACEMENT_FIELD, DEFAULT_PLACEMENT)
    if placement not in PLACEMENTS:
        raise DecisionError(f"expected one of {', '.join(PLACEMENTS)}", param=PLACEMENT_FIELD)


def _chat_schema(body: Mapping[str, Any]) -> tuple[Any, str, str | None]:
    """The schema, where it is in the request and, for a forced function call,
    the function's name."""
    tools = _function_tools(body.get("tools"), "tools", lambda tool: tool.get("function"))
    forced = _forced_tool(body.get("tool_choice"), tools, nested=True)
    response_format = body.get("response_format")
    from_format = None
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
        elif kind not in ("text", "json_object"):
            raise DecisionError(
                f"unknown response_format type {kind!r}", param="response_format.type"
            )
    if from_format is not None and forced is not None:
        raise DecisionError(
            "a schema in both response_format and a forced function call: send one",
            param="tool_choice",
        )
    if from_format is not None:
        return from_format, "response_format.json_schema.schema", None
    if forced is not None:
        index, name, parameters = forced
        return parameters, f"tools.{index}.function.parameters", name
    raise DecisionError(NO_SCHEMA, param="response_format")


def _function_tools(
    tools: Any, param: str, function_of: Callable[[Mapping], Any]
) -> list[tuple[int, str, Any]]:
    """The function tools as (index, name, parameters); built-in tools refused."""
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
        functions.append((index, function["name"], function.get("parameters", {})))
    return functions


def _forced_tool(
    choice: Any, tools: list[tuple[int, str, Any]], nested: bool
) -> tuple[int, str, Any] | None:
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
        where = f"messages.{index}"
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
    return conversation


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
        if kind in ("text", "input_text"):
            text = part.get("text")
            if not isinstance(text, str):
                raise DecisionError("a text part needs its text", param=f"{part_param}.text")
            texts.append(text)
        elif kind in ("image_url", "input_image"):
            url = part.get("image_url")
            if isinstance(url, Mapping):  # Chat: {"url": ...}; Responses: the URL itself
                url = url.get("url")
            if not isinstance(url, str):
                raise DecisionError("an image part needs its URL", param=part_param)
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
) -> Translated:
    try:
        read = read_schema(schema)
    except DecisionError as error:
        raise at(schema_param, error) from None
    placement = body.get(PLACEMENT_FIELD, DEFAULT_PLACEMENT)
    if placement == "instructions":
        task = [m["content"] for m in conversation.messages if m["role"] in TASK_ROLES]
        state = _state([m for m in conversation.messages if m["role"] in CONVERSATION_ROLES])
    else:
        task, state = [], _state(conversation.messages)
    task_text = _join([*task, read.description])
    questions = {
        question_id: _question(question, task_text)
        for question_id, question in read.questions.items()
    }
    request: dict[str, Any] = {"state": state, "questions": questions}
    if conversation.images:
        request["images"] = list(conversation.images)
    translated = Translated(
        request, read, schema, schema_param, function, conversation, messages_param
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


def _join(texts: list[str | None]) -> str | None:
    return "\n\n".join(text for text in texts if text) or None


def _question(question: Question, task_text: str | None) -> dict[str, Any]:
    """The question as a ``/v1/systemone`` body has it, the task text before its
    instructions."""
    instructions = _join([task_text, question.instructions])
    out: dict[str, Any] = {"type": question.type}
    if instructions is not None:
        out["instructions"] = instructions
    if question.criteria is not None:
        out["criteria"] = question.criteria
    return out


# -- the response -----------------------------------------------------------


def _arguments(translated: Translated, result) -> str:
    built = translated.read.build(result.answers)
    return json.dumps(built, ensure_ascii=False, separators=(",", ":"))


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
    tokens = result.usage.input_tokens
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "message": message, "logprobs": None, "finish_reason": finish}],
        "usage": {"prompt_tokens": tokens, "completion_tokens": 0, "total_tokens": tokens},
        "decision": result.to_wire(),
    }


def model_entry(name: str) -> dict[str, Any]:
    return {"id": name, "object": "model", "created": 0, "owned_by": OWNER}


# -- the routes ---------------------------------------------------------------


def add_openai_routes(
    api: APIRouter,
    gpu: Gpu,
    max_body_bytes: int,
    on_answer: Callable | None,
) -> None:
    """Add ``POST /v1/chat/completions`` and ``GET /v1/models/{id}`` to ``api``
    (the Jev API's router: the same key, guards and GPU queue)."""
    from .server import TRUNCATED_HEADER, answer, busy_response, error_response, read_json

    pool = gpu.pool

    def invalid(error: DecisionError) -> JSONResponse:
        return error_response(400, error.message, "invalid_request_error", error.param, error.code)

    async def respond(request: Request, read: Callable[[Any], Translated], build) -> JSONResponse:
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
        return JSONResponse(build(translated, answered.model, result), headers=headers)

    @api.post("/chat/completions")
    async def chat_completions(request: Request):
        return await respond(request, read_chat, chat_response)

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
