"""The OpenAI API's Chat Completions and Responses, through the OpenAI SDK and
the fake backend."""

import enum
import json
from typing import Literal

import openai
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import BaseModel, Field

from fake_backend import FakeBackend, write_model
from mlx_decision import DecisionError, DecisionModel
from mlx_decision.gpu import Gpu
from mlx_decision.openai_api import read_chat, read_responses
from mlx_decision.pool import ModelPool, discover
from mlx_decision.server import TRUNCATED_HEADER, add_jev_api, create_app, gpu_lifespan

PNG = (
    "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4"
    "nGP4z8DwHwAFAAH/iZk9HQAAAABJRU5ErkJggg=="
)


class Priority(enum.StrEnum):
    low = "low"
    high = "high"


class Customer(BaseModel):
    tier: Literal["free", "pro"]


class Ticket(BaseModel):
    """Triage the ticket."""

    team: Literal["billing", "tech"] = Field(description="Which team?")
    priority: Priority
    urgent: bool
    severity: int = Field(ge=1, le=3)
    customer: Customer


# The fake backend weighs the first option most: falling n, n-1, ..., 1; a noul 0.75.
EXPECTED = Ticket(
    team="billing", priority=Priority.low, urgent=True, severity=1, customer={"tier": "free"}
)
MESSAGES = [
    {"role": "system", "content": "You triage support tickets."},
    {"role": "user", "content": "Stripe is down"},
]


def pool_of(folder, loads=None, **config) -> ModelPool:
    """One fake model, "fake", whose marker file and backend share ``config``."""

    def load(spec):
        if loads is not None:
            loads.append(spec.name)
        return DecisionModel(FakeBackend(**config))

    return ModelPool(discover([write_model(folder / "fake", **config)]), budget=10**9, load=load)


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(pool_of(tmp_path))) as client:
        yield client


@pytest.fixture
def sdk(client):
    return openai.OpenAI(base_url="http://testserver/v1", api_key="x", http_client=client)


def schema_body(schema, **extra) -> dict:
    return {
        "model": "gpt-4o",
        "messages": MESSAGES,
        "response_format": {"type": "json_schema", "json_schema": {"name": "x", "schema": schema}},
        **extra,
    }


def tool_body(schema, **extra) -> dict:
    tool = {"type": "function", "function": {"name": "triage", "parameters": schema}}
    choice = {"type": "function", "function": {"name": "triage"}}
    return {
        "model": "gpt-4o",
        "messages": MESSAGES,
        "tools": [tool],
        "tool_choice": choice,
        **extra,
    }


def refusal(client, body, status=400) -> dict:
    response = client.post("/v1/chat/completions", json=body)
    assert response.status_code == status, response.text
    error = response.json()["error"]
    assert error["type"] == "invalid_request_error"
    return error


def systemone(client, chat_body) -> dict:
    """What ``/v1/systemone`` answers for the questions a chat request asks."""
    return client.post("/v1/systemone", json=read_chat(chat_body).body).json()


# -- the SDK's parse helpers ---------------------------------------------------


def test_parse_by_response_format(client, sdk):
    completion = sdk.chat.completions.parse(
        model="gpt-4o", messages=MESSAGES, response_format=Ticket
    )
    choice = completion.choices[0]
    assert choice.message.parsed == EXPECTED
    assert choice.finish_reason == "stop"
    assert choice.message.refusal is None
    assert completion.model == "fake"  # an unknown name goes to the default model
    assert completion.id.startswith("chatcmpl-")
    assert completion.usage.prompt_tokens == completion.usage.total_tokens > 0
    assert completion.usage.completion_tokens == 0
    # The full answers ride along, as /v1/systemone gives them.
    body = schema_body(openai.lib._pydantic.to_strict_json_schema(Ticket))
    assert completion.model_extra["decision"] == systemone(client, body)


def test_parse_by_forced_function(client, sdk):
    completion = sdk.chat.completions.parse(
        model="gpt-4o",
        messages=MESSAGES,
        tools=[openai.pydantic_function_tool(Ticket)],
        tool_choice={"type": "function", "function": {"name": "Ticket"}},
    )
    choice = completion.choices[0]
    assert choice.finish_reason == "tool_calls"
    assert choice.message.content is None
    (call,) = choice.message.tool_calls
    assert call.id.startswith("call_")
    assert call.function.name == "Ticket"
    assert call.function.parsed_arguments == EXPECTED


def test_required_with_one_tool(client):
    body = tool_body(Ticket.model_json_schema(), tool_choice="required")
    response = client.post("/v1/chat/completions", json=body).json()
    call = response["choices"][0]["message"]["tool_calls"][0]
    assert call["function"]["name"] == "triage"
    assert json.loads(call["function"]["arguments"]) == EXPECTED.model_dump(mode="json")


def test_content_is_compact_json_in_property_order(client):
    schema = {
        "type": "object",
        "properties": {
            "z": {"type": "boolean"},
            "kind": {"const": "ticket"},
            "a": {"enum": ["x", "y"]},
        },
    }
    response = client.post("/v1/chat/completions", json=schema_body(schema))
    content = response.json()["choices"][0]["message"]["content"]
    assert content == '{"z":true,"kind":"ticket","a":"x"}'


def test_answers_equal_systemone(client):
    """The questions the endpoint asks, answered by /v1/systemone, give the same
    probabilities, also with fixed ones the fake backend does not order."""
    body = schema_body(Ticket.model_json_schema())
    response = client.post("/v1/chat/completions", json=body).json()
    assert response["decision"] == systemone(client, body)
    assert set(response["decision"]["answers"]) == {
        "team", "priority", "urgent", "severity", "customer.tier"
    }  # fmt: skip


# -- the request ----------------------------------------------------------------


def test_task_text_before_each_questions_instructions():
    body = schema_body(Ticket.model_json_schema())
    request = read_chat(body).body
    assert request["state"] == "Stripe is down"
    assert request["questions"]["team"]["instructions"] == (
        "You triage support tickets.\n\nTriage the ticket.\n\nWhich team?"
    )
    assert request["questions"]["customer.tier"] == {
        "type": "choice",
        "instructions": "You triage support tickets.\n\nTriage the ticket.\n\nTier",
        "criteria": {"free": None, "pro": None},
    }


def test_task_text_in_a_user_message_stays_in_the_state():
    """Only system and developer messages are task text: a client that wants
    the task in the state sends it as a user message."""
    messages = [{"role": "user", "content": "You triage support tickets. Stripe is down"}]
    request = read_chat(schema_body(Ticket.model_json_schema(), messages=messages)).body
    assert request["state"] == "You triage support tickets. Stripe is down"
    assert request["questions"]["team"]["instructions"] == "Triage the ticket.\n\nWhich team?"


def test_several_messages_are_a_json_list():
    messages = [
        {"role": "developer", "content": [{"type": "text", "text": "Be careful."}]},
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": None},
        {"role": "user", "content": [{"type": "text", "text": "A"}, {"type": "text", "text": "B"}]},
    ]
    schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}}
    request = read_chat({**schema_body(schema), "messages": messages}).body
    assert request["state"] == [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": ""},
        {"role": "user", "content": "A\nB"},
    ]
    assert request["questions"]["ok"] == {"type": "noul", "instructions": "Be careful."}


def test_images_in_order():
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": PNG}},
                {"type": "text", "text": "Is this broken?"},
                {"type": "image_url", "image_url": {"url": PNG + "#2", "detail": "low"}},
            ],
        }
    ]
    schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}}
    request = read_chat({**schema_body(schema), "messages": messages}).body
    assert request["state"] == "Is this broken?"
    assert request["images"] == [PNG, PNG + "#2"]


def read_error(body):
    with pytest.raises(Exception) as caught:
        read_chat(body)
    return caught.value


# -- refusals -------------------------------------------------------------------

FLAG = {"type": "object", "properties": {"ok": {"type": "boolean"}}}
OTHER = {"type": "object", "properties": {"other": {"type": "boolean"}}}
FREE = {"type": "object", "properties": {"ok": {"type": "boolean"}, "note": {"type": "string"}}}


@pytest.mark.parametrize(
    ("body", "param", "words"),
    [
        (schema_body(FREE), "response_format.json_schema.schema.properties.note", "free text"),
        (tool_body(FREE), "tools.0.function.parameters.properties.note", "free text"),
        (
            schema_body({"type": "array", "items": FLAG}),
            "response_format.json_schema.schema",
            "top level",
        ),
        ({"messages": MESSAGES}, "response_format", "JSON schema"),
        ({"messages": MESSAGES, "response_format": {"type": "json_object"}}, "response_format", ""),
        ({"messages": MESSAGES, "response_format": {"type": "text"}}, "response_format", ""),
        ({"messages": MESSAGES, "response_format": {"type": "xml"}}, "response_format.type", ""),
        (
            {"messages": MESSAGES, "response_format": {"type": "json_schema", "json_schema": {}}},
            "response_format.json_schema.schema",
            "no schema",
        ),
        (tool_body(FLAG, tool_choice="auto"), "response_format", "JSON schema"),
        (tool_body(FLAG, tool_choice="none"), "response_format", "JSON schema"),
        (
            tool_body(FLAG, response_format=schema_body(OTHER)["response_format"]),
            "tool_choice",
            "different schemas",
        ),
        (
            tool_body(FLAG, tool_choice={"type": "function", "function": {"name": "other"}}),
            "tool_choice.function.name",
            "'other'",
        ),
        (
            {
                **tool_body(FLAG),
                "tools": [tool_body(FLAG)["tools"][0]] * 2,
                "tool_choice": "required",
            },
            "tool_choice",
            "2 function tools",
        ),
        (tool_body(FLAG, tools=[{"type": "web_search"}]), "tools.0.type", "function tools"),
        (tool_body(FLAG, tool_choice="sometimes"), "tool_choice", ""),
        (schema_body(FLAG, n=2), "n", "n = 1"),
        (schema_body(FLAG, stream="yes"), "stream", "true or false"),
        (schema_body(FLAG, stream=True, stream_options=1), "stream_options", "object"),
        (schema_body(FLAG, model=3), "model", ""),
        (schema_body(FLAG, messages=[]), "messages", "non-empty"),
        (schema_body(FLAG, messages="hi"), "messages", "non-empty"),
        (schema_body(FLAG, messages=["hi"]), "messages.0", "object"),
        (schema_body(FLAG, messages=[{"role": "robot", "content": "x"}]), "messages.0.role", ""),
        (
            schema_body(FLAG, messages=[*MESSAGES, {"role": "tool", "content": "x"}]),
            "messages.2",
            "tool results",
        ),
        (
            schema_body(
                FLAG,
                messages=[{"role": "assistant", "content": None, "tool_calls": [{"id": "c"}]}],
            ),
            "messages.0.tool_calls",
            "tool calls",
        ),
        (
            schema_body(
                FLAG,
                messages=[
                    {"role": "user", "content": [{"type": "input_audio", "input_audio": {}}]}
                ],
            ),
            "messages.0.content.0",
            "'input_audio' parts",
        ),
        (
            schema_body(
                FLAG,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "see"},
                            {"type": "image_url", "image_url": {"url": "https://x.org/a.png"}},
                        ],
                    }
                ],
            ),
            "messages.0.content.1",
            "data URL",
        ),
        (schema_body(FLAG, messages=[{"role": "user", "content": 3}]), "messages.0.content", ""),
    ],
)
def test_refusals_name_the_field(client, body, param, words):
    error = refusal(client, body)
    assert error["param"] == param
    assert words in error["message"]


def test_the_sdk_reads_a_refusal(sdk):
    class Note(BaseModel):
        text: str

    with pytest.raises(openai.BadRequestError) as caught:
        sdk.chat.completions.parse(model="gpt-4o", messages=MESSAGES, response_format=Note)
    assert caught.value.param == "response_format.json_schema.schema.properties.text"
    assert caught.value.status_code == 400


def test_bodies_that_are_not_requests(client):
    response = client.post("/v1/chat/completions", content=b"{not json")
    assert response.status_code == 400
    assert refusal(client, ["a list"])["message"] == "the request body must be a JSON object"


def test_model_limits_are_checked_before_loading(tmp_path):
    loads = []
    folders = [
        write_model(tmp_path / "fake"),
        write_model(tmp_path / "small", max_choice_options=2, max_score_levels=2),
    ]

    def load(spec):
        loads.append(spec.name)
        return DecisionModel(FakeBackend(name=spec.name, max_choice_options=2, max_score_levels=2))

    pool = ModelPool(discover(folders), default="fake", budget=10**9, load=load)
    with TestClient(create_app(pool)) as client:
        assert loads == ["fake"]  # the default model, at startup
        error = refusal(client, schema_body(Ticket.model_json_schema(), model="small"))
        assert error["param"] == "response_format.json_schema.schema.properties.severity"
        assert error["message"] == "3 levels; this model takes at most 2 levels per question"
        assert loads == ["fake"]
        # Read from the folder: the default model's has no limits, its backend
        # does; the backend refuses when it answers, naming the field all the same.
        error = refusal(client, schema_body(Ticket.model_json_schema()))
        assert error["param"] == "response_format.json_schema.schema.properties.severity"


def test_the_models_refusal_names_the_field(tmp_path):
    """What the model refuses when it answers (here: images, for a text-only
    model) names the part of the request it is about."""
    with TestClient(create_app(pool_of(tmp_path))) as client:
        messages = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": PNG}}]}]
        error = refusal(client, schema_body(FLAG, messages=messages))
        assert error["param"] == "messages.0.content.0"
        assert error["code"] == "unsupported_media"


def test_truncation_header(tmp_path):
    with TestClient(create_app(pool_of(tmp_path, max_input_tokens=1))) as client:
        response = client.post("/v1/chat/completions", json=schema_body(FLAG))
        assert response.status_code == 200
        assert response.headers[TRUNCATED_HEADER] == "true"
        assert response.json()["decision"]["model"] == "fake"


# -- key, log, models -------------------------------------------------------------


def test_the_key_and_the_log(tmp_path):
    answered = []
    gpu = Gpu(pool_of(tmp_path))
    app = FastAPI(lifespan=gpu_lifespan(gpu))
    add_jev_api(app, gpu, api_key="secret", on_answer=answered.append)
    with TestClient(app) as client:
        response = client.post("/v1/chat/completions", json=schema_body(FLAG))
        assert response.status_code == 401
        assert response.json()["error"]["type"] == "authentication_error"
        sdk = openai.OpenAI(base_url="http://testserver/v1", api_key="secret", http_client=client)
        completion = sdk.chat.completions.create(**schema_body(FLAG))
        assert completion.choices[0].message.content == '{"ok":true}'
        assert [item.model for item in answered] == ["fake"]


def test_models_for_both_sdks(client, sdk):
    from typesafe_sdk import ListModelsResponse

    assert [model.id for model in sdk.models.list()] == ["fake"]
    model = sdk.models.retrieve("fake")
    assert (model.id, model.object, model.owned_by) == ("fake", "model", "mlx-decision")
    with pytest.raises(openai.NotFoundError) as caught:
        sdk.models.retrieve("gpt-4o")
    assert caught.value.code == "model_not_found"
    body = client.get("/v1/models").text
    assert [model.name for model in ListModelsResponse.model_validate_json(body).models] == ["fake"]


def test_a_tiny_model_answers_through_the_sdk(tmp_path):
    """A real model (tiny Clef): the SDK's typed object, and the same answers as
    /v1/systemone."""
    from tiny_models import write_clef

    folder = write_clef(tmp_path / "tiny-clef")
    pool = ModelPool(discover([folder]), budget=10**10)
    with TestClient(create_app(pool)) as client:
        sdk = openai.OpenAI(base_url="http://testserver/v1", api_key="x", http_client=client)
        completion = sdk.chat.completions.parse(
            model="tiny-clef", messages=MESSAGES, response_format=Ticket
        )
        parsed = completion.choices[0].message.parsed
        assert isinstance(parsed, Ticket)
        decision = completion.model_extra["decision"]
        body = schema_body(openai.lib._pydantic.to_strict_json_schema(Ticket))
        assert decision == systemone(client, body)
        # The typed object holds each question's top answer.
        team = decision["answers"]["team"]
        assert parsed.team == team["choice"]
        severity = decision["answers"]["severity"]["probabilities"]
        assert parsed.severity == 1 + int(max(severity, key=severity.__getitem__))
        assert parsed.urgent == (decision["answers"]["urgent"]["noul"] >= 0.5)
        response = sdk.responses.parse(
            model="tiny-clef",
            instructions=MESSAGES[0]["content"],
            input=MESSAGES[1]["content"],
            text_format=Ticket,
        )
        assert response.output_parsed == parsed
        assert response.model_extra["decision"]["answers"] == decision["answers"]


# -- the Responses API ----------------------------------------------------------


def responses_body(schema, **extra) -> dict:
    return {
        "model": "gpt-4o",
        "instructions": "You triage support tickets.",
        "input": "Stripe is down",
        "text": {"format": {"type": "json_schema", "name": "x", "schema": schema}},
        **extra,
    }


def responses_tool_body(schema, **extra) -> dict:
    return {
        "model": "gpt-4o",
        "input": "Stripe is down",
        "tools": [{"type": "function", "name": "triage", "parameters": schema}],
        "tool_choice": {"type": "function", "name": "triage"},
        **extra,
    }


def test_responses_parse_by_text_format(client, sdk):
    response = sdk.responses.parse(
        model="gpt-4o",
        instructions="You triage support tickets.",
        input="Stripe is down",
        text_format=Ticket,
    )
    assert response.output_parsed == EXPECTED
    assert response.status == "completed"
    assert response.model == "fake"
    assert response.id.startswith("resp_")
    (item,) = response.output
    assert item.type == "message" and item.role == "assistant"
    assert response.usage.input_tokens == response.usage.total_tokens > 0
    assert response.usage.output_tokens == 0
    body = responses_body(openai.lib._pydantic.to_strict_json_schema(Ticket))
    assert response.model_extra["decision"] == systemone_of(client, read_responses(body))


def systemone_of(client, translated) -> dict:
    return client.post("/v1/systemone", json=translated.body).json()


@pytest.mark.parametrize(
    "tool", [openai.pydantic_responses_function_tool, openai.pydantic_function_tool]
)
def test_responses_parse_by_forced_function(sdk, tool):
    response = sdk.responses.parse(
        model="gpt-4o",
        input=[{"role": "user", "content": "Stripe is down"}],
        tools=[tool(Ticket)],
        tool_choice={"type": "function", "name": "Ticket"},
    )
    (call,) = response.output
    assert call.type == "function_call"
    assert call.name == "Ticket" and call.call_id.startswith("call_")
    assert call.parsed_arguments == EXPECTED


def test_responses_required_with_one_tool(client):
    body = responses_tool_body(Ticket.model_json_schema(), tool_choice="required")
    response = client.post("/v1/responses", json=body).json()
    (call,) = response["output"]
    assert json.loads(call["arguments"]) == EXPECTED.model_dump(mode="json")
    assert response["tool_choice"] == "required"  # the request's settings echoed


def test_responses_answers_equal_systemone(client):
    body = responses_body(Ticket.model_json_schema())
    response = client.post("/v1/responses", json=body).json()
    assert response["decision"] == systemone_of(client, read_responses(body))
    text = response["output"][0]["content"][0]["text"]
    assert json.loads(text) == EXPECTED.model_dump(mode="json")


def test_responses_input_items():
    items = [
        {"role": "developer", "content": "Be careful."},
        {"type": "message", "role": "user", "content": [
            {"type": "input_text", "text": "Is this broken?"},
            {"type": "input_image", "image_url": PNG, "detail": "auto"},
        ]},
        {"role": "assistant", "content": [{"type": "output_text", "text": "Which page?"}]},
        {"role": "user", "content": "The login"},
    ]  # fmt: skip
    body = responses_body(FLAG, input=items)
    request = read_responses(body).body
    assert request["state"] == [
        {"role": "user", "content": "Is this broken?"},
        {"role": "assistant", "content": "Which page?"},
        {"role": "user", "content": "The login"},
    ]
    assert request["images"] == [PNG]
    assert (
        request["questions"]["ok"]["instructions"] == "You triage support tickets.\n\nBe careful."
    )
    # A string input is the state as it is.
    assert read_responses(responses_body(FLAG)).body["state"] == "Stripe is down"


@pytest.mark.parametrize(
    ("body", "param", "words"),
    [
        (responses_body(FREE), "text.format.schema.properties.note", "free text"),
        (responses_tool_body(FREE), "tools.0.parameters.properties.note", "free text"),
        ({"input": "x"}, "text.format", "JSON schema"),
        ({"input": "x", "text": {"format": {"type": "json_object"}}}, "text.format", ""),
        ({"input": "x", "text": {"format": {"type": "yaml"}}}, "text.format.type", ""),
        ({"input": "x", "text": {"format": {"type": "json_schema"}}}, "text.format.schema", ""),
        ({"input": "x", "text": "json"}, "text", ""),
        (responses_tool_body(FLAG, tool_choice="auto"), "text.format", "JSON schema"),
        (
            responses_tool_body(FLAG, text=responses_body(OTHER)["text"]),
            "tool_choice",
            "different schemas",
        ),
        (
            responses_tool_body(FLAG, tool_choice={"type": "function", "name": "other"}),
            "tool_choice.name",
            "'other'",
        ),
        (
            responses_tool_body(FLAG, tool_choice={"type": "file_search"}),
            "tool_choice",
            "",
        ),
        (
            responses_tool_body(FLAG, tools=[{"type": "web_search"}]),
            "tools.0.type",
            "function tools",
        ),
        (responses_body(FLAG, previous_response_id="resp_1"), "previous_response_id", "stored"),
        (responses_body(FLAG, conversation="conv_1"), "conversation", "stored"),
        (responses_body(FLAG, prompt={"id": "pmpt_1"}), "prompt", "stored"),
        (responses_body(FLAG, stream="yes"), "stream", "true or false"),
        (responses_body(FLAG, instructions=["a"]), "instructions", "string"),
        (responses_body(FLAG, input={"role": "user"}), "input", ""),
        (
            responses_body(
                FLAG,
                input=[
                    {"role": "user", "content": "x"},
                    {"type": "function_call_output", "call_id": "c", "output": "{}"},
                ],
            ),
            "input.1",
            "'function_call_output' items",
        ),
        (
            responses_body(FLAG, input=[{"role": "user", "content": [{"type": "input_file"}]}]),
            "input.0.content.0",
            "'input_file' parts",
        ),
        (
            responses_body(
                FLAG,
                input=[{"role": "user", "content": [{"type": "input_image", "file_id": "file-1"}]}],
            ),
            "input.0.content.0",
            "file ids",
        ),
        (
            responses_body(
                FLAG,
                input=[
                    {
                        "role": "user",
                        "content": [{"type": "input_image", "image_url": "https://x.org/a.png"}],
                    }
                ],
            ),
            "input.0.content.0",
            "data URL",
        ),
    ],
)
def test_responses_refusals_name_the_field(client, body, param, words):
    response = client.post("/v1/responses", json=body)
    assert response.status_code == 400, response.text
    error = response.json()["error"]
    assert error["param"] == param
    assert words in error["message"]


def test_responses_model_refusal_names_the_part(client):
    items = [{"role": "user", "content": [{"type": "input_image", "image_url": PNG}]}]
    response = client.post("/v1/responses", json=responses_body(FLAG, input=items))
    assert response.status_code == 400
    assert response.json()["error"]["param"] == "input.0.content.0"


def test_the_sdk_reads_a_responses_refusal(sdk):
    class Note(BaseModel):
        text: str

    with pytest.raises(openai.BadRequestError) as caught:
        sdk.responses.parse(model="gpt-4o", input="x", text_format=Note)
    assert caught.value.param == "text.format.schema.properties.text"


# -- logprobs -------------------------------------------------------------------

MIXED = {
    "type": "object",
    "properties": {
        "kind": {"const": "ticket"},
        "team": {"enum": ["billing", "tech", "café"]},
        "meta": {
            "type": "object",
            "properties": {
                "urgent": {"type": "boolean"},
                "severity": {"type": "integer", "minimum": 1, "maximum": 3},
            },
        },
    },
}
# Not in the options' order, a tie and a zero.
FIXED = {
    "team": {"billing": 0.2, "tech": 0.0, "café": 0.8},
    "meta.urgent": {"true": 0.3, "false": 0.7},
    "meta.severity": {"0": 0.4, "1": 0.4, "2": 0.2},
}


@pytest.fixture
def fixed_client(tmp_path):
    with TestClient(create_app(pool_of(tmp_path, fixed=FIXED))) as client:
        yield client


def chat_logprobs(client, top=None, **extra):
    body = schema_body(MIXED, logprobs=True, **extra)
    if top is not None:
        body["top_logprobs"] = top
    response = client.post("/v1/chat/completions", json=body).json()
    choice = response["choices"][0]
    return choice["message"]["content"], choice["logprobs"]["content"], response["decision"]


def test_logprob_pieces_concatenate_to_the_content(fixed_client):
    content, pieces, _ = chat_logprobs(fixed_client)
    assert content == '{"kind":"ticket","team":"café","meta":{"urgent":false,"severity":1}}'
    assert "".join(piece["token"] for piece in pieces) == content
    assert [piece["token"] for piece in pieces] == [
        '{"kind":"ticket","team":', '"café"', ',"meta":{"urgent":', "false",
        ',"severity":', "1", "}}",
    ]  # fmt: skip
    for piece in pieces:
        assert piece["bytes"] == list(piece["token"].encode("utf-8"))
    for piece in pieces[::2]:  # the JSON around the values
        assert piece["logprob"] == 0.0 and piece["top_logprobs"] == []


def test_logprobs_are_the_answers_probabilities(fixed_client):
    import math

    _, pieces, decision = chat_logprobs(fixed_client, top=20)
    team, urgent, severity = pieces[1], pieces[3], pieces[5]
    answers = decision["answers"]
    assert math.exp(team["logprob"]) == pytest.approx(answers["team"]["probabilities"]["café"])
    assert math.exp(urgent["logprob"]) == pytest.approx(1 - answers["meta.urgent"]["noul"])
    # A tie goes to the lower level, first among the alternatives too.
    assert math.exp(severity["logprob"]) == pytest.approx(0.4)
    assert [alt["token"] for alt in severity["top_logprobs"]] == ["1", "2", "3"]
    assert [alt["token"] for alt in team["top_logprobs"]] == ['"café"', '"billing"', '"tech"']
    assert team["top_logprobs"][-1]["logprob"] == -9999.0  # a probability of zero
    assert [alt["token"] for alt in urgent["top_logprobs"]] == ["false", "true"]
    for piece in (team, urgent, severity):
        assert piece["top_logprobs"][0]["logprob"] == piece["logprob"]


@pytest.mark.parametrize(("top", "count"), [(None, 0), (0, 0), (1, 1), (2, 2), (20, 3)])
def test_top_logprobs_count(fixed_client, top, count):
    _, pieces, _ = chat_logprobs(fixed_client, top=top)
    assert len(pieces[1]["top_logprobs"]) == count


def test_no_logprobs_unless_asked_nor_for_a_function(client):
    response = client.post("/v1/chat/completions", json=schema_body(FLAG)).json()
    assert response["choices"][0]["logprobs"] is None
    response = client.post("/v1/chat/completions", json=tool_body(FLAG, logprobs=True)).json()
    assert response["choices"][0]["logprobs"] is None
    response = client.post("/v1/responses", json=responses_body(FLAG)).json()
    assert response["output"][0]["content"][0]["logprobs"] == []


@pytest.mark.parametrize(
    ("extra", "param"),
    [
        ({"logprobs": True, "top_logprobs": 21}, "top_logprobs"),
        ({"logprobs": True, "top_logprobs": -1}, "top_logprobs"),
        ({"logprobs": True, "top_logprobs": "3"}, "top_logprobs"),
        ({"logprobs": True, "top_logprobs": True}, "top_logprobs"),
        ({"logprobs": "yes"}, "logprobs"),
    ],
)
def test_logprob_refusals(client, extra, param):
    assert refusal(client, schema_body(FLAG, **extra))["param"] == param


def test_responses_include_refusal(client):
    error = refusal_at(client, "/v1/responses", responses_body(FLAG, include="logprobs"))
    assert error["param"] == "include"


def refusal_at(client, path, body) -> dict:
    response = client.post(path, json=body)
    assert response.status_code == 400, response.text
    return response.json()["error"]


def test_the_sdk_reads_logprobs(fixed_client):
    import math

    sdk = openai.OpenAI(base_url="http://testserver/v1", api_key="x", http_client=fixed_client)
    completion = sdk.chat.completions.create(**schema_body(MIXED), logprobs=True, top_logprobs=2)
    pieces = completion.choices[0].logprobs.content
    assert "".join(piece.token for piece in pieces) == completion.choices[0].message.content
    assert math.exp(pieces[1].logprob) == pytest.approx(0.8)
    assert [alt.token for alt in pieces[1].top_logprobs] == ['"café"', '"billing"']
    response = sdk.responses.create(
        **responses_body(MIXED), include=["message.output_text.logprobs"], top_logprobs=1
    )
    part = response.output[0].content[0]
    assert "".join(piece.token for piece in part.logprobs) == part.text == response.output_text
    assert [len(piece.top_logprobs) for piece in part.logprobs] == [0, 1, 0, 1, 0, 1, 0]


# -- streaming ------------------------------------------------------------------


def events(response) -> list[tuple[str | None, object]]:
    """A server-sent event stream as (event name, data) pairs."""
    assert response.headers["content-type"].startswith("text/event-stream")
    out = []
    for block in response.text.strip().split("\n\n"):
        name, data = None, None
        for line in block.split("\n"):
            if line.startswith("event: "):
                name = line.removeprefix("event: ")
            elif line.startswith("data: "):
                raw = line.removeprefix("data: ")
                data = raw if raw == "[DONE]" else json.loads(raw)
        out.append((name, data))
    return out


def test_chat_stream_helper(sdk):
    with sdk.chat.completions.stream(
        model="gpt-4o",
        messages=MESSAGES,
        response_format=Ticket,
        stream_options={"include_usage": True},
    ) as stream:
        kinds = [event.type for event in stream]
        final = stream.get_final_completion()
    assert final.choices[0].message.parsed == EXPECTED
    assert final.choices[0].finish_reason == "stop"
    assert final.usage.prompt_tokens > 0
    assert "content.done" in kinds


def test_chat_stream_helper_with_a_function(sdk):
    with sdk.chat.completions.stream(
        model="gpt-4o",
        messages=MESSAGES,
        tools=[openai.pydantic_function_tool(Ticket)],
        tool_choice={"type": "function", "function": {"name": "Ticket"}},
    ) as stream:
        final = stream.get_final_completion()
    (call,) = final.choices[0].message.tool_calls
    assert call.function.parsed_arguments == EXPECTED
    assert final.choices[0].finish_reason == "tool_calls"


def test_chat_stream_chunks(client):
    body = schema_body(FLAG, stream=True, logprobs=True, stream_options={"include_usage": True})
    response = client.post("/v1/chat/completions", json=body)
    assert response.status_code == 200
    (_, first), (_, finish), (_, usage), (_, done) = events(response)
    assert first["object"] == "chat.completion.chunk" and first["usage"] is None
    assert first["choices"][0]["delta"] == {"role": "assistant", "content": '{"ok":true}'}
    tokens = [piece["token"] for piece in first["choices"][0]["logprobs"]["content"]]
    assert "".join(tokens) == '{"ok":true}'
    assert finish["choices"][0]["finish_reason"] == "stop"
    assert finish["decision"]["answers"]["ok"]["type"] == "noul"
    assert usage["choices"] == [] and usage["usage"]["prompt_tokens"] > 0
    assert done == "[DONE]"
    assert len({first["id"], finish["id"], usage["id"]}) == 1
    # Without include_usage: no usage chunk, no usage key.
    body = schema_body(FLAG, stream=True)
    (_, first), (_, finish), (_, done) = events(client.post("/v1/chat/completions", json=body))
    assert "usage" not in first and done == "[DONE]"


def test_errors_before_a_stream_are_plain(client):
    for path, body in (
        ("/v1/chat/completions", schema_body(FREE, stream=True)),
        ("/v1/responses", responses_body(FREE, stream=True)),
    ):
        response = client.post(path, json=body)
        assert response.status_code == 400
        assert response.headers["content-type"] == "application/json"
        assert response.json()["error"]["param"].endswith("properties.note")


def test_responses_stream_helper(sdk):
    with sdk.responses.stream(
        model="gpt-4o", instructions="Triage.", input="Stripe is down", text_format=Ticket
    ) as stream:
        kinds = [event.type for event in stream]
        final = stream.get_final_response()
    assert final.output_parsed == EXPECTED
    assert final.status == "completed"
    assert kinds == [
        "response.created",
        "response.in_progress",
        "response.output_item.added",
        "response.content_part.added",
        "response.output_text.delta",
        "response.output_text.done",
        "response.content_part.done",
        "response.output_item.done",
        "response.completed",
    ]


def test_responses_stream_helper_with_a_function(sdk):
    with sdk.responses.stream(
        model="gpt-4o",
        input="Stripe is down",
        tools=[openai.pydantic_responses_function_tool(Ticket)],
        tool_choice={"type": "function", "name": "Ticket"},
    ) as stream:
        kinds = [event.type for event in stream]
        final = stream.get_final_response()
    assert final.output[0].parsed_arguments == EXPECTED
    assert "response.function_call_arguments.done" in kinds


def test_responses_stream_events(client):
    body = responses_body(FLAG, stream=True, include=["message.output_text.logprobs"])
    stream = events(client.post("/v1/responses", json=body))
    assert [name for name, _ in stream] == [data["type"] for _, data in stream]
    assert [data["sequence_number"] for _, data in stream] == list(range(len(stream)))
    created, completed = stream[0][1]["response"], stream[-1][1]["response"]
    assert created["status"] == "in_progress" and created["output"] == []
    assert "decision" not in created and "decision" in completed
    (delta,) = [data for name, data in stream if name == "response.output_text.delta"]
    assert delta["delta"] == '{"ok":true}'
    assert "".join(piece["token"] for piece in delta["logprobs"]) == delta["delta"]


def test_the_same_schema_in_both_places_is_the_forced_call(client):
    """Instructor's Responses tools mode sends the schema as the text format and
    as the forced function: answered once, as the function call."""
    body = responses_tool_body(FLAG, text=responses_body(FLAG)["text"])
    (item,) = client.post("/v1/responses", json=body).json()["output"]
    assert item["type"] == "function_call" and item["arguments"] == '{"ok":true}'
    body = tool_body(FLAG, response_format=schema_body(FLAG)["response_format"])
    message = client.post("/v1/chat/completions", json=body).json()["choices"][0]["message"]
    assert message["tool_calls"][0]["function"]["arguments"] == '{"ok":true}'


def test_a_forced_functions_description_is_task_text():
    """Instructor and LangChain move the class docstring into the function's
    description and leave it out of the parameters."""
    parameters = {"type": "object", "properties": {"ok": {"type": "boolean", "description": "OK?"}}}
    chat = tool_body(parameters)
    chat["tools"][0]["function"]["description"] = "Triage a ticket."
    request = read_chat(chat).body
    assert request["questions"]["ok"]["instructions"] == (
        "You triage support tickets.\n\nTriage a ticket.\n\nOK?"
    )
    responses = responses_tool_body(parameters)
    responses["tools"][0]["description"] = "Triage a ticket."
    request = read_responses(responses).body
    assert request["questions"]["ok"]["instructions"] == "Triage a ticket.\n\nOK?"
    # Said once when the parameters carry it too (the OpenAI SDK's tools).
    tool = openai.pydantic_function_tool(Ticket)
    body = {**tool_body(FLAG), "tools": [tool], "tool_choice": "required"}
    assert read_chat(body).body["questions"]["urgent"]["instructions"] == (
        "You triage support tickets.\n\nTriage the ticket.\n\nUrgent"
    )
    chat["tools"][0]["function"]["description"] = 3
    error = read_error(chat)
    assert error.param == "tools.0.function.description"


def test_a_formats_description_is_task_text():
    """pydantic-ai's native output puts the docstring beside the schema."""
    parameters = {"type": "object", "properties": {"ok": {"type": "boolean", "description": "OK?"}}}
    chat = schema_body(parameters)
    chat["response_format"]["json_schema"]["description"] = "Triage a ticket."
    request = read_chat(chat).body
    assert request["questions"]["ok"]["instructions"] == (
        "You triage support tickets.\n\nTriage a ticket.\n\nOK?"
    )
    responses = responses_body(parameters)
    responses["text"]["format"]["description"] = "Triage a ticket."
    assert read_responses(responses).body["questions"]["ok"]["instructions"] == (
        "You triage support tickets.\n\nTriage a ticket.\n\nOK?"
    )
    responses["text"]["format"]["description"] = ["x"]
    with pytest.raises(DecisionError) as caught:
        read_responses(responses)
    assert caught.value.param == "text.format.description"


# -- what the routes share with /v1/systemone ------------------------------------


@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/responses"])
def test_limits_encodings_and_hosts_as_systemone(tmp_path, path):
    from mlx_decision.server import zstd

    body = schema_body(FLAG) if path.endswith("completions") else responses_body(FLAG)
    data = json.dumps(body).encode()
    app = create_app(pool_of(tmp_path), max_body_bytes=2000, host="127.0.0.1", port=8000)
    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        headers = {"Content-Type": "application/json"}
        compressed = client.post(
            path, content=zstd.compress(data), headers={**headers, "Content-Encoding": "zstd"}
        )
        assert compressed.status_code == 200
        assert compressed.json()["decision"] == client.post(path, json=body).json()["decision"]
        gzip = client.post(path, content=data, headers={**headers, "Content-Encoding": "gzip"})
        assert gzip.status_code == 415
        large = json.dumps({**body, "metadata": {"pad": "x" * 3000}}).encode()
        assert client.post(path, content=large, headers=headers).status_code == 413
        foreign = client.post(path, json=body, headers={"Origin": "https://example.com"})
        assert foreign.status_code == 403
    # Another name for the address (DNS rebinding): refused by the Host check.
    other = create_app(pool_of(tmp_path / "other"), host="127.0.0.1", port=8000)
    with TestClient(other, base_url="http://evil.example:8000") as client:
        assert client.post(path, json=body).status_code == 403


def test_sampling_and_output_settings_are_ignored(client):
    ignored = {
        "temperature": 0.7, "top_p": 0.9, "seed": 1, "max_tokens": 5,
        "max_completion_tokens": 5, "presence_penalty": 1, "frequency_penalty": 1,
        "stop": ["\n"], "reasoning_effort": "low", "parallel_tool_calls": False,
        "store": True, "metadata": {"a": "b"}, "user": "u", "service_tier": "auto",
        "something_new": {"x": 1},
    }  # fmt: skip
    plain = client.post("/v1/chat/completions", json=schema_body(FLAG)).json()
    answered = client.post("/v1/chat/completions", json=schema_body(FLAG, **ignored)).json()
    assert answered["choices"][0]["message"]["content"] == plain["choices"][0]["message"]["content"]
    responses = responses_body(
        FLAG, max_output_tokens=5, reasoning={"effort": "low"}, truncation="auto", **ignored
    )
    assert client.post("/v1/responses", json=responses).status_code == 200
