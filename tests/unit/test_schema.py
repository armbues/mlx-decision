"""The schema reader: JSON Schema objects to questions, and answers back in shape."""

import enum
import json
from typing import Literal, Optional

import pytest
from pydantic import BaseModel, Field

from mlx_decision.backend import Capabilities
from mlx_decision.errors import DecisionError
from mlx_decision.schema import MAX_RANGE_LEVELS, at, read_schema, top_option
from mlx_decision.types import (
    Choice,
    ChoiceAnswer,
    Noul,
    NoulAnswer,
    Score,
    ScoreAnswer,
)


class Priority(enum.StrEnum):
    low = "low"
    high = "high"


class Level(enum.IntEnum):
    one = 1
    two = 2
    three = 3


class Customer(BaseModel):
    """The customer who wrote."""

    tier: Literal["free", "pro"]
    churn_risk: bool = Field(False, description="Will they leave?")


class Ticket(BaseModel):
    """Triage a support ticket."""

    team: Literal["billing", "tech"] = Field(description="Which team handles it")
    priority: Priority
    urgent: bool
    severity: int = Field(ge=1, le=5, description="How bad")
    customer: Customer
    kind: Literal["ticket"] = "ticket"


def obj(**properties) -> dict:
    return {"type": "object", "properties": properties}


def refused(schema, capabilities=None) -> DecisionError:
    with pytest.raises(DecisionError) as caught:
        read_schema(schema, capabilities)
    return caught.value


def choice(answer: str, *options: str) -> ChoiceAnswer:
    return ChoiceAnswer(
        choice=answer,
        confidence=1.0,
        probabilities={option: float(option == answer) for option in options},
    )


def score(level: int, levels: int) -> ScoreAnswer:
    probabilities = {str(index): 0.1 for index in range(levels)}
    probabilities[str(level)] = 0.6
    return ScoreAnswer(score=level, confidence=0.5, legend={}, probabilities=probabilities)


# -- pydantic classes --------------------------------------------------------


def test_pydantic_class_becomes_questions():
    read = read_schema(Ticket.model_json_schema())
    assert read.description == "Triage a support ticket."
    assert read.questions == {
        "team": Choice(
            instructions="Which team handles it", criteria={"billing": None, "tech": None}
        ),
        # An Enum's $ref: the class name is the title.
        "priority": Choice(instructions="Priority", criteria={"low": None, "high": None}),
        "urgent": Noul(instructions="Urgent"),
        "severity": Score(instructions="How bad", criteria=["1", "2", "3", "4", "5"]),
        "customer.tier": Choice(instructions="Tier", criteria={"free": None, "pro": None}),
        # Outside required (it has a default): answered all the same.
        "customer.churn_risk": Noul(instructions="Will they leave?"),
    }
    assert [item.key for item in read.fields] == [
        "team", "priority", "urgent", "severity", "customer.tier", "customer.churn_risk", "kind"
    ]  # fmt: skip
    assert read.path("customer.tier") == "properties.customer.properties.tier"
    assert read.find("kind").kind == "const"
    assert read.find("severity").options == {"0": 1, "1": 2, "2": 3, "3": 4, "4": 5}


def test_answers_rebuilt_in_shape_and_order():
    read = read_schema(Ticket.model_json_schema())
    answers = {
        "team": choice("tech", "billing", "tech"),
        "priority": choice("high", "low", "high"),
        "urgent": NoulAnswer(noul=0.5),
        "severity": score(3, 5),
        "customer.tier": choice("free", "free", "pro"),
        "customer.churn_risk": NoulAnswer(noul=0.49),
    }
    built = read.build(answers)
    assert json.dumps(built, separators=(",", ":")) == (
        '{"team":"tech","priority":"high","urgent":true,"severity":4,'
        '"customer":{"tier":"free","churn_risk":false},"kind":"ticket"}'
    )
    assert Ticket.model_validate(built).severity == 4


def test_int_enum_and_int_literal_are_scores():
    class Rated(BaseModel):
        level: Level
        stars: Literal[3, 1, 2]

    read = read_schema(Rated.model_json_schema())
    assert read.questions["level"] == Score(instructions="Level", criteria=["1", "2", "3"])
    # In order of value, whatever order the schema lists them in.
    assert read.questions["stars"].criteria == ["1", "2", "3"]
    assert read.find("stars").options == {"0": 1, "1": 2, "2": 3}


def test_optional_field_is_refused_as_nullable():
    class Maybe(BaseModel):
        team: Optional[Literal["a", "b"]] = None  # noqa: UP045 - as users write it

    error = refused(Maybe.model_json_schema())
    assert error.param == "properties.team"
    assert "nullable" in error.message


def test_recursive_class_is_refused():
    class Node(BaseModel):
        flag: bool
        child: "Node"

    error = refused(Node.model_json_schema())
    assert error.param == "properties.child"
    assert "contains itself" in error.message


def test_strict_schema_as_the_openai_sdk_writes_it():
    # References with keys next to them inlined, every property required,
    # additionalProperties false on every object.
    schema = {
        "type": "object",
        "additionalProperties": False,
        "required": ["priority", "customer"],
        "properties": {
            "priority": {"$ref": "#/$defs/Priority", "description": "How soon"},
            "customer": {
                "type": "object",
                "additionalProperties": False,
                "required": ["tier"],
                "properties": {"tier": {"type": "string", "enum": ["free", "pro"]}},
            },
        },
        "$defs": {"Priority": {"enum": ["low", "high"], "title": "Priority", "type": "string"}},
    }
    read = read_schema(schema)
    # The description next to the reference wins over the target's title.
    assert read.questions["priority"].instructions == "How soon"
    assert read.questions["customer.tier"].instructions is None
    assert list(read.questions) == ["priority", "customer.tier"]


# -- hand-written schemas ---------------------------------------------------


def test_consts_with_descriptions_are_criteria():
    schema = obj(
        team={
            "description": "Who handles it",
            "oneOf": [
                {"const": "billing", "description": "Payments and invoices"},
                {"const": "tech"},
            ],
        },
        size={
            "anyOf": [
                {"const": 2, "description": "big"},
                {"const": 1, "description": "small"},
                {"type": "integer", "enum": [3]},
            ]
        },
    )
    read = read_schema(schema)
    assert read.questions["team"] == Choice(
        instructions="Who handles it", criteria={"billing": "Payments and invoices", "tech": None}
    )
    assert read.questions["size"] == Score(criteria=["small", "big", "3"])
    assert read.find("size").options == {"0": 1, "1": 2, "2": 3}


def test_references_definitions_and_allof():
    schema = {
        "type": "object",
        "properties": {
            "a": {"allOf": [{"$ref": "#/definitions/Flag"}], "description": "First"},
            "b": {"$ref": "#/definitions/Alias"},
            "c": {"$ref": "#/definitions/Odd~1Name"},
        },
        "definitions": {
            "Flag": {"type": "boolean", "description": "A flag"},
            "Alias": {"$ref": "#/definitions/Flag", "title": "Alias"},
            "Odd/Name": {"type": "boolean"},
        },
    }
    read = read_schema(schema)
    assert read.questions["a"] == Noul(instructions="First")
    # Keys next to a reference override the target's: the alias's title stays,
    # the flag's description comes through.
    assert read.questions["b"] == Noul(instructions="A flag")
    assert read.questions["c"] == Noul()


def test_top_level_reference():
    schema = {"$ref": "#/$defs/T", "$defs": {"T": obj(x={"type": "boolean"})}}
    assert list(read_schema(schema).questions) == ["x"]


@pytest.mark.parametrize(
    ("bounds", "levels"),
    [
        ({"minimum": 0, "maximum": 3}, [0, 1, 2, 3]),
        ({"exclusiveMinimum": 0, "exclusiveMaximum": 3}, [1, 2]),
        ({"minimum": 0.5, "maximum": 2.5}, [1, 2]),
        ({"exclusiveMinimum": 0.5, "exclusiveMaximum": 2.5}, [1, 2]),
        ({"minimum": 0, "exclusiveMinimum": True, "maximum": 2}, [1, 2]),  # draft 4
        ({"minimum": 0, "exclusiveMinimum": 1, "maximum": 3}, [2, 3]),
        ({"minimum": -2, "maximum": 0, "multipleOf": 1}, [-2, -1, 0]),
    ],
)
def test_integer_bounds(bounds, levels):
    read = read_schema(obj(n={"type": "integer", **bounds}))
    assert list(read.find("n").options.values()) == levels
    assert read.questions["n"].criteria == [str(level) for level in levels]


@pytest.mark.parametrize(
    "schema",
    [
        {"const": "x"},
        {"enum": ["x"]},
        {"type": "string", "const": "x", "enum": ["x"]},
        {"oneOf": [{"const": "x"}]},
        {"type": "integer", "minimum": 4, "maximum": 4},
        {"enum": [True]},
        {"type": "null"},
        {"const": {"nested": [1]}},
    ],
)
def test_one_possible_value_is_filled(schema):
    read = read_schema(obj(filled=schema, asked={"type": "boolean"}))
    assert list(read.questions) == ["asked"]
    built = read.build({"asked": NoulAnswer(noul=1.0)})
    assert list(built) == ["filled", "asked"]
    assert read.find("filled").kind == "const"


def test_boolean_enum_is_a_noul():
    assert read_schema(obj(x={"enum": [False, True]})).questions["x"] == Noul()


def test_top_option():
    assert top_option(NoulAnswer(noul=0.5)) == "true"
    assert top_option(NoulAnswer(noul=0.4999)) == "false"
    assert top_option(choice("b", "a", "b")) == "b"
    tie = ScoreAnswer(
        score=1.5, confidence=0, legend={}, probabilities={"0": 0.1, "1": 0.4, "2": 0.4, "3": 0.1}
    )
    assert top_option(tie) == "1"


# -- refusals ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("schema", "param", "words"),
    [
        (obj(s={"type": "string"}), "properties.s", "free text"),
        (obj(s={"type": "string", "format": "date"}), "properties.s", "free text"),
        (obj(n={"type": "number", "minimum": 0, "maximum": 1}), "properties.n", "numbers"),
        (obj(a={"type": "array", "items": {"type": "boolean"}}), "properties.a", "lists"),
        (obj(i={"type": "integer"}), "properties.i", "minimum and a maximum"),
        (obj(i={"type": "integer", "minimum": 0}), "properties.i", "minimum and a maximum"),
        (obj(i={"type": "integer", "minimum": 3, "maximum": 1}), "properties.i", "no whole"),
        (
            obj(i={"type": "integer", "minimum": 0, "maximum": 10, "multipleOf": 2}),
            "properties.i.multipleOf",
            "multipleOf",
        ),
        (
            obj(i={"type": "integer", "minimum": "0", "maximum": 2}),
            "properties.i.minimum",
            "number",
        ),
        (obj(n={"type": ["boolean", "null"]}), "properties.n", "nullable"),
        (obj(n={"enum": ["a", "b", None]}), "properties.n", "nullable"),
        (obj(n={"anyOf": [{"type": "boolean"}, {"type": "null"}]}), "properties.n", "nullable"),
        (obj(n={"oneOf": [{"const": "a"}, {"const": None}]}), "properties.n", "nullable"),
        (obj(t={"type": ["boolean", "integer"]}), "properties.t.type", "several types"),
        (obj(e={"enum": ["a", 1]}), "properties.e", "mix"),
        (obj(e={"enum": [1.5, 2.5]}), "properties.e", "mix"),
        (obj(e={"enum": ["a", "a"]}), "properties.e", "listed twice"),
        (obj(e={"enum": []}), "properties.e", "at least one"),
        (obj(e={"enum": "a"}), "properties.e.enum", "list"),
        (obj(e={"enum": [1, 3]}), "properties.e", "consecutive"),
        (obj(e={"const": "c", "enum": ["a", "b"]}), "properties.e", "const"),
        (obj(o={"anyOf": [{"const": "a"}, {"type": "string"}]}), "properties.o.anyOf.1", "consts"),
        (obj(o={"anyOf": []}), "properties.o.anyOf", "non-empty"),
        (obj(o={"anyOf": [{"const": "a"}], "oneOf": [{"const": "b"}]}), "properties.o", "both"),
        (
            obj(o={"allOf": [{"type": "boolean"}, {"description": "x"}]}),
            "properties.o.allOf",
            "single",
        ),
        (obj(x={}), "properties.x", "any value"),
        (obj(x={"description": "only words"}), "properties.x", "any value"),
        (obj(x=True), "properties.x", "any value"),
        (obj(x=False), "properties.x", "not a schema"),
        (obj(x={"type": "boolean", "description": 3}), "properties.x.description", "text"),
        (obj(x={"type": "object"}), "properties.x", "needs properties"),
        (obj(x={"type": "date"}), "properties.x", "'date'"),
        (obj(x={"$ref": "https://example.com/s.json"}), "properties.x.$ref", "into the schema"),
        (obj(x={"$ref": "#/$defs/Missing"}), "properties.x.$ref", "points to nothing"),
        (obj(x={"$ref": "#anchor"}), "properties.x.$ref", "points to nothing"),
        (obj(**{"": {"type": "boolean"}}), "properties.", "empty"),
        (obj(**{" ": {"type": "boolean"}}), "properties. ", "empty"),
        ({**obj(x={"type": "boolean"}), "required": ["x", "y"]}, "required", "'y'"),
        ({**obj(x={"type": "boolean"}), "required": "x"}, "required", "list"),
        (
            {**obj(x={"type": "boolean"}), "patternProperties": {"^a": {"type": "boolean"}}},
            "patternProperties",
            "patternProperties",
        ),
        (
            {**obj(x={"type": "boolean"}), "additionalProperties": {"type": "boolean"}},
            "additionalProperties",
            "additionalProperties",
        ),
        (
            obj(o={**obj(x={"type": "boolean"}), "additionalProperties": {"type": "string"}}),
            "properties.o.additionalProperties",
            "additionalProperties",
        ),
        (
            obj(o=obj(deep=obj(s={"type": "string"}))),
            "properties.o.properties.deep.properties.s",
            "free",
        ),
        ({"type": "array", "items": {"type": "boolean"}}, "", "top level"),
        ({"type": "boolean"}, "", "top level"),
        ({"description": "nothing"}, "", "top level"),
        ([{"type": "boolean"}], "", "JSON object"),
        ({"type": "object"}, "", "needs properties"),
        ({"type": "object", "properties": {}}, "", "needs properties"),
        (obj(a={"const": 1}, b={"enum": ["x"]}), "", "nothing to answer"),
        (
            {"properties": {"a.b": {"type": "boolean"}, "a": obj(b={"type": "boolean"})}},
            "properties.a.properties.b",
            "keyed 'a.b'",
        ),
    ],
)
def test_refusals_name_the_field(schema, param, words):
    error = refused(schema)
    assert error.param == param
    assert words in error.message


def test_reference_cycles():
    chain = {"$defs": {"A": {"$ref": "#/$defs/B"}, "B": {"$ref": "#/$defs/A"}}}
    error = refused({**obj(x={"$ref": "#/$defs/A"}), **chain})
    assert error.param == "properties.x"
    assert "contains itself" in error.message
    error = refused({**obj(x=obj(y={"$ref": "#"})), "description": "root"})
    assert error.param == "properties.x.properties.y"
    # The same definition used twice side by side is no cycle.
    flag = {"$defs": {"F": {"type": "boolean"}}}
    read = read_schema({**obj(a={"$ref": "#/$defs/F"}, b={"$ref": "#/$defs/F"}), **flag})
    assert list(read.questions) == ["a", "b"]


def test_deep_nesting_is_refused():
    schema = {"type": "boolean"}
    for _ in range(120):
        schema = obj(x=schema)
    error = refused(schema)
    assert "nested deeper" in error.message


# -- the model's limits ------------------------------------------------------


def test_option_and_level_limits():
    caps = Capabilities(max_choice_options=2, max_score_levels=3)
    assert read_schema(obj(c={"enum": ["a", "b"]}), caps)
    error = refused(obj(c={"enum": ["a", "b", "c"]}), caps)
    assert (error.param, error.message) == (
        "properties.c",
        "3 options; this model takes at most 2 options per question",
    )
    assert read_schema(obj(s={"type": "integer", "minimum": 1, "maximum": 3}), caps)
    error = refused(obj(s={"type": "integer", "minimum": 1, "maximum": 4}), caps)
    assert error.message == "4 levels; this model takes at most 3 levels per question"
    error = refused(obj(s={"oneOf": [{"const": n} for n in range(4)]}), caps)
    assert error.param == "properties.s"


def test_ranges_are_capped_without_a_model_limit():
    top = MAX_RANGE_LEVELS - 1
    assert read_schema(obj(s={"type": "integer", "minimum": 0, "maximum": top}))
    error = refused(obj(s={"type": "integer", "minimum": 0, "maximum": 10**18}))
    assert error.message.startswith("1,000,000,000,000,000,001 levels")


def test_question_types_the_model_lacks():
    caps = Capabilities(question_types=frozenset({"choice"}))
    error = refused(obj(c={"enum": ["a", "b"]}, b={"type": "boolean"}), caps)
    assert error.param == "properties.b"
    assert "yes/no" in error.message


def test_at_puts_the_callers_path_first():
    prefix = "response_format.json_schema.schema"
    error = at(prefix, refused(obj(s={"type": "string"})))
    assert error.param == "response_format.json_schema.schema.properties.s"
    assert at(prefix, refused({"type": "boolean"})).param == prefix
    assert at("", DecisionError("x", param="")).param is None


def test_strict_schema_from_the_openai_sdk():
    openai = pytest.importorskip("openai")
    from openai.lib._pydantic import to_strict_json_schema

    strict = read_schema(to_strict_json_schema(Ticket))
    plain = read_schema(Ticket.model_json_schema())
    assert strict.questions == plain.questions
    assert [item.path for item in strict.fields] == [item.path for item in plain.fields]
    tool = openai.pydantic_function_tool(Ticket)["function"]["parameters"]
    assert read_schema(tool).questions == plain.questions


def test_a_single_schema_in_anyof_or_oneof():
    """pydantic-ai puts a reference with a description beside it in a one-schema
    anyOf (strict mode allows no keys next to $ref)."""
    schema = {
        **obj(
            mood={"description": "How they feel", "anyOf": [{"$ref": "#/$defs/Mood"}]},
            size={"oneOf": [{"type": "integer", "minimum": 1, "maximum": 2}]},
        ),
        "$defs": {"Mood": {"enum": ["calm", "angry"], "title": "Mood", "type": "string"}},
    }
    read = read_schema(schema)
    assert read.questions["mood"] == Choice(
        instructions="How they feel", criteria={"calm": None, "angry": None}
    )
    assert read.questions["size"] == Score(criteria=["1", "2"])
    error = refused(obj(n={"anyOf": [{"type": "string"}]}))
    assert (error.param, error.message.startswith("free text")) == ("properties.n", True)


def test_boolean_consts_with_descriptions_are_noul_criteria():
    schema = obj(
        offensive={
            "oneOf": [
                {"const": True, "description": "It insults or threatens"},
                {"const": False, "description": "It does not"},
            ]
        },
        half={"anyOf": [{"const": False, "description": "No"}, {"const": True}]},
    )
    read = read_schema(schema)
    assert read.questions["offensive"] == Noul(
        criteria={"true": "It insults or threatens", "false": "It does not"}
    )
    assert read.questions["half"] == Noul(criteria={"false": "No"})
    assert read.find("offensive").options == {"true": True, "false": False}
