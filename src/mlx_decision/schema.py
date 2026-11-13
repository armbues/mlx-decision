"""Questions from a JSON Schema object, and the answers put back in its shape.

The OpenAI-compatible endpoint (and ``decide`` with a pydantic class) asks
for structured output by schema. A decision model answers a schema whose
every field takes one of a few known values:

- a string ``enum``, or ``oneOf`` / ``anyOf`` of string ``const``\\ s: a choice
  (a ``const``'s ``description`` is the option's criteria);
- a boolean (or ``oneOf`` / ``anyOf`` of the ``const``\\ s true and false,
  their descriptions the criteria): a noul;
- an integer with ``minimum`` and ``maximum`` (exclusive bounds taken in), an
  integer ``enum`` of consecutive values, or ``oneOf`` / ``anyOf`` of
  consecutive integer ``const``\\ s: a score whose levels are those values in
  order (a ``const``'s ``description`` is the level's criteria);
- a single ``const`` (one possible value): filled, not asked;
- an object of such properties: flattened, its fields keyed by their dotted
  paths, the answers put back in the nested shape.

A field's ``description`` (else its ``title``) is the question's
instructions. ``$ref`` into the schema (``$defs``, ``definitions``) is
followed. Anything else is refused before any model work with a
``DecisionError`` whose ``param`` is the field's path in the schema
(``properties.customer.properties.tier``; ``""`` for the schema itself), for
the caller to put behind its own path with ``at``.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal
from urllib.parse import unquote

from .backend import Capabilities
from .errors import DecisionError
from .types import MAX_DEPTH, Answer, Choice, ChoiceAnswer, Noul, NoulAnswer, Question, Score

# The most levels an integer range becomes when the model sets no limit of its
# own: a range is written out level by level, so an unbounded one could not be.
MAX_RANGE_LEVELS = 1000

KINDS = {"noul": "yes/no (boolean)", "choice": "choice", "score": "score"}


@dataclass(frozen=True)
class SchemaField:
    """One property of the schema: a question, or a value filled without asking.

    ``key`` is the question id (dotted for a nested property), ``names`` the
    property names from the top, ``path`` where the field is in the schema.
    ``options`` maps each option id of the question (``"true"`` /
    ``"false"``, the choice's options, the score's ``"0"``, ``"1"``, ...) to
    the JSON value it stands for; empty for a filled field, whose ``value``
    is the one it always has.
    """

    key: str
    names: tuple[str, ...]
    path: str
    kind: Literal["noul", "choice", "score", "const"]
    options: dict[str, Any] = field(default_factory=dict)
    value: Any = None

    def answer(self, answer: Answer | None = None) -> Any:
        """The JSON value of the top answer (or the filled value)."""
        if self.kind == "const":
            return self.value
        if answer is None:
            raise ValueError(f"no answer for {self.key!r}")
        return self.options[top_option(answer)]


@dataclass(frozen=True)
class SchemaQuestions:
    """What ``read_schema`` makes of a schema.

    ``questions`` maps question ids to questions in property order,
    ``fields`` lists every property (filled ones too) in that order, and
    ``description`` is the schema's top-level description (task text).
    """

    questions: dict[str, Question]
    fields: tuple[SchemaField, ...]
    description: str | None = None

    def find(self, question_id: str) -> SchemaField:
        return next(item for item in self.fields if item.key == question_id)

    def path(self, question_id: str) -> str:
        """Where the question's field is in the schema."""
        return self.find(question_id).path

    def field_for(self, param: str | None) -> SchemaField | None:
        """The field an error about ``questions.<id>...`` (a ``/v1/systemone``
        body's path) is about, or None. Question ids may hold dots, so the
        longest id that fits wins."""
        rest = (param or "").removeprefix("questions.")
        if rest == (param or ""):
            return None
        fits = [item for item in self.fields if rest == item.key or rest.startswith(f"{item.key}.")]
        return max(fits, key=lambda item: len(item.key), default=None)

    def body_questions(self, task_text: str | None = None) -> dict[str, dict[str, Any]]:
        """The questions as a ``/v1/systemone`` body has them, ``task_text`` (and
        then the schema's description) before each one's instructions."""
        task = join_text([task_text, self.description])
        questions = {}
        for question_id, question in self.questions.items():
            body: dict[str, Any] = {"type": question.type}
            instructions = join_text([task, question.instructions])
            if instructions is not None:
                body["instructions"] = instructions
            if question.criteria is not None:
                body["criteria"] = question.criteria
            questions[question_id] = body
        return questions

    def build(self, answers: Mapping[str, Answer]) -> dict[str, Any]:
        """The object the schema describes: each field's top answer, nested as
        in the schema and in its property order."""

        def fill(node: dict[str, Any]) -> dict[str, Any]:
            return {
                name: fill(child)
                if isinstance(child, dict)
                else child.answer(answers.get(child.key))
                for name, child in node.items()
            }

        return fill(self.shape())

    def shape(self) -> dict[str, Any]:
        """The fields nested as in the schema: property names to a field or to
        the nested object's own such mapping, in property order."""
        shape: dict[str, Any] = {}
        for item in self.fields:
            target = shape
            for name in item.names[:-1]:
                target = target.setdefault(name, {})
            target[item.names[-1]] = item
        return shape


def join_text(texts: Sequence[str | None]) -> str | None:
    """The texts that are not empty, joined by blank lines (None for none)."""
    return "\n\n".join(text for text in texts if text) or None


def top_option(answer: Answer) -> str:
    """The option id of an answer's most likely option.

    A noul is ``"true"`` from 0.5 up; a score's top is its most likely level
    (not the expected level its ``score`` holds), the lower one on a tie.
    """
    if isinstance(answer, NoulAnswer):
        return "true" if answer.noul >= 0.5 else "false"
    if isinstance(answer, ChoiceAnswer):
        return answer.choice
    probabilities = answer.probabilities
    return max(probabilities, key=probabilities.__getitem__)


def at(prefix: str, error: DecisionError) -> DecisionError:
    """``error`` with its schema path put behind ``prefix`` (the caller's path
    to the schema, such as ``response_format.json_schema.schema``)."""
    param = f"{prefix}.{error.param}" if error.param else prefix
    return DecisionError(error.message, param=param or None, code=error.code)


def read_schema(schema: Any, capabilities: Capabilities | None = None) -> SchemaQuestions:
    """Questions for a JSON Schema object, or a ``DecisionError`` naming the
    first field a decision model cannot answer.

    With ``capabilities``, the question types and the option and level limits
    of the model are checked too.
    """
    return _Reader(schema, capabilities or Capabilities()).read()


class _Reader:
    def __init__(self, schema: Any, capabilities: Capabilities):
        self.root = schema
        self.capabilities = capabilities
        self.questions: dict[str, Question] = {}
        self.fields: list[SchemaField] = []

    def read(self) -> SchemaQuestions:
        # "#" is the schema itself, so a reference to it is a cycle.
        node, refs = self.resolve(self.root, "", ("#",))
        if not isinstance(node, Mapping):
            raise DecisionError("the schema must be a JSON object", param="")
        if node.get("type", "object") != "object" or not ("properties" in node or "type" in node):
            raise DecisionError(
                "the schema's top level must be an object with properties", param=""
            )
        self.object(node, "", (), refs, 1)
        if not self.questions:
            raise DecisionError(
                "the schema has nothing to answer: every property has one fixed value",
                param="",
            )
        return SchemaQuestions(
            questions=self.questions,
            fields=tuple(self.fields),
            description=_text(node, "description", ""),
        )

    # -- references ------------------------------------------------------

    def resolve(self, node: Any, path: str, active: tuple[str, ...]) -> tuple[Any, tuple[str, ...]]:
        """``node`` with ``$ref`` followed (keys next to it override the target's)
        and a one-schema ``allOf`` merged in, and the references followed so
        far on the way from the top (to refuse a schema that contains itself)."""
        refs = list(active)
        while isinstance(node, Mapping):
            if "$ref" in node:
                ref = node["$ref"]
                if not isinstance(ref, str) or not ref.startswith("#"):
                    raise DecisionError(
                        "only references into the schema itself (#/$defs/...) are read",
                        param=_join(path, "$ref"),
                    )
                if ref in refs:
                    raise DecisionError(
                        f"the schema contains itself through {ref} (a recursive "
                        "schema has no end to answer)",
                        param=path,
                    )
                refs.append(ref)
                target = self.pointer(ref, path)
                if isinstance(target, bool) or not isinstance(target, Mapping):
                    node = target
                    break
                node = {**target, **{k: v for k, v in node.items() if k != "$ref"}}
                continue
            if "allOf" in node:
                parts = node["allOf"]
                if not isinstance(parts, list) or len(parts) != 1:
                    raise DecisionError(
                        "allOf is read only with a single schema", param=_join(path, "allOf")
                    )
                if not isinstance(parts[0], Mapping):
                    raise DecisionError("not a schema object", param=_join(path, "allOf.0"))
                node = {**parts[0], **{k: v for k, v in node.items() if k != "allOf"}}
                continue
            # One schema in anyOf / oneOf is that schema: pydantic-ai writes a
            # reference with a description beside it so (strict mode allows no
            # keys next to $ref).
            single = next(
                (
                    key
                    for key in ("anyOf", "oneOf")
                    if isinstance(node.get(key), list)
                    and len(node[key]) == 1
                    and isinstance(node[key][0], Mapping)
                    and not ("anyOf" in node and "oneOf" in node)
                ),
                None,
            )
            if single is not None:
                node = {**node[single][0], **{k: v for k, v in node.items() if k != single}}
                continue
            break
        return node, tuple(refs)

    def pointer(self, ref: str, path: str) -> Any:
        """What a reference into the schema (a JSON pointer) points to."""
        if ref in ("#", "#/"):
            return self.root
        # Not a pointer: a "#name" anchor finds nothing.
        target = self.root if ref.startswith("#/") else None
        for part in ref[2:].split("/") if target is not None else ():
            part = unquote(part).replace("~1", "/").replace("~0", "~")
            if isinstance(target, Mapping) and part in target:
                target = target[part]
            elif isinstance(target, list) and part.isdigit() and int(part) < len(target):
                target = target[int(part)]
            else:
                target = None
                break
        if target is None:
            raise DecisionError(f"{ref} points to nothing in the schema", param=_join(path, "$ref"))
        return target

    # -- objects and properties ------------------------------------------

    def object(
        self,
        node: Mapping[str, Any],
        path: str,
        names: tuple[str, ...],
        active: tuple[str, ...],
        depth: int,
    ) -> None:
        if depth > MAX_DEPTH:
            raise DecisionError(f"objects are nested deeper than {MAX_DEPTH} levels", param=path)
        if node.get("patternProperties"):
            raise DecisionError(
                "patternProperties (keys not known in advance) are not answered",
                param=_join(path, "patternProperties"),
            )
        extra = node.get("additionalProperties")
        if extra not in (None, True, False) and extra != {}:
            raise DecisionError(
                "additionalProperties with a schema (keys not known in advance) are not "
                "answered; list the fields in properties",
                param=_join(path, "additionalProperties"),
            )
        properties = node.get("properties")
        if not isinstance(properties, Mapping) or not properties:
            raise DecisionError(
                "an object needs properties to answer (free-form objects are not answered)",
                param=path,
            )
        required = node.get("required", [])
        if not isinstance(required, list):
            raise DecisionError("required must be a list of names", param=_join(path, "required"))
        for name in required:
            if name not in properties:
                raise DecisionError(
                    f"{name!r} is required but has no schema in properties",
                    param=_join(path, "required"),
                )
        for name, schema in properties.items():
            where = _join(path, f"properties.{name}")
            if not isinstance(name, str) or not name.strip():
                raise DecisionError("property names must not be empty", param=where)
            self.property(schema, where, (*names, name), active, depth)

    def property(
        self,
        schema: Any,
        path: str,
        names: tuple[str, ...],
        active: tuple[str, ...],
        depth: int,
    ) -> None:
        node, refs = self.resolve(schema, path, active)
        if isinstance(node, bool) or not isinstance(node, Mapping):
            raise DecisionError(
                "a field that takes any value is not answered"
                if node is True
                else "not a schema object a decision model can answer",
                param=path,
            )
        instructions = _text(node, "description", path) or _text(node, "title", path)

        if "const" in node:
            value = node["const"]
            if "enum" in node and value not in _list(node, "enum", path):
                raise DecisionError("const is not one of enum's values", param=path)
            return self.filled(path, names, value)
        if "enum" in node:
            return self.values(
                path, names, [(value, None) for value in _list(node, "enum", path)], instructions
            )
        branches = [key for key in ("oneOf", "anyOf") if key in node]
        if len(branches) > 1:
            raise DecisionError("a field with both oneOf and anyOf is not read", param=path)
        if branches:
            return self.branches(node, branches[0], path, names, refs, instructions)

        kind = node.get("type")
        if isinstance(kind, list):
            if "null" in kind:
                raise _nullable(path)
            if len(kind) != 1:
                raise DecisionError(
                    f"a field of several types ({', '.join(map(str, kind))}) is not answered",
                    param=_join(path, "type"),
                )
            kind = kind[0]
        if kind is None and "properties" in node:
            kind = "object"
        if kind == "object":
            return self.object(node, path, names, refs, depth + 1)
        if kind == "boolean":
            return self.ask(path, names, Noul(instructions=instructions), _BOOLEAN)
        if kind == "integer":
            return self.integer(node, path, names, instructions)
        if kind == "null":
            return self.filled(path, names, None)
        raise DecisionError(_refusal(kind), param=path)

    def branches(
        self,
        node: Mapping[str, Any],
        key: str,
        path: str,
        names: tuple[str, ...],
        refs: tuple[str, ...],
        instructions: Any,
    ) -> None:
        """``oneOf`` / ``anyOf``: a list of ``const``\\ s, one per option."""
        branches = node[key]
        if not isinstance(branches, list) or not branches:
            raise DecisionError(f"{key} must be a non-empty list", param=_join(path, key))
        resolved = [
            self.resolve(branch, _join(path, f"{key}.{index}"), refs)[0]
            for index, branch in enumerate(branches)
        ]
        if any(isinstance(branch, Mapping) and _is_null(branch) for branch in resolved):
            raise _nullable(path)
        values = []
        for index, branch in enumerate(resolved):
            where = _join(path, f"{key}.{index}")
            if not isinstance(branch, Mapping):
                raise DecisionError("not a schema object", param=where)
            if "const" in branch:
                value = branch["const"]
            elif isinstance(branch.get("enum"), list) and len(branch["enum"]) == 1:
                value = branch["enum"][0]
            else:
                raise DecisionError(
                    f"{key} is answered only as a list of consts (one per option, its "
                    "description the option's criteria)",
                    param=where,
                )
            values.append((value, _text(branch, "description", where)))
        self.values(path, names, values, instructions)

    def values(
        self,
        path: str,
        names: tuple[str, ...],
        values: list[tuple[Any, Any]],
        instructions: Any,
    ) -> None:
        """A field that takes one of ``values`` (value, criteria): a choice of
        strings, a score of consecutive integers, a noul of true and false."""
        seen = [value for value, _ in values]
        if not seen:
            raise DecisionError("enum must list at least one value", param=path)
        if None in seen:
            raise _nullable(path)
        for index, value in enumerate(seen):
            if any(_same(value, other) for other in seen[:index]):
                raise DecisionError(f"{value!r} is listed twice", param=path)
        if len(seen) == 1:
            return self.filled(path, names, seen[0])
        if all(isinstance(value, str) for value in seen):
            self.limit("choice", len(values), path)
            criteria = {value: criteria for value, criteria in values}
            options = {value: value for value in seen}
            return self.ask(
                path, names, Choice(instructions=instructions, criteria=criteria), options
            )
        if all(isinstance(value, int) and not isinstance(value, bool) for value in seen):
            ordered = sorted(values, key=lambda item: item[0])
            low = ordered[0][0]
            if [value for value, _ in ordered] != list(range(low, low + len(ordered))):
                raise DecisionError(
                    "whole numbers are answered as a score only when they are consecutive "
                    f"(these are {', '.join(str(value) for value, _ in ordered)})",
                    param=path,
                )
            return self.score(
                path,
                names,
                instructions,
                [value for value, _ in ordered],
                [str(value) if criteria is None else criteria for value, criteria in ordered],
            )
        if all(isinstance(value, bool) for value in seen):
            # true and false consts with descriptions: the noul's criteria.
            described = {str(value).lower(): text for value, text in values if text is not None}
            question = Noul(instructions=instructions, criteria=described or None)
            return self.ask(path, names, question, _BOOLEAN)
        raise DecisionError(
            "only text values (a choice), consecutive whole numbers (a score) or "
            "true and false are answered, not a mix or other values",
            param=path,
        )

    def integer(
        self, node: Mapping[str, Any], path: str, names: tuple[str, ...], instructions: Any
    ) -> None:
        low = _bound(node, "minimum", "exclusiveMinimum", path, low=True)
        high = _bound(node, "maximum", "exclusiveMaximum", path, low=False)
        if low is None or high is None:
            raise DecisionError(
                "an integer is answered as a score only with a minimum and a maximum "
                "(or an enum of consecutive values)",
                param=path,
            )
        step = node.get("multipleOf", 1)
        if step != 1:
            raise DecisionError(
                "an integer with multipleOf is not answered (its values are not "
                "consecutive); list them in an enum",
                param=_join(path, "multipleOf"),
            )
        if high < low:
            raise DecisionError("no whole number lies between minimum and maximum", param=path)
        if high == low:
            return self.filled(path, names, low)
        self.limit("score", high - low + 1, path)
        levels = list(range(low, high + 1))
        self.score(path, names, instructions, levels, [str(level) for level in levels])

    def score(
        self,
        path: str,
        names: tuple[str, ...],
        instructions: Any,
        levels: list[int],
        criteria: list[Any],
    ) -> None:
        self.limit("score", len(levels), path)
        options = {str(index): level for index, level in enumerate(levels)}
        self.ask(path, names, Score(instructions=instructions, criteria=criteria), options)

    # -- what the model takes ----------------------------------------------

    def limit(self, kind: str, count: int, path: str) -> None:
        capabilities = self.capabilities
        if kind not in capabilities.question_types:
            raise DecisionError(
                f"this model does not answer {KINDS[kind]} questions, which this field would be",
                param=path,
            )
        if kind == "noul":
            return
        if kind == "choice":
            limit, what = capabilities.max_choice_options, "options"
        else:
            limit, what = capabilities.max_score_levels, "levels"
            if limit is None or limit > MAX_RANGE_LEVELS:
                limit = MAX_RANGE_LEVELS
        if limit is not None and count > limit:
            raise DecisionError(
                f"{count:,} {what}; this model takes at most {limit:,} {what} per question",
                param=path,
            )

    def ask(
        self, path: str, names: tuple[str, ...], question: Question, options: dict[str, Any]
    ) -> None:
        if question.type == "noul":
            self.limit("noul", 2, path)
        self.add(SchemaField(".".join(names), names, path, question.type, options))
        self.questions[".".join(names)] = question

    def filled(self, path: str, names: tuple[str, ...], value: Any) -> None:
        self.add(SchemaField(".".join(names), names, path, "const", value=value))

    def add(self, item: SchemaField) -> None:
        if any(other.key == item.key for other in self.fields):
            raise DecisionError(
                f"two fields would both be keyed {item.key!r} (a property name with a "
                "dot and a nested property)",
                param=item.path,
            )
        self.fields.append(item)


_BOOLEAN = {"true": True, "false": False}


def _join(path: str, key: str) -> str:
    return f"{path}.{key}" if path else key


def _text(node: Mapping[str, Any], key: str, path: str) -> str | None:
    value = node.get(key)
    if value is not None and not isinstance(value, str):
        raise DecisionError(f"{key} must be text", param=_join(path, key))
    return value or None


def _list(node: Mapping[str, Any], key: str, path: str) -> Sequence[Any]:
    value = node[key]
    if not isinstance(value, list):
        raise DecisionError(f"{key} must be a list", param=_join(path, key))
    return value


def _same(a: Any, b: Any) -> bool:
    """JSON equality: ``True`` and ``1`` are different values."""
    return a == b and isinstance(a, bool) == isinstance(b, bool)


def _is_null(node: Mapping[str, Any]) -> bool:
    kind = node.get("type")
    return (
        kind == "null" or ("const" in node and node["const"] is None) or node.get("enum") == [None]
    )


def _nullable(path: str) -> DecisionError:
    return DecisionError(
        "nullable fields are not answered (a decision model always picks a value); "
        "drop null from the field's types",
        param=path,
    )


def _refusal(kind: Any) -> str:
    if kind == "string":
        return "free text is not answered; give the field an enum of its values"
    if kind == "number":
        return "numbers are not answered; use an integer with a minimum and a maximum (a score)"
    if kind == "array":
        return "lists are not answered; ask one yes/no field per item instead"
    if kind is None:
        return "a field without a type takes any value and is not answered"
    return f"fields of type {kind!r} are not answered"


def _bound(
    node: Mapping[str, Any], inclusive: str, exclusive: str, path: str, low: bool
) -> int | None:
    """The lowest (or highest) whole number the field takes, or None."""
    bounds = []
    for key in (inclusive, exclusive):
        value = node.get(key)
        if value is None or isinstance(value, bool):
            continue
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            raise DecisionError(f"{key} must be a number", param=_join(path, key))
        if key == exclusive:
            bounds.append(math.floor(value) + 1 if low else math.ceil(value) - 1)
        else:
            bounds.append(math.ceil(value) if low else math.floor(value))
    # Draft 4 spells an exclusive bound as a flag next to the bound.
    if node.get(exclusive) is True and node.get(inclusive) is not None:
        value = node[inclusive]
        bounds = [math.floor(value) + 1 if low else math.ceil(value) - 1]
    if not bounds:
        return None
    return max(bounds) if low else min(bounds)
