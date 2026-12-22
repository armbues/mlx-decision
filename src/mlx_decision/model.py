"""The public entry points: ``load`` a model and ask it to ``decide``."""

import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, TypeVar, overload

from pydantic import BaseModel, ValidationError

from .answers import build_answer
from .backend import Backend, Capabilities
from .errors import DecisionError, require_metal
from .hub import is_repo_id, resolve_model_path
from .memory import check_fits
from .registry import load_backend
from .state_images import lift_images
from .types import Choice, Request, Result, Score, Usage, parse_request

Typed = TypeVar("Typed", bound=BaseModel)


class DecisionModel:
    """A loaded decision model; ``load()`` returns one.

    ``decide`` and ``decide_request`` answer questions; ``check`` validates a
    request without answering it. Not thread-safe: answer from one thread.
    """

    def __init__(self, backend: Backend):
        self.backend = backend

    @property
    def name(self) -> str:
        return self.backend.name

    def info(self) -> dict[str, Any]:
        """What the model is and what requests it takes, as plain JSON values."""
        caps = self.backend.capabilities
        return {
            "name": self.name,
            "family": getattr(self.backend, "family", None),
            "precision": getattr(self.backend, "precision", None),
            # Nemotron: "accuracy" or "throughput"; H2O-Lightning: "two-way" or
            # "one-way"; None elsewhere.
            "reading": getattr(self.backend, "reading", None),
            "max_input_tokens": caps.max_input_tokens,
            "truncates_input": caps.truncates_input,
            "question_types": sorted(caps.question_types),
            "max_choice_options": caps.max_choice_options,
            "max_score_levels": caps.max_score_levels,
            "question_tokens": caps.question_tokens,
            "requires_instructions": caps.requires_instructions,
            "supports_images": caps.supports_images,
            # A fitted model: its base and fit.
            **(self.backend.fitted_info() if hasattr(self.backend, "fitted_info") else {}),
        }

    @overload
    def decide(
        self, state: Any, questions: Mapping[str, Any], *, images: Sequence[Any] | None = None
    ) -> Result: ...

    @overload
    def decide(
        self,
        state: Any,
        questions: type[Typed],
        *,
        images: Sequence[Any] | None = None,
        with_result: Literal[False] = False,
    ) -> Typed: ...

    @overload
    def decide(
        self,
        state: Any,
        questions: type[Typed],
        *,
        images: Sequence[Any] | None = None,
        with_result: Literal[True],
    ) -> tuple[Typed, Result]: ...

    def decide(self, state, questions, *, images=None, with_result=False):
        """Answer ``questions`` (dicts or ``Choice``/``Score``/``Noul``) about ``state``.

        ``questions`` may also be a pydantic class whose fields a decision
        model can fill (``Literal`` and ``Enum`` choices, ``bool``, ``int`` with
        ``ge`` and ``le``, nested classes; descriptions as instructions, the
        class docstring before each): the answer is an instance of it, and
        with ``with_result=True`` the pair of it and the ``Result``.

        ``images`` may hold file paths, image bytes, PIL images or data URLs
        (``data:image/png;base64,...``).
        """
        if isinstance(questions, type) and issubclass(questions, BaseModel):
            return self._decide_class(state, questions, images, with_result)
        if with_result:
            raise TypeError("with_result is for questions given as a pydantic class")
        if not isinstance(questions, Mapping):
            raise DecisionError(
                "questions is an object from question id to question", param="questions"
            )
        request = {"state": state, "questions": dict(questions)}
        if images:
            request["images"] = list(images)
        return self.decide_request(request)

    def _decide_class(
        self, state: Any, cls: type[BaseModel], images: Sequence[Any] | None, with_result: bool
    ) -> Any:
        from .schema import read_schema

        try:
            schema = cls.model_json_schema()
        except Exception as error:  # pydantic's own: a type without a JSON schema
            raise DecisionError(f"{cls.__name__} has no JSON schema: {error}") from None
        try:
            read = read_schema(schema, self.backend.capabilities)
        except DecisionError as error:
            raise _for_class(cls, error, _field_name(error.param)) from None
        request = {"state": state, "questions": read.body_questions()}
        if images:
            request["images"] = list(images)
        try:
            result = self.decide_request(request)
        except DecisionError as error:
            item = read.field_for(error.param)
            if item is None:
                raise
            raise _for_class(cls, error, item.key) from None
        try:
            instance = cls.model_validate(read.build(result.answers))
        except ValidationError as error:
            first = error.errors()[0]
            raise DecisionError(
                f"the answers do not validate as {cls.__name__}: {first['msg']}",
                param=".".join(str(part) for part in first["loc"]) or None,
            ) from None
        return (instance, result) if with_result else instance

    def decide_request(self, request: Request | Mapping[str, Any]) -> Result:
        """Answer a whole request body in the wire format."""
        request, lifted = self._checked(request)
        try:
            output = self.backend.score(request)
        except DecisionError as error:
            raise _in_state(error, lifted) from None
        for question_id, probabilities in output.probabilities.items():
            if not all(math.isfinite(p) for p in probabilities.values()):
                raise RuntimeError(f"{self.name} gave non-finite probabilities for {question_id!r}")
        answers = {
            question_id: build_answer(question, output.probabilities[question_id])
            for question_id, question in request.questions.items()
        }
        return Result(
            model=self.backend.name,
            answers=answers,
            usage=Usage(input_tokens=output.input_tokens),
            truncated=output.truncated,
        )

    def check(self, request: Request | Mapping[str, Any]) -> Request:
        """Validate a request for this model without answering it.

        Raises ``DecisionError`` for an invalid body and for what the model
        does not support (question types, limits, media).
        """
        return self._checked(request)[0]

    def _checked(self, request: Request | Mapping[str, Any]) -> tuple[Request, dict[int, str]]:
        return _checked(request, self.backend.capabilities, self.backend.name)


def check_request(
    request: Request | Mapping[str, Any],
    capabilities: Capabilities,
    name: str,
    open_images: bool = False,
    allow_paths: bool = False,
) -> Request:
    """Validate a request for a model with ``capabilities``, named ``name`` in the
    errors, without the model loaded: what ``DecisionModel.check`` does.

    Raises ``DecisionError`` for an invalid body and for what the model does
    not support (question types, limits, media). Limits that need the
    tokenizer (input length) are checked only when the model answers. With
    ``open_images``, each image is also opened (its header read, not
    decoded), as the models do before answering, so an unreadable or
    oversized image is refused here too; files are not read (with
    ``allow_paths``, image paths are read and opened as well: for requests
    the caller built, never for what a client sent).
    """
    checked, lifted = _checked(request, capabilities, name)
    if open_images:
        from .images import open_image

        for index, image in enumerate(checked.images or ()):
            try:
                open_image(image, index, allow_paths=allow_paths)
            except DecisionError as error:
                raise _in_state(error, lifted) from None
    return checked


def check_supported(request: Request, capabilities: Capabilities, name: str) -> None:
    """Raise ``DecisionError`` for what a parsed request asks that a model with
    ``capabilities`` does not support: media, question types, instructions,
    option counts."""
    if request.videos:
        raise DecisionError(
            "videos are not supported yet", param="videos", code="unsupported_media"
        )
    if request.images and not capabilities.supports_images:
        raise DecisionError(
            f"{name} does not support images",
            param="images",
            code="unsupported_media",
        )
    limit = capabilities.max_images
    if limit is not None and request.images and len(request.images) > limit:
        raise DecisionError(
            f"{len(request.images)} images; this model reads at most {limit} per request",
            param="images",
        )
    for question_id, question in request.questions.items():
        where = f"questions.{question_id}"
        if question.type not in capabilities.question_types:
            raise DecisionError(
                f"{name} does not support {question.type} questions",
                param=f"{where}.type",
            )
        if capabilities.requires_instructions and question.instructions in (None, ""):
            raise DecisionError("instructions are required", param=f"{where}.instructions")
        if (
            isinstance(question, Choice)
            and capabilities.max_choice_options is not None
            and len(question.criteria) > capabilities.max_choice_options
        ):
            raise DecisionError(
                f"a choice can have at most {capabilities.max_choice_options} options",
                param=f"{where}.criteria",
            )
        if (
            isinstance(question, Score)
            and capabilities.max_score_levels is not None
            and len(question.criteria) > capabilities.max_score_levels
        ):
            raise DecisionError(
                f"a score can have at most {capabilities.max_score_levels} levels",
                param=f"{where}.criteria",
            )


def _checked(
    request: Request | Mapping[str, Any], capabilities: Capabilities, name: str
) -> tuple[Request, dict[int, str]]:
    """The request validated, with the images in its state lifted out (for a
    model that reads images), and where each lifted image was by its index."""
    request = parse_request(request)
    lifted = {}
    if capabilities.supports_images:
        request, lifted = _lift_state_images(request)
    check_supported(request, capabilities, name)
    return request, lifted


def load(model: str | Path, *, check_memory: bool = True, **options) -> DecisionModel:
    """Load a decision model from a local folder or a Hugging Face repo id.

    ``options`` go to the model family's loader. For Clef: ``max_input_tokens``
    (default 16,384; longer states are truncated), ``vision=True`` to load the
    vision tower now rather than with the first image request, and
    ``max_image_pixels`` (default 2**21; larger images are shrunk, None keeps
    only the processor's own maximum). For pplx v1.3: ``max_input_tokens``
    (default 32,768 per question, at most 262,144; each question is its own
    sequence with the whole state, a question over the limit is refused),
    ``vision`` and ``max_image_pixels`` (default and maximum the release's
    1,638,400); for pplx v1.2: ``max_input_tokens`` (default 32,768 per
    request, at most 262,144; a longer request is answered in parts of its
    questions, a question that does not fit alone is refused), ``vision``
    and ``max_image_pixels`` as v1.3; for pplx v1.1: ``max_input_tokens`` (default
    and maximum 8,192 per question; longer input is refused). For d3:
    ``max_input_tokens`` (default 32,768 per question, at most 262,144;
    longer input is refused), ``vision`` as for Clef and ``max_image_pixels``
    (default and maximum the release's 1,638,400); d3.1-nano reads a
    request's state once and each question after it. For Base Labs:
    ``max_input_tokens`` (default 16,384 per question, at most 262,144;
    longer input is refused), ``vision`` as for Clef and ``max_image_pixels``
    (default and maximum the releases' 16,777,216). For Nemotron:
    ``max_input_tokens`` (default 32,768 per question with its state, at most
    131,072; longer input is refused) and ``reading`` (``"accuracy"``, the
    default, the state read again with each question; or ``"throughput"``,
    the state read once per request, faster for many questions about one
    long state). For H2O-Lightning:
    ``max_input_tokens`` (default and maximum 40,960 per question; from
    v1.4 a state too long for a question's prompt is cut to the parts most
    relevant to it, v1.2.3 cuts states over 32,000 tokens) and
    ``noul_floor`` (default the release's: less sure yes/no answers are
    reported at it; 0 turns it off; v1.4 ships it off) and, from v1.4,
    ``reading`` (``"two-way"``, the release's default, each question's
    prompt read whole with the full-attention layers both ways; or
    ``"one-way"``, causal with shared prefixes, faster for many questions
    about one long state). H2O-Lightning v2.0 reads up to 131,072 tokens
    per question (states over 126,976 keep their head and tail), with its
    calibration head and re-reads as the release, so an answer depends on
    the request's other questions; ``idk_below`` (v2.0 only, off by
    default; 0.8 is the release's) turns on its "I don't know" rule. For
    d1: ``max_input_tokens`` (default and maximum 32,768 per question;
    states too long for it are cut). For
    Clef, Base Labs, H2O-Lightning and d1: ``prefix_cache_gb`` (memory for recently
    computed states, default 2; 0 turns it off). For Laya and
    Julia: ``max_input_tokens`` (default: the release's own limit, at most
    8,192) and ``dtype`` (``"float32"``, ``"float16"`` or ``"bfloat16"``;
    default float16); for Julia also ``strict_encoding`` (default True, as its release: refuse
    requests that would have to be cut).

    Before reading the weights, ``load`` checks that the model fits in the
    GPU's recommended working set (its weights plus 10%) and raises
    ``ModelTooLargeError`` if not; ``check_memory=False`` skips the check.
    """
    require_metal()
    path = resolve_model_path(model)
    if check_memory:
        check_fits(path, options, name=str(model))
    backend = load_backend(path, **options)
    if is_repo_id(model):
        # Named after the repo, not the cache's snapshot folder.
        backend.name = str(model).rstrip("/").rsplit("/", 1)[-1]
    return DecisionModel(backend)


def _field_name(path: str | None) -> str | None:
    """A schema path's field as a class's dotted field names
    (``properties.customer.properties.tier`` is ``customer.tier``)."""
    parts = (path or "").split(".")
    names = [parts[i + 1] for i in range(len(parts) - 1) if parts[i] == "properties"]
    return ".".join(names) or None


def _for_class(cls: type, error: DecisionError, field: str | None) -> DecisionError:
    return DecisionError(f"{cls.__name__}: {error.message}", param=field, code=error.code)


def _lift_state_images(request: Request) -> tuple[Request, dict[int, str]]:
    """Images in the state replaced by ``[image N]`` and added after ``images``."""
    first = len(request.images or [])
    state, found = lift_images(request.state, first)
    if not found:
        return request, {}
    images = [*(request.images or []), *(image for image, _ in found)]
    lifted = {first + index: where for index, (_, where) in enumerate(found)}
    return request.model_copy(update={"state": state, "images": images}), lifted


def _in_state(error: DecisionError, lifted: dict[int, str]) -> DecisionError:
    """An error about a lifted image, naming where it was in the state."""
    match = re.fullmatch(r"images\.(\d+)", error.param or "")
    if match is None or int(match[1]) not in lifted:
        return error
    return DecisionError(error.message, param=lifted[int(match[1])], code=error.code)
