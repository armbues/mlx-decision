"""The joint backends of pplx-decider v1.2 and v1.3.

The letter-readout backend with a request format that reads each answer at
a marker token, full attention non-causal over the whole sequence.

v1.2 (``JointBackend``): a request's state and questions share one
sequence (``joint.render``), each question's answer read at its marker. A
request over the input limit is answered in chunks (its questions halved
until each part fits, every part with the whole state and images); a
question that does not fit alone is refused.

v1.3 (``ChunkedBackend``): one sequence per question, the request's
context (state and images) followed by that question's chunk
(``chunked``); the context is tokenized once and the images' vision
features computed once per request. A question over the limit is refused.

Nothing is cut.
"""

from dataclasses import dataclass

import mlx.core as mx

from ...backend import BackendOutput
from ...errors import DecisionError
from ...types import Request
from ..letter import LetterBackend
from ..readout import Features, Readout, pick, read_out
from .chunked import CONTEXT_END, SEPARATOR, context_text, question_text
from .joint import MARKER, TooLong, plan, render
from .prompt import options


@dataclass
class Chunk:
    """One sequence: some of a request's questions, in request order."""

    question_ids: list[str]
    option_ids: list[list[str]]
    input_ids: list[int]
    markers: list[int]


def too_long(error: TooLong) -> DecisionError:
    return DecisionError(
        f"the question with its state needs {error.tokens} tokens; "
        f"the limit is {error.limit} and input is not cut",
        param=f"questions.{error.question_id}",
    )


class JointBackend(LetterBackend):
    def __init__(self, *args, escapes: list[str], **kwargs):
        """``escapes``: the tokens user text may not contain as they are."""
        super().__init__(*args, **kwargs)
        self.escapes = escapes
        self.marker = self.tokenizer.token_to_id(MARKER)

    def encode(self, request: Request, image_tokens: list[int] = ()) -> list[Chunk]:
        """The request's chunks (one unless it is over the limit), all encoded
        before any pass; refuses the request if a question does not fit alone.

        ``image_tokens`` holds each image's token count: its placeholder in
        the prompt becomes that many image pad tokens, as the processor does.
        """
        questions = request.questions

        def encode(ids: list[str]) -> Chunk:
            text = render(
                request.state,
                [questions[q] for q in ids],
                self.codes,
                self.escapes,
                len(image_tokens),
            )
            tokens = self.tokenizer.encode(text, add_special_tokens=False).ids
            if image_tokens:
                tokens = self._expand_images(tokens, image_tokens, request.state, "state")
            markers = [i for i, token in enumerate(tokens) if token == self.marker]
            if len(markers) != len(ids):
                raise ValueError("the readout markers do not match the questions")
            return Chunk(ids, [options(questions[q])[0] for q in ids], tokens, markers)

        self.check_options(request)
        limit = self.capabilities.max_input_tokens
        try:
            parts = plan(list(questions), encode, lambda chunk: len(chunk.input_ids), limit)
        except TooLong as error:
            raise too_long(error) from None
        return [chunk for _, chunk in parts]

    def check_options(self, request: Request) -> None:
        """Refuses a question with more options than the model has answer codes."""
        for question_id, question in request.questions.items():
            if len(options(question)[0]) > len(self.codes):
                raise DecisionError(
                    f"this model answers questions with at most {len(self.codes)} options",
                    param=f"questions.{question_id}.criteria",
                )

    def passes(self, request: Request) -> tuple[list[Chunk], list[mx.array]]:
        """Every chunk's encoding and its hidden states at the markers ([questions, hidden])."""
        chunks, images, features = self.prepared(request)
        hidden = []
        for chunk in chunks:
            states = self.hidden_states(chunk.input_ids, images, features)
            at_markers = states[mx.array(chunk.markers)].astype(mx.float32)
            mx.eval(at_markers)
            hidden.append(at_markers)
        return chunks, hidden

    # LoRA training (``backend.Adaptable``): one pass per chunk, every question
    # of a chunk read at its marker in that pass.

    def sequence_questions(self, sequence: Chunk) -> list[tuple[str, list[str]]]:
        return list(zip(sequence.question_ids, sequence.option_ids, strict=True))

    def answer_slots(self, input_ids: list[int]) -> list[int]:
        """The markers' positions, one per question."""
        return [i for i, token in enumerate(input_ids) if token == self.marker]

    def _questions(self, request: Request):
        """(question id, option ids, hidden state) of every question, in request order."""
        chunks, hidden = self.passes(request)
        found = {}
        for chunk, states in zip(chunks, hidden, strict=True):
            for row, (question_id, option_ids) in enumerate(
                zip(chunk.question_ids, chunk.option_ids, strict=True)
            ):
                found[question_id] = (option_ids, states[row])
        tokens = sum(len(chunk.input_ids) for chunk in chunks)
        return [(q, *found[q]) for q in request.questions], tokens

    def features(self, request: Request) -> dict[str, Features]:
        """What each question's readout reads, before the readout."""
        questions, _ = self._questions(request)
        return {q: self.question_features(option_ids, state) for q, option_ids, state in questions}

    def score(
        self,
        request: Request,
        readouts: dict[str, Readout] | None = None,
        finish: bool = True,
    ) -> BackendOutput:
        """``readouts`` replace the readout rows of the questions (by id) with the
        same options; ``finish`` has no step to leave out here."""
        questions, tokens = self._questions(request)
        probabilities = {}
        for question_id, option_ids, state in questions:
            features = self.question_features(option_ids, state)
            values = read_out(features, pick(readouts, question_id, option_ids))
            probabilities[question_id] = dict(zip(option_ids, values, strict=True))
        return BackendOutput(probabilities=probabilities, input_tokens=tokens)


class ChunkedBackend(JointBackend):
    """v1.3: one sequence per question, the context then the question's chunk."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.separator = self.tokenizer.token_to_id(SEPARATOR)

    def encode(self, request: Request, image_tokens: list[int] = ()) -> list[Chunk]:
        """One chunk per question, in request order, all encoded before any
        pass; refuses the request if a question is over the limit.

        ``image_tokens`` holds each image's token count: its placeholder in
        the context becomes that many image pad tokens, as the processor does.
        """
        self.check_options(request)
        text = context_text(request.state, self.escapes, len(image_tokens))
        if CONTEXT_END in text:
            raise DecisionError(
                "the state contains the text that marks where the context ends "
                f"({CONTEXT_END!r}), which this model refuses",
                param="state",
            )
        context = self.tokenizer.encode(text, add_special_tokens=False).ids
        if image_tokens:
            context = self._expand_images(context, image_tokens, request.state, "state")
        context.append(self.separator)
        limit = self.capabilities.max_input_tokens
        chunks = []
        for question_id, question in request.questions.items():
            chunk = self.tokenizer.encode(
                question_text(question, self.codes, self.escapes), add_special_tokens=False
            ).ids
            ids = context + chunk + [self.marker]
            if ids.count(self.marker) != 1 or ids.count(self.separator) != 1:
                raise ValueError("the readout marker or separator does not match the question")
            if len(ids) > limit:
                raise too_long(TooLong(question_id, len(ids), limit))
            chunks.append(Chunk([question_id], [options(question)[0]], ids, [len(ids) - 1]))
        return chunks
