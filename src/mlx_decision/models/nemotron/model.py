"""The Nemotron 3.5 Decision backend: Ministral 3 with an answer-code readout.

A letter-readout family (``models.letter``) on another backbone. A
question's prompt is the state part, then the question's (``prompt``), and
the answer is the LM head's logits of the options' codes at the last token.
Two readings, the release's attention layouts: ``accuracy`` (the default)
runs each question as one sequence with the state, every token seeing every
other; ``throughput`` runs the state part once per request, seeing no
question, and every question continues from its cache
(``models.letter_once``). Only the codes' rows of the LM head are read, in float32;
the rest of it stays on disk. Control tokens spelled out in a request are
encoded as plain text (``quoting``), so no request can end its turn. A
question without instructions is asked by its id.
"""

from dataclasses import replace
from pathlib import Path

import mlx.core as mx

from ...backbones.ministral3.load import load_text_model
from ...backend import Capabilities
from ...errors import DecisionError
from ...tokenizer_file import read_tokenizer
from ...types import Request
from .. import letter
from ..letter import Encoded, LetterBackend, Preset
from ..letter_once import Split, StateOnceBackend
from ..qwen import load_fit_adapters, precision
from ..stored_rows import HEAD, kept_rows, read_rows, single_token_ids, tensor_file
from .config import (
    INPUT_TOKEN_LIMIT,
    READOUT_ID,
    STATE_END_ID,
    TEMPLATE_FILE,
    check_template,
    read_codes,
)
from .prompt import (
    ANSWER,
    READOUT,
    STATE_END,
    STATE_START,
    as_json,
    asked,
    check_options,
    options,
    question_part,
    render,
    state_part,
)
from .quoting import Quoting

# As NVIDIA's own serving examples; the release allows INPUT_TOKEN_LIMIT.
MAX_INPUT_TOKENS = 32768
REQUIRED_FILES = ("config.json", "decision.json", TEMPLATE_FILE, "tokenizer.json")
# The readings, with the release's names as aliases.
READINGS = {
    "accuracy": "accuracy",
    "throughput": "throughput",
    "state-sees-own-question": "accuracy",
    "state-sees-no-questions": "throughput",
}
DEFAULT_READING = "accuracy"
PRESET = Preset(
    render=render,
    options=options,
    describe=as_json,
    max_input_tokens=MAX_INPUT_TOKENS,
    input_token_limit=INPUT_TOKEN_LIMIT,
    images=False,
)


def reading_of(value: str) -> str:
    """``"accuracy"`` or ``"throughput"`` for a reading's name or the release's alias."""
    reading = READINGS.get(str(value).strip().lower().replace("_", "-"))
    if reading is None:
        raise ValueError(f"reading must be 'accuracy' or 'throughput', not {value!r}")
    return reading


class NemotronBackend(LetterBackend):
    """The ``accuracy`` reading: each question is one sequence with the state."""

    reading = "accuracy"

    def __init__(
        self,
        name,
        backbone,
        rows: mx.array,
        tokenizer,
        codes: list[str],
        max_input_tokens: int | None = None,
        path: Path | None = None,
    ):
        """``rows`` are the answer codes' LM-head rows (float32, ``[codes, width]``)."""
        super().__init__(
            name, backbone, rows, tokenizer, codes, 1.0, PRESET, max_input_tokens, path
        )
        self.quoting = Quoting(tokenizer)
        self.capabilities = replace(self.capabilities, reading=self.reading)

    def state_ids(self, state) -> list[int]:
        """The tokens every question's sequence starts with, the state's end included."""
        return [*self.quoting.encode(STATE_START, state_part(state), ""), STATE_END_ID]

    def question_ids(self, question) -> list[int]:
        """A question's tokens after the state."""
        return self.quoting.encode("", question_part(question, self.codes), ANSWER)

    def split(self, request: Request) -> Split:
        """The state part and every question's; refuses the request if a question
        with the state is over the limit."""
        for question_id, question in request.questions.items():
            check_options(question, f"questions.{question_id}")
        limit = self.capabilities.max_input_tokens
        state = self.state_ids(request.state)
        blocks = []
        for question_id, question in request.questions.items():
            ids = self.question_ids(asked(question_id, question))
            if len(state) + len(ids) > limit:
                raise DecisionError(
                    f"the question with its state needs {len(state) + len(ids)} tokens; "
                    f"the limit is {limit} and input is not cut",
                    param=f"questions.{question_id}",
                )
            blocks.append(Encoded(question_id, options(question)[0], ids))
        return Split(state, blocks)

    def encode(self, request: Request, image_tokens: list[int] = ()) -> list[Encoded]:
        """Every question's sequence, the state part included."""
        split = self.split(request)
        return [replace(block, input_ids=split.state + block.input_ids) for block in split.blocks]


class ThroughputBackend(StateOnceBackend, NemotronBackend):
    """The ``throughput`` reading: the state part once, the questions after it."""

    reading = "throughput"

    def encode(self, request: Request, image_tokens: list[int] = ()) -> Split:
        return self.split(request)


def head_rows(path: Path, ids: list[int]) -> mx.array:
    """The answer codes' LM-head rows (float32): a converted copy's, or read
    from the release's LM head."""
    rows = kept_rows(path, ids)
    if rows is not None:
        return rows
    head = tensor_file(path, HEAD)
    if head is None:
        raise ValueError(f"{path}: the weights have no {HEAD}")
    return read_rows(head, HEAD, ids)


def capabilities(path: Path, options: dict) -> Capabilities:
    """What ``load(path, **options)`` gives the backend, from the folder's config files."""
    limit = options.get("max_input_tokens")
    letter._check_input_limit(PRESET, limit)
    reading = reading_of(options.get("reading") or DEFAULT_READING)
    return replace(letter._capabilities(PRESET, read_codes(path), limit, False, 0), reading=reading)


def load(
    path: Path,
    max_input_tokens: int | None = None,
    reading: str | None = None,
    fit_weights: Path | None = None,
) -> NemotronBackend:
    """Load Nemotron 3.5 Decision from a release folder or a converted copy.

    ``max_input_tokens`` sets the limit per question (the state and that
    question's tokens): 32,768 by default, up to 131,072; longer input is
    refused, never cut. ``reading`` is ``"accuracy"`` (the default: each
    question's prompt read whole, the state seeing the question) or
    ``"throughput"`` (the state read once per request, without seeing the
    questions, and each question after it). ``fit_weights`` is a LoRA fit's
    ``fit.safetensors``: its adapters are fused into the backbone (applied
    unfused on a quantized copy).
    """
    letter._check_input_limit(PRESET, max_input_tokens)
    reading = reading_of(reading or DEFAULT_READING)
    # Checked before the backbone, which takes a while to load.
    for name in REQUIRED_FILES:
        if not (path / name).exists():
            raise FileNotFoundError(f"{path}: {name} is missing")
    codes = read_codes(path)
    check_template(path)
    if not any(path.glob("model*.safetensors")):
        raise FileNotFoundError(f"{path}: no model*.safetensors weights")
    tokenizer = read_tokenizer(path / "tokenizer.json")
    for token, expected in ((READOUT, READOUT_ID), (STATE_END, STATE_END_ID)):
        if tokenizer.token_to_id(token) != expected:
            raise ValueError(f"{path}: the tokenizer's {token} is not token {expected}")
    ids = single_token_ids(tokenizer, codes)
    rows = head_rows(path, ids)
    backbone = load_text_model(path)
    if rows.shape[1] != backbone.language_model.args.hidden_size:
        raise ValueError(f"{path}: the LM head does not match the backbone's width")
    mx.eval(rows)
    if fit_weights is not None:
        load_fit_adapters(backbone, fit_weights)
    kind = ThroughputBackend if reading == "throughput" else NemotronBackend
    backend = kind(path.resolve().name, backbone, rows, tokenizer, codes, max_input_tokens, path)
    backend.precision = precision(path, backbone)
    return backend
