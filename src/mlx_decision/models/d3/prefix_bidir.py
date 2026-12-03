# Copyright 2026 vLLM Semantic Router Team (the d3 authors).
#
# Ported from d3.1-nano (https://huggingface.co/vllm-sr/d3.1-nano, revision
# 2235850e24a41221d669e87578e87f845dd3388b), files d3_format.py
# (STATE_MARK, QUESTION_MARK, state_end_char, state_token_count) and
# d3_runtime.py (D3.state_block, D3._run_state_once: the state block once,
# the question blocks on it), under the Apache License 2.0. See
# LICENSES/d3-Apache-2.0.txt.
#
# Modified for mlx-decision: the pass runs on the Qwen3.5 backbone's cache
# continuation (``models.state_once``, shared with Base Labs); errors name
# the offending field.
"""d3's ``prefix_bidir`` attention mode (d3.1-nano): the state read once.

The prompt is d3's, one per question. Its state block is every token up
to the end of the state text (a token straddling that end, such as the
state's last punctuation merged with the ``\\n\\n`` before the question,
belongs to the question); the images sit inside it. The full-attention
layers let the state block see itself both ways and never a question, and
let each question's block see the state and itself both ways; the Gated
DeltaNet layers run causal. So the state block runs once per request and
every question's block continues from its cache.
"""

from dataclasses import dataclass

import mlx.core as mx

from ...backend import BackendOutput, TrainingPass
from ...errors import DecisionError
from ...types import Request
from ..letter import Encoded, LetterBackend
from ..qwen import place_images
from ..readout import Readout, pick, read_out
from ..state_once import (
    continued,
    first_block_hidden,
    later_positions,
    question_batches,
    state_cache,
)
from .prompt import EMPTY_STATE, describe

STATE_MARK = "State:\n"
QUESTION_MARK = "\n\nQuestion:\n"
# Tokens one batch of question blocks holds at most: its rows times the state
# block and the longest block (the state's cache is repeated per row).
BATCH_TOKENS = 32768


def state_end(text: str, state: object) -> int:
    """Where the state text ends in a rendered prompt (a character offset)."""
    body = describe(state) if state not in (None, "") else EMPTY_STATE
    start = text.find(STATE_MARK + body + QUESTION_MARK)
    if start < 0:
        raise ValueError("the prompt has no state followed by its question")
    return start + len(STATE_MARK) + len(body)


def state_tokens(offsets: list[tuple[int, int]], end: int) -> int:
    """The leading tokens whose characters all lie before ``end``."""
    count = 0
    for _, stop in offsets:
        if stop > end:
            break
        count += 1
    return count


@dataclass
class Split:
    """A request's prompts: the state block they share (image pads expanded)
    and each question's block after it, in request order."""

    state: list[int]
    blocks: list[Encoded]

    @property
    def input_tokens(self) -> int:
        """The state block once plus every question's block, as the release counts."""
        return len(self.state) + sum(len(block.input_ids) for block in self.blocks)


class PrefixBidirBackend(LetterBackend):
    """The letter-readout backend for ``prefix_bidir`` checkpoints."""

    def encode(self, request: Request, image_tokens: list[int] = ()) -> Split:
        """The state block and every question's block; refuses the request if a
        question with the state is over the limit.

        ``image_tokens`` holds each image's token count: its placeholder in
        the prompt becomes that many image pad tokens, as the processor does.
        """
        limit = self.capabilities.max_input_tokens
        state, blocks = None, []
        for question_id, question in request.questions.items():
            where = f"questions.{question_id}"
            text = self.preset.render(request.state, question, self.codes, len(image_tokens), where)
            encoding = self.tokenizer.encode(text, add_special_tokens=False)
            ids = encoding.ids
            count = state_tokens(encoding.offsets, state_end(text, request.state))
            if image_tokens:
                ids = self._expand_images(ids, image_tokens, request.state, where)
                # Every image sits before the state text.
                count += sum(image_tokens) - len(image_tokens)
            if not 0 < count < len(ids):
                raise RuntimeError(f"a {len(ids)}-token prompt cannot have a {count}-token state")
            if state is None:
                state = ids[:count]
            elif ids[:count] != state:
                raise RuntimeError("the questions of a request do not share the state block")
            if len(ids) > limit:
                raise DecisionError(
                    f"the question with its state needs {len(ids)} tokens; "
                    f"the limit is {limit} and input is not cut",
                    param=where,
                )
            blocks.append(Encoded(question_id, self.preset.options(question)[0], ids[count:]))
        return Split(state, blocks)

    def passes(self, request: Request) -> tuple[Split, list[mx.array]]:
        """The request's split and every question's last hidden state: the state
        block once, the question blocks on its cache in batches."""
        split, images, features = self.prepared(request)
        state = split.state
        after = None
        if images:
            grids = [image.grid for image in images]
            merge = self.load_vision().args.spatial_merge_size
            embeddings, positions = place_images(
                self.backbone, self.tokenizer, state, features, grids, merge
            )
            cache = state_cache(self.backbone, state, embeddings, positions)
            widest = max(len(block.input_ids) for block in split.blocks)
            after = later_positions(self.tokenizer, state, grids, merge, widest)
        else:
            cache = state_cache(self.backbone, state)
        rows = [block.input_ids for block in split.blocks]
        batches = question_batches(len(state), [len(row) for row in rows], BATCH_TOKENS)
        return split, continued(self.backbone, cache, len(state), rows, batches, after)

    def features(self, request: Request):
        """What each question's readout reads, before the readout."""
        split, hidden = self.passes(request)
        return {
            block.question_id: self.question_features(block.option_ids, last)
            for block, last in zip(split.blocks, hidden, strict=True)
        }

    def score(
        self,
        request: Request,
        readouts: dict[str, Readout] | None = None,
        finish: bool = True,
    ) -> BackendOutput:
        """``readouts`` replace the readout rows of the questions (by id) with the
        same options; ``finish`` has no step to leave out here."""
        split, hidden = self.passes(request)
        probabilities = {}
        for block, last in zip(split.blocks, hidden, strict=True):
            features = self.question_features(block.option_ids, last)
            values = read_out(features, pick(readouts, block.question_id, block.option_ids))
            probabilities[block.question_id] = dict(zip(block.option_ids, values, strict=True))
        return BackendOutput(probabilities=probabilities, input_tokens=split.input_tokens)

    # LoRA training (``backend.Adaptable``): one pass per question, its state
    # block the pass's first block, as the state's pass and its continuation.

    def training_passes(self, request: Request) -> list[TrainingPass]:
        split, images, features = self.prepared(request)
        grids = None
        if features is not None:
            mx.eval(features)
            grids = [image.grid for image in images]
        return [
            TrainingPass(
                split.state + block.input_ids,
                {block.question_id: self.question_features(block.option_ids, None)},
                (len(split.state), features, grids),
                images=features is not None,
            )
            for block in split.blocks
        ]

    def pass_hidden(self, passes: list[TrainingPass]) -> list[mx.array]:
        vision = self.load_vision() if any(p.images for p in passes) else None
        return first_block_hidden(self.backbone, self.tokenizer, vision, passes)
