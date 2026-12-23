# Copyright 2026 vLLM Semantic Router Team (the d3 authors).
#
# The passes are ported from d3.1-nano
# (https://huggingface.co/vllm-sr/d3.1-nano, revision
# 2235850e24a41221d669e87578e87f845dd3388b), file d3_runtime.py
# (D3._run_state_once: the state block once, the question blocks on it),
# under the Apache License 2.0. See LICENSES/d3-Apache-2.0.txt.
# The release's notice, which credits portions to Base Labs (MIT), is
# LICENSES/d3.1-nano-NOTICE.txt.
#
# Modified for mlx-decision: the pass runs on the backbone's cache
# continuation (``models.state_once``) and serves every letter-readout
# family that reads a request this way.
"""The letter-readout backend for a request's state read once.

d3.1-nano and Nemotron 3.5 Decision's throughput reading. The state block
runs once per request and every question's block continues from its cache:
a question sees the state and itself, never another question, so its
answer is the same alone as among others. A family says where the state
block ends (``encode`` returns a ``Split``).
"""

from dataclasses import dataclass

import mlx.core as mx

from ..backend import BackendOutput, TrainingPass
from ..types import Request
from .letter import Encoded, LetterBackend
from .qwen import place_images
from .readout import Readout, pick, read_out
from .state_once import (
    continued,
    first_block_hidden,
    later_positions,
    question_batches,
    state_cache,
)

# Tokens one batch of question blocks holds at most: its rows times the state
# block and the longest block (the state's cache is repeated per row).
BATCH_TOKENS = 32768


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


class StateOnceBackend(LetterBackend):
    """A letter-readout backend whose ``encode`` gives a ``Split``."""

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
