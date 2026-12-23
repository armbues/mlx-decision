# Copyright 2026 vLLM Semantic Router Team (the d3 authors).
#
# Ported from d3.1-nano (https://huggingface.co/vllm-sr/d3.1-nano, revision
# 2235850e24a41221d669e87578e87f845dd3388b), files d3_format.py
# (STATE_MARK, QUESTION_MARK, state_end_char, state_token_count) and
# d3_runtime.py (D3.state_block, D3._run_state_once: the state block once,
# the question blocks on it), under the Apache License 2.0. See
# LICENSES/d3-Apache-2.0.txt.
# The release's notice, which credits portions to Base Labs (MIT), is
# LICENSES/d3.1-nano-NOTICE.txt.
#
# Modified for mlx-decision: the pass runs on the Qwen3.5 backbone's cache
# continuation (``models.letter_once``, shared with other families); errors
# name the offending field.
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

from ...errors import DecisionError
from ...types import Request
from ..letter import Encoded
from ..letter_once import Split, StateOnceBackend
from .prompt import EMPTY_STATE, describe

STATE_MARK = "State:\n"
QUESTION_MARK = "\n\nQuestion:\n"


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


class PrefixBidirBackend(StateOnceBackend):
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
