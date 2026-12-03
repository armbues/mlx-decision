"""A request's state read once, each question's block continuing from it.

Base Labs' models and d3.1-nano (``prefix_bidir``) read a request this
way. Every question's prompt starts with the same state block; the
full-attention layers let it see itself both ways but never a question,
and let a question's block see the state and itself both ways; the Gated
DeltaNet layers run causal over the state, then the question. So the
state block's cache (the full-attention layers' keys and values, each
DeltaNet layer's recurrent and conv state) is computed once per request
and every question's block continues from it, in right-padded batches.

Training runs the same in one pass per question: the state block as its
first block (the backbone's ``first_block``), which is what the state's
pass and a continuation from its cache compute.
"""

from collections.abc import Sequence

import mlx.core as mx

from ..backbones.qwen3_5.cache import repeat_cache
from .qwen import IMAGE_PAD, place_images, text_hidden


def state_cache(backbone, state: Sequence[int], embeddings=None, positions=None) -> list:
    """The backbone's cache after the state block (evaluated). With images,
    ``embeddings`` and ``positions`` are the block's (``place_images``)."""
    cache = backbone.make_cache()
    if embeddings is not None:
        backbone(mx.array(state)[None], embeddings[None], positions, cache=cache)
    else:
        backbone(mx.array(state)[None], cache=cache)
    mx.eval([c.state for c in cache])
    return cache


def question_batches(state: int, lengths: Sequence[int], budget: int) -> list[list[int]]:
    """The question blocks (by index, in order) in batches of at most
    ``budget`` tokens (rows times the state block and the longest block, as
    the state's cache is repeated per row); at least one per batch."""
    batches: list[list[int]] = []
    width = 0
    for index, length in enumerate(lengths):
        wider = max(width, length)
        if batches and (len(batches[-1]) + 1) * (state + wider) <= budget:
            batches[-1].append(index)
            width = wider
        else:
            batches.append([index])
            width = length
    return batches


def later_positions(tokenizer, state: Sequence[int], grids, merge: int, width: int) -> mx.array:
    """Positions ``[3, 1, width]`` of text after a state block that holds
    images (its tokens' positions continue after the images' rows and
    columns, not after their token count)."""
    from ..backbones.qwen3_5.positions import position_ids

    full = list(state) + [0] * width
    pad = tokenizer.token_to_id(IMAGE_PAD)
    return position_ids(full, pad, grids, merge)[:, :, len(state) :]


def continued(
    backbone,
    cache: list,
    state: int,
    blocks: Sequence[Sequence[int]],
    batches: Sequence[Sequence[int]],
    after: mx.array | None = None,
) -> list[mx.array]:
    """Every question block's final hidden state at its last token (float32),
    each block continuing from the ``state``-token block's ``cache``.
    ``after`` (``later_positions``) gives the blocks' positions when the
    state holds images; the blocks are text, so every row has the same."""
    hidden: list[mx.array] = [None] * len(blocks)
    for batch in batches:
        rows = [list(blocks[index]) for index in batch]
        width = max(len(row) for row in rows)
        ids = mx.array([row + [0] * (width - len(row)) for row in rows])
        padded = any(len(row) < width for row in rows)
        lengths = mx.array([len(row) for row in rows]) if padded else None
        positions = None
        if after is not None:
            positions = mx.broadcast_to(after[:, :, :width], (3, len(rows), width))
        states = backbone(
            ids, None, positions, cache=repeat_cache(cache, len(rows)), lengths=lengths
        )
        for row, index in enumerate(batch):
            hidden[index] = states[row, len(rows[row]) - 1].astype(mx.float32)
        mx.eval([hidden[index] for index in batch])
    return hidden


def first_block_hidden(backbone, tokenizer, vision, passes) -> list[mx.array]:
    """Each training pass's hidden state at its last token (``[1, width]``,
    float32, differentiable): a pass with images alone, text passes as one
    right-padded batch, every pass's state block its first block. A pass's
    ``frozen`` is (state block tokens, vision features, image grids)."""
    if any(p.images for p in passes):
        if len(passes) != 1:
            raise ValueError("a pass with images runs alone")
        (single,) = passes
        block, features, grids = single.frozen
        embeddings, positions = place_images(
            backbone, tokenizer, single.tokens, features, grids, vision.args.spatial_merge_size
        )
        hidden = backbone(
            mx.array(single.tokens)[None],
            embeddings[None],
            positions,
            first_block=mx.array([block]),
        )
        return [hidden[0, -1:].astype(mx.float32)]
    hidden = text_hidden(backbone, [p.tokens for p in passes], [p.frozen[0] for p in passes])
    return [hidden[row, p.length - 1 : p.length].astype(mx.float32) for row, p in enumerate(passes)]
