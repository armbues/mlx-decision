# Copyright © 2023 Apple Inc.
#
# Copied from mlx-lm (https://github.com/ml-explore/mlx-lm), file
# mlx_lm/models/base.py at commit 5cfec4cb39deba54210b3ff4d86f2337c7bc10b5,
# under the MIT License. See LICENSES/mlx-lm-MIT.txt.
#
# Modified for mlx-decision: attention without a mask (a non-causal pass),
# or with one that only hides keys (padding), runs in blocks of queries when
# its scores would be large. Added: the mask of a non-causal pass over padded
# rows or with a first block per row (``noncausal_mask``).

import inspect
from dataclasses import dataclass
from typing import Optional

import mlx.core as mx
from mlx.utils import tree_map


@dataclass
class BaseModelArgs:
    @classmethod
    def from_dict(cls, params):
        return cls(
            **{
                k: v
                for k, v in params.items()
                if k in inspect.signature(cls).parameters
            }
        )


def create_causal_mask(
    N: int,
    offset: int = 0,
    window_size: Optional[int] = None,
    right_padding: Optional[mx.array] = None,
    left_padding: Optional[mx.array] = None,
):
    rinds = mx.arange(offset + N)
    linds = mx.arange(offset, offset + N) if offset else rinds
    linds = linds[:, None]
    rinds = rinds[None]
    mask = linds >= rinds
    if window_size is not None:
        mask = mask & (linds < rinds + window_size)
    if right_padding is not None:
        mask = mask & (rinds < mx.expand_dims((offset + N) - right_padding, (1, 2, 3)))
    if left_padding is not None:
        mask = mask & (mx.expand_dims(left_padding, (1, 2, 3)) <= rinds)
    return mask


def create_attention_mask(
    h, cache=None, window_size: Optional[int] = None, return_array: bool = False
):
    N = h.shape[1]
    if cache and hasattr(cache, "make_mask"):
        return cache.make_mask(N, return_array=return_array, window_size=window_size)
    if N == 1:
        return None
    if return_array or (window_size and N > window_size):
        return create_causal_mask(N, window_size=window_size)
    return "causal"


def noncausal_mask(
    length: int,
    offset: int = 0,
    lengths: Optional[mx.array] = None,
    first_block: Optional[mx.array] = None,
) -> Optional[mx.array]:
    """The mask of a non-causal pass over ``length`` tokens after ``offset`` cached
    ones, True where a query sees a key; None when every token sees all.

    ``lengths`` (``[B]``) holds each row's real tokens: no token sees the padding
    after them. ``first_block`` (``[B]``, without cached tokens) makes each row two
    blocks: its first ``first_block`` tokens see only each other, the rest sees
    the whole row.
    """
    mask = None
    keys = mx.arange(offset + length)
    if lengths is not None:
        mask = (keys[None] < offset + lengths[:, None])[:, None, None, :]
    if first_block is not None:
        if offset:
            raise ValueError("a first block needs a pass without cached tokens")
        inside = keys[None] < first_block[:, None]
        # [B, 1, queries, keys]: a key of the first block, or a query after it.
        seen = (inside[:, None, :] | ~inside[:, :, None])[:, None]
        mask = seen if mask is None else seen & mask
    return mask


def create_ssm_mask(h, cache=None):
    if cache and hasattr(cache, "make_mask"):
        return cache.make_mask(h.shape[1])
    return None


def quantized_scaled_dot_product_attention(
    queries: mx.array,
    q_keys: tuple[mx.array, mx.array, mx.array],
    q_values: tuple[mx.array, mx.array, mx.array],
    scale: float,
    mask: Optional[mx.array],
    group_size: int = 64,
    bits: int = 8,
) -> mx.array:
    B, n_q_heads, L, D = queries.shape
    n_kv_heads = q_keys[0].shape[-3]
    n_repeats = n_q_heads // n_kv_heads

    queries *= scale

    if n_repeats > 1:
        queries = mx.reshape(queries, (B, n_kv_heads, n_repeats, L, D))
        q_keys = tree_map(lambda x: mx.expand_dims(x, axis=-3), q_keys)
        q_values = tree_map(lambda x: mx.expand_dims(x, axis=-3), q_values)

    scores = mx.quantized_matmul(
        queries, *q_keys, transpose=True, group_size=group_size, bits=bits
    )
    if mask is not None:
        if isinstance(mask, str):
            qL, kL = scores.shape[-2:]
            q_indices = mx.arange(kL - qL, kL)
            k_indices = mx.arange(kL)
            mask = q_indices[:, None] >= k_indices[None]
        if n_repeats > 1 and mask.ndim > 3:
            mask = mx.expand_dims(mask, -3)
        if mask.dtype == mx.bool_:
            scores = mx.where(mask, scores, mx.finfo(scores.dtype).min)
        else:
            scores += mask
    scores = mx.softmax(scores, axis=-1, precise=True)
    out = mx.quantized_matmul(
        scores, *q_values, transpose=False, group_size=group_size, bits=bits
    )

    if n_repeats > 1:
        out = mx.reshape(out, (B, n_q_heads, L, D))

    return out


# Most attention scores one block of queries may hold at once (elements). The
# fused kernel has no tiled path for every head size (none for Qwen3.5's 256),
# and its fallback holds all scores: 51 GB for 40k tokens and 16 heads.
SCORE_BUDGET = 2**28


def is_key_mask(mask) -> bool:
    """A boolean mask that hides keys alike for every query: ``[batch, 1, 1, keys]``."""
    return (
        isinstance(mask, mx.array)
        and mask.dtype == mx.bool_
        and mask.ndim == 4
        and mask.shape[1:3] == (1, 1)
    )


def blockwise_attention(queries, keys, values, scale: float, mask=None) -> mx.array:
    """Attention a block of queries at a time, without a mask or with one that
    hides keys alike for every query (``[batch, 1, 1, keys]``).

    Each query's softmax is over the same keys either way, so the blocks give the
    same result as one call. Each block is evaluated before the next starts:
    left lazy, the whole graph would hold every block's scores at once.
    """
    batch, heads, length, _ = queries.shape
    block = max(64, SCORE_BUDGET // (batch * heads * keys.shape[-2]) // 64 * 64)
    if block >= length:
        return mx.fast.scaled_dot_product_attention(queries, keys, values, scale=scale, mask=mask)
    outputs = []
    for start in range(0, length, block):
        output = mx.fast.scaled_dot_product_attention(
            queries[:, :, start : start + block], keys, values, scale=scale, mask=mask
        )
        mx.eval(output)
        outputs.append(output)
    return mx.concatenate(outputs, axis=2)


def scaled_dot_product_attention(
    queries,
    keys,
    values,
    cache,
    scale: float,
    mask: Optional[mx.array],
    sinks: Optional[mx.array] = None,
) -> mx.array:
    if hasattr(cache, "bits"):
        if sinks is not None:
            raise ValueError("Quantized SDPA does not support attention sinks.")
        return quantized_scaled_dot_product_attention(
            queries,
            keys,
            values,
            scale=scale,
            mask=mask,
            group_size=cache.group_size,
            bits=cache.bits,
        )
    elif sinks is None and (mask is None or is_key_mask(mask)):
        return blockwise_attention(queries, keys, values, scale, mask)
    else:
        return mx.fast.scaled_dot_product_attention(
            queries,
            keys,
            values,
            scale=scale,
            mask=mask,
            sinks=sinks,
        )
