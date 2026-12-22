# Copyright © 2023 Apple Inc.
#
# Copied from mlx-lm (https://github.com/ml-explore/mlx-lm), file
# mlx_lm/models/ministral3.py at version 0.32.2,
# under the MIT License. See LICENSES/mlx-lm-MIT.txt.
#
# Modified for mlx-decision: every layer attends both ways (the decision
# models built on it are not causal) and the model returns the final hidden
# states, without an lm_head. A pass can continue from a cache as a block that
# sees the cached tokens, mask right padding per row, or hold a first block
# per row that sees only itself. The model sits under ``language_model`` and
# takes the arguments of the Qwen3.5 copy, whose caches (one sequence, arrays
# replaced instead of written into), attention and RoPE it uses, so the shared
# code runs either. A pass that fills a cache is evaluated layer by layer.
# Removed: sliding-window layers (refused), pipeline and sharding support, and
# the weight names of quantized releases.

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Union

import mlx.core as mx
import mlx.nn as nn

from ..qwen3_5.activations import swiglu
from ..qwen3_5.base import BaseModelArgs, noncausal_mask, scaled_dot_product_attention
from ..qwen3_5.cache import ConcatenateKVCache
from ..qwen3_5.rope_utils import initialize_rope


@dataclass
class ModelArgs(BaseModelArgs):
    model_type: str
    hidden_size: int
    num_hidden_layers: int
    intermediate_size: int
    num_attention_heads: int
    rms_norm_eps: float
    vocab_size: int
    rope_parameters: Dict[str, Union[float, str]]
    head_dim: Optional[int] = None
    max_position_embeddings: Optional[int] = None
    num_key_value_heads: Optional[int] = None
    layer_types: Optional[List[str]] = None
    sliding_window: Optional[int] = None

    def __post_init__(self):
        if self.num_key_value_heads is None:
            self.num_key_value_heads = self.num_attention_heads
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads
        if self.sliding_window is not None or set(self.layer_types or ()) - {"full_attention"}:
            raise ValueError("Ministral 3 config: sliding-window attention is not supported")


def attention_scale(
    length: int, offset: int, beta: float, original_max_position_embeddings: int
) -> mx.array:
    """What the queries of ``length`` tokens after ``offset`` others are multiplied
    by (``[length, 1]``): 1 up to the length the model was first trained for,
    growing with the logarithm of its multiples after it."""
    positions = mx.arange(offset, offset + length)
    return (1 + beta * mx.log(1 + mx.floor(positions / original_max_position_embeddings)))[:, None]


class Attention(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()

        dim = args.hidden_size
        self.n_heads = n_heads = args.num_attention_heads
        self.n_kv_heads = n_kv_heads = args.num_key_value_heads
        head_dim = args.head_dim
        self.scale = head_dim**-0.5

        self.q_proj = nn.Linear(dim, n_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(dim, n_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(dim, n_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * head_dim, dim, bias=False)

        self.rope = initialize_rope(
            head_dim,
            args.rope_parameters["rope_theta"],
            False,
            args.rope_parameters,
            args.max_position_embeddings,
        )

    def __call__(
        self,
        x: mx.array,
        attn_scale: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[Any] = None,
    ) -> mx.array:
        B, L, D = x.shape

        queries, keys, values = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        queries = queries.reshape(B, L, self.n_heads, -1).transpose(0, 2, 1, 3)
        keys = keys.reshape(B, L, self.n_kv_heads, -1).transpose(0, 2, 1, 3)
        values = values.reshape(B, L, self.n_kv_heads, -1).transpose(0, 2, 1, 3)

        offset = 0 if cache is None else cache.offset
        queries = self.rope(queries, offset=offset) * attn_scale
        keys = self.rope(keys, offset=offset)
        if cache is not None:
            keys, values = cache.update_and_fetch(keys, values)

        output = scaled_dot_product_attention(
            queries, keys, values, cache=cache, scale=self.scale, mask=mask
        )
        output = output.transpose(0, 2, 1, 3).reshape(B, L, -1)
        return self.o_proj(output)


class MLP(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()

        dim = args.hidden_size
        hidden_dim = args.intermediate_size
        self.gate_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, dim, bias=False)
        self.up_proj = nn.Linear(dim, hidden_dim, bias=False)

    def __call__(self, x) -> mx.array:
        return self.down_proj(swiglu(self.gate_proj(x), self.up_proj(x)))


class DecoderLayer(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.self_attn = Attention(args)
        self.mlp = MLP(args)
        self.input_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)

    def __call__(
        self,
        x: mx.array,
        attn_scale: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[Any] = None,
    ) -> mx.array:
        h = x + self.self_attn(self.input_layernorm(x), attn_scale, mask, cache)
        return h + self.mlp(self.post_attention_layernorm(h))


class Ministral3TextModel(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        # Read by the shared code: rows of a batch need their lengths.
        self.causal = False
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [DecoderLayer(args) for _ in range(args.num_hidden_layers)]
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)

    def __call__(
        self,
        inputs: mx.array,
        input_embeddings: Optional[mx.array] = None,
        cache: Optional[Any] = None,
        lengths: Optional[mx.array] = None,
        first_block: Optional[mx.array] = None,
    ) -> mx.array:
        h = self.embed_tokens(inputs) if input_embeddings is None else input_embeddings
        offset = 0 if cache is None else cache[0].offset
        mask = noncausal_mask(h.shape[1], offset, lengths, first_block)
        rope = self.args.rope_parameters
        attn_scale = attention_scale(
            h.shape[1],
            offset,
            rope["llama_4_scaling_beta"],
            rope["original_max_position_embeddings"],
        ).astype(h.dtype)
        for layer, c in zip(self.layers, cache or [None] * len(self.layers)):
            h = layer(h, attn_scale=attn_scale, mask=mask, cache=c)
            if c is not None:
                # Layer by layer, so a long state's pass does not hold every
                # layer's intermediate arrays until its end.
                mx.eval(h, c.state)
        return self.norm(h)


class TextModel(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.model = Ministral3TextModel(args)

    @property
    def layers(self):
        return self.model.layers


class Model(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.language_model = TextModel(args)

    def __call__(
        self,
        inputs: mx.array,
        input_embeddings: Optional[mx.array] = None,
        position_ids: Optional[mx.array] = None,
        cache: Optional[Any] = None,
        lengths: Optional[mx.array] = None,
        first_block: Optional[mx.array] = None,
    ) -> mx.array:
        """Final hidden states (after the last norm) for token ids ``[B, L]``.

        Every token sees the whole of ``inputs`` and the tokens in ``cache`` (from
        ``make_cache``), which never see it; the pass updates the cache.
        ``lengths`` and ``first_block`` as for ``noncausal_mask``. Tokens are
        numbered in order after the cached ones: ``position_ids``, there for the
        Qwen3.5 model's signature, are the positions of images, which these
        models do not read.
        """
        if position_ids is not None:
            raise ValueError("Ministral 3 takes no position ids (it reads text only)")
        return self.language_model.model(inputs, input_embeddings, cache, lengths, first_block)

    def make_cache(self):
        return [ConcatenateKVCache() for _ in self.language_model.layers]

    def sanitize(self, weights, release: Optional[bool] = None):
        """The text model's weights by our names; the output embeddings are left out.
        ``release``, there for the Qwen3.5 model's signature, makes no difference."""
        prefix = "language_model."
        named = {k if k.startswith(prefix) else prefix + k: v for k, v in weights.items()}
        return {k: v for k, v in named.items() if not k.startswith(prefix + "lm_head.")}
