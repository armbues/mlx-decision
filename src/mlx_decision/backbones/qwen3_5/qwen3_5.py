# Copyright © 2026 Apple Inc.
#
# Copied from mlx-lm (https://github.com/ml-explore/mlx-lm), file
# mlx_lm/models/qwen3_5.py at commit 5cfec4cb39deba54210b3ff4d86f2337c7bc10b5,
# under the MIT License. See LICENSES/mlx-lm-MIT.txt.
#
# Modified for mlx-decision: reduced to a text-only model that returns the
# final hidden states, optionally continuing from a cache of one sequence
# (no padding). Removed: batched caches, pipeline and distributed (sharding)
# support, and mixture-of-experts layers.
# Added: optional per-axis position ids for image and video tokens, and a row
# lookup into the output embeddings that also works when they are quantized,
# and sanitizing a part of the weights (one shard) with the layout given; a
# non-causal mode for the full-attention layers (continuing from a cache as
# a block that sees the cached tokens, with right padding masked per row), a
# model without lm_head,
# and the weight names of checkpoints saved without the ``model.`` prefix;
# the config's ``layer_types``, when given, sets which layers are full
# attention (pruned models break the every-fourth-layer pattern); in
# training mode the Gated DeltaNet layers run MLX's differentiable chunked
# rule (``gated_delta_training``) instead of the per-token ops; a first
# block per row in one non-causal pass (what a pass and its continuation
# from a cache compute, without the cache); a midloop
# (blocks of layers run again in the same pass, each run a damped Euler
# step); a capture of chosen layers' inputs at each row's last token.

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union

import mlx.core as mx
import mlx.nn as nn

from .base import BaseModelArgs, create_attention_mask
from .cache import ArraysCache, ConcatenateKVCache
from .gated_delta import gated_delta_training, gated_delta_update, normalize_qk
from .qwen3_next import Qwen3NextAttention as Attention
from .qwen3_next import Qwen3NextMLP as MLP
from .qwen3_next import Qwen3NextRMSNormGated as RMSNormGated


@dataclass
class TextModelArgs(BaseModelArgs):
    model_type: str = ""
    hidden_size: int = 4096
    intermediate_size: int = 14336
    num_hidden_layers: int = 32
    num_attention_heads: int = 32
    rms_norm_eps: float = 1e-6
    vocab_size: int = 151936
    num_key_value_heads: int = 8
    max_position_embeddings: int = 131072
    linear_num_value_heads: int = 64
    linear_num_key_heads: int = 16
    linear_key_head_dim: int = 192
    linear_value_head_dim: int = 128
    linear_conv_kernel_dim: int = 4
    tie_word_embeddings: bool = False
    attention_bias: bool = False
    head_dim: Optional[int] = None
    full_attention_interval: int = 4
    layer_types: Optional[List[str]] = None

    # MoE fields (optional, for Qwen3_5MoeForConditionalGeneration)
    num_experts: int = 0
    num_experts_per_tok: int = 0
    decoder_sparse_step: int = 1
    shared_expert_intermediate_size: int = 0
    moe_intermediate_size: int = 0
    norm_topk_prob: bool = True

    # Rope parameters
    rope_parameters: Optional[Dict[str, Union[float, str, bool, List[int]]]] = field(
        default_factory=lambda: {
            "type": "default",
            "mrope_section": [11, 11, 10],
            "rope_theta": 100000,
            "partial_rotary_factor": 0.25,
        }
    )

    # Derived from rope_parameters (set in __post_init__)
    partial_rotary_factor: float = 0.25
    rope_theta: float = 100000.0
    rope_scaling: Optional[Dict[str, Union[float, str]]] = None

    def __post_init__(self):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads
        if self.layer_types is None:
            self.layer_types = [
                (
                    "full_attention"
                    if (i + 1) % self.full_attention_interval == 0
                    else "linear_attention"
                )
                for i in range(self.num_hidden_layers)
            ]
        kinds = {"full_attention", "linear_attention"}
        if len(self.layer_types) != self.num_hidden_layers or not set(
            self.layer_types
        ) <= kinds:
            raise ValueError("Qwen3.5 config: layer_types does not match the layers")

        if self.rope_parameters:
            if (
                "type" not in self.rope_parameters
                and "rope_type" in self.rope_parameters
            ):
                self.rope_parameters["type"] = self.rope_parameters.pop("rope_type")

            self.partial_rotary_factor = self.rope_parameters.get(
                "partial_rotary_factor", 0.25
            )
            self.rope_theta = self.rope_parameters.get("rope_theta", 100000.0)
            self.rope_scaling = self.rope_parameters


class GatedDeltaNet(nn.Module):
    def __init__(self, config: TextModelArgs):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_v_heads = config.linear_num_value_heads
        self.num_k_heads = config.linear_num_key_heads
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.key_dim = self.head_k_dim * self.num_k_heads
        self.value_dim = self.head_v_dim * self.num_v_heads
        if self.num_v_heads % self.num_k_heads != 0:
            raise ValueError(
                f"num_v_heads ({self.num_v_heads}) must be divisible by num_k_heads ({self.num_k_heads})"
            )

        self.conv_kernel_size = config.linear_conv_kernel_dim
        self.layer_norm_epsilon = config.rms_norm_eps

        self.conv_dim = self.key_dim * 2 + self.value_dim
        self.conv1d = nn.Conv1d(
            in_channels=self.conv_dim,
            out_channels=self.conv_dim,
            bias=False,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_dim,
            padding=0,
        )

        self.in_proj_qkv = nn.Linear(
            self.hidden_size, self.key_dim * 2 + self.value_dim, bias=False
        )
        self.in_proj_z = nn.Linear(self.hidden_size, self.value_dim, bias=False)
        self.in_proj_b = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.in_proj_a = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)

        self.dt_bias = mx.ones(self.num_v_heads)

        A = mx.random.uniform(low=0, high=16, shape=(self.num_v_heads,))
        self.A_log = mx.log(A)

        self.norm = RMSNormGated(self.head_v_dim, eps=self.layer_norm_epsilon)

        self.out_proj = nn.Linear(self.value_dim, self.hidden_size, bias=False)

    def __call__(self, inputs: mx.array, cache: Optional[Any] = None) -> mx.array:
        B, S, _ = inputs.shape

        qkv = self.in_proj_qkv(inputs)
        z = self.in_proj_z(inputs).reshape(B, S, self.num_v_heads, self.head_v_dim)
        b = self.in_proj_b(inputs)
        a = self.in_proj_a(inputs)

        if cache is not None and cache[0] is not None:
            conv_state = cache[0]
        else:
            conv_state = mx.zeros(
                (B, self.conv_kernel_size - 1, self.conv_dim),
                dtype=inputs.dtype,
            )
        conv_input = mx.concatenate([conv_state, qkv], axis=1)
        if cache is not None:
            n_keep = self.conv_kernel_size - 1
            cache[0] = mx.contiguous(conv_input[:, -n_keep:, :])
        conv_out = nn.silu(self.conv1d(conv_input))

        q, k, v = [
            t.reshape(B, S, h, d)
            for t, h, d in zip(
                mx.split(conv_out, [self.key_dim, 2 * self.key_dim], -1),
                [self.num_k_heads, self.num_k_heads, self.num_v_heads],
                [self.head_k_dim, self.head_k_dim, self.head_v_dim],
            )
        ]

        state = cache[1] if cache else None
        q, k = normalize_qk(q, k, inv_scale=self.head_k_dim**-0.5, eps=1e-6)

        if self.training:
            out, state = gated_delta_training(
                q, k, v, a, b, self.A_log, self.dt_bias, state
            )
        else:
            out, state = gated_delta_update(
                q, k, v, a, b, self.A_log, self.dt_bias, state, None
            )

        if cache is not None:
            cache[1] = state

        out = self.norm(out, z)
        return self.out_proj(out.reshape(B, S, -1))


class DecoderLayer(nn.Module):
    def __init__(self, args: TextModelArgs, layer_idx: int):
        super().__init__()
        self.is_linear = args.layer_types[layer_idx] == "linear_attention"
        if self.is_linear:
            self.linear_attn = GatedDeltaNet(args)
        else:
            self.self_attn = Attention(args)

        self.input_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(
            args.hidden_size, eps=args.rms_norm_eps
        )

        if args.num_experts > 0:
            raise ValueError("mixture-of-experts Qwen3.5 models are not supported")
        self.mlp = MLP(args.hidden_size, args.intermediate_size)

    def __call__(
        self,
        x: mx.array,
        mask: Optional[mx.array] = None,
        position_ids: Optional[mx.array] = None,
        cache: Optional[Any] = None,
    ) -> mx.array:
        if self.is_linear:
            r = self.linear_attn(self.input_layernorm(x), cache)
        else:
            r = self.self_attn(self.input_layernorm(x), mask, position_ids, cache)
        h = x + r
        out = h + self.mlp(self.post_attention_layernorm(h))
        return out


class Qwen3_5TextModel(nn.Module):
    def __init__(self, args: TextModelArgs, causal: bool = True):
        super().__init__()
        # Non-causal: the full-attention layers see the whole sequence; the
        # Gated DeltaNet layers stay causal (they are recurrent).
        self.causal = causal
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [
            DecoderLayer(args=args, layer_idx=i) for i in range(args.num_hidden_layers)
        ]
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.fa_idx = args.layer_types.index("full_attention")
        # Blocks of layers that run ``passes`` times (an object with
        # ``blocks``, first and last layer of each, in order and apart, and
        # ``passes``); None: every layer once.
        self.midloop = None

    def __call__(
        self,
        inputs: mx.array,
        input_embeddings: Optional[mx.array] = None,
        position_ids: Optional[mx.array] = None,
        cache: Optional[Any] = None,
        lengths: Optional[mx.array] = None,
        first_block: Optional[mx.array] = None,
        capture: Optional[dict] = None,
    ) -> mx.array:
        """Final hidden states (after the last norm) for token ids ``[B, L]``.

        ``input_embeddings`` ``[B, L, hidden]`` replaces the token embeddings,
        which is how image features enter. ``position_ids`` ``[3, B, L]`` gives
        each token a (time, height, width) position; without it tokens are
        numbered in order, which is right for text. ``cache`` (from
        ``make_cache``) holds the state after earlier tokens of the same
        sequence; the pass continues from it and updates it.

        Non-causal, the full-attention layers see the whole of ``inputs`` and
        the cached tokens both ways: a block after the cached ones, which never
        see it. ``lengths`` (``[B]``, non-causal only) holds each row's real
        tokens; the rest of a row is padding, which no token attends to (the
        Gated DeltaNet layers are causal, so padding after a row's last token
        leaves its state alone). ``first_block`` (``[B]``, non-causal, without
        cached tokens) makes each row two blocks in one pass: its first
        ``first_block`` tokens see only each other, the rest sees the whole
        row, which is what a pass over the first block and a continuation
        from its cache compute.

        With a midloop, each block's input ``x0`` is updated ``passes`` times,
        ``x = x + (G(x) - x) / passes`` in float32 and cast back, ``G`` being the
        block's layers (its first ``G(x0)`` is the plain pass); the result goes
        on to the next layer. No cache then: the pass is one block.

        ``capture`` (a dict keyed by layer index) receives, for each of its
        layers, the residual stream entering that layer at each row's last
        position (``[B, hidden]``, in the model's dtype): the input of block
        ``L``, which is the embeddings for 0 and block ``L - 1``'s output
        otherwise, as transformers' ``hidden_states[L]``.
        """
        midloop = self.midloop
        looping = midloop is not None and midloop.passes > 1
        if looping and cache is not None:
            raise ValueError("a model with a midloop runs without a cache")
        blocks = midloop.blocks if looping else ()
        starts = {first for first, _ in blocks}
        ends = {last: first for first, last in blocks}
        if input_embeddings is not None:
            hidden_states = input_embeddings
        else:
            hidden_states = self.embed_tokens(inputs)
        if cache is None:
            cache = [None] * len(self.layers)
        mask = None
        if self.causal:
            if lengths is not None or first_block is not None:
                raise ValueError("padded rows and first blocks need the non-causal mode")
            mask = create_attention_mask(hidden_states, cache[self.fa_idx])
        elif lengths is not None or first_block is not None:
            first = cache[self.fa_idx]
            offset = 0 if first is None else first.offset
            keys = mx.arange(offset + hidden_states.shape[1])
            if lengths is not None:
                mask = (keys[None] < offset + lengths[:, None])[:, None, None, :]
            if first_block is not None:
                if offset:
                    raise ValueError("a first block needs a pass without cached tokens")
                inside = keys[None] < first_block[:, None]
                # [B, 1, queries, keys]: a key of the first block, or a query after it.
                seen = (inside[:, None, :] | ~inside[:, :, None])[:, None]
                mask = seen if mask is None else seen & mask
        block_input = None
        for index, (layer, c) in enumerate(zip(self.layers, cache)):
            if capture is not None and index in capture:
                capture[index] = hidden_states[:, -1]
            if index in starts:
                block_input = hidden_states
            hidden_states = layer(
                hidden_states, mask=mask, position_ids=position_ids, cache=c
            )
            if index in ends:
                hidden_states = self._loop(
                    block_input, hidden_states, ends[index], index, mask, position_ids
                )
            if c is not None:
                # Layer by layer: an unevaluated cache entry (the conv tail is
                # a slice) would keep each layer's whole input alive until the
                # end of the pass, about 16 GB at 16k tokens for Clef 27B.
                mx.eval(hidden_states, c.state)
        return self.norm(hidden_states)

    def _loop(self, x, first_output, first, last, mask, position_ids) -> mx.array:
        """The midloop's damped Euler steps over the layers ``first`` to ``last``,
        from the block's input ``x`` and its plain output ``first_output``."""
        passes = self.midloop.passes
        step = 1.0 / passes
        output = first_output
        for run in range(passes):
            if run:
                output = x
                for layer in self.layers[first : last + 1]:
                    output = layer(output, mask=mask, position_ids=position_ids)
            start = x.astype(mx.float32)
            x = (start + step * (output.astype(mx.float32) - start)).astype(x.dtype)
        return x


class TextModel(nn.Module):
    def __init__(self, args: TextModelArgs, lm_head: bool = True, causal: bool = True):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.model = Qwen3_5TextModel(args, causal)
        if lm_head and not args.tie_word_embeddings:
            self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)

    def __call__(
        self,
        inputs: mx.array,
        input_embeddings: Optional[mx.array] = None,
        position_ids: Optional[mx.array] = None,
        cache: Optional[Any] = None,
        lengths: Optional[mx.array] = None,
        first_block: Optional[mx.array] = None,
        capture: Optional[dict] = None,
    ) -> mx.array:
        return self.model(
            inputs, input_embeddings, position_ids, cache, lengths, first_block, capture
        )

    @property
    def layers(self):
        return self.model.layers

    def make_cache(self):
        return [
            ArraysCache(size=2) if l.is_linear else ConcatenateKVCache()
            for l in self.layers
        ]

    def output_embedding_layer(self) -> nn.Module:
        """The layer holding the output embeddings (the input ones when tied)."""
        return self.model.embed_tokens if self.args.tie_word_embeddings else self.lm_head

    def output_embedding_rows(self, ids: mx.array) -> mx.array:
        """Rows of the output embedding matrix for token ``ids``, dequantized if needed."""
        layer = self.output_embedding_layer()
        if "scales" not in layer:
            return layer.weight[ids]
        biases = layer.get("biases")
        return mx.dequantize(
            layer.weight[ids],
            layer.scales[ids],
            None if biases is None else biases[ids],
            group_size=layer.group_size,
            bits=layer.bits,
            mode=layer.mode,
        )

    def sanitize(self, weights, release: Optional[bool] = None):
        # ``release``: whether the weights are in the Hugging Face layout;
        # None tells from the conv kernels (needs them among ``weights``).
        if release is None:
            has_unsanitized_conv1d = any(
                "conv1d.weight" in k and v.shape[-1] != 1 for k, v in weights.items()
            )
        else:
            has_unsanitized_conv1d = release
        weights = {k: v for k, v in weights.items() if "mtp." not in k}

        if self.args.tie_word_embeddings:
            weights.pop("lm_head.weight", None)

        norm_keys = (
            ".input_layernorm.weight",
            ".post_attention_layernorm.weight",
            "model.norm.weight",
            ".q_norm.weight",
            ".k_norm.weight",
        )
        for k, v in weights.items():
            if "conv1d.weight" in k and v.shape[-1] != 1:
                weights[k] = v.moveaxis(2, 1)
            if has_unsanitized_conv1d and any(k.endswith(sfx) for sfx in norm_keys):
                if v.ndim == 1:
                    weights[k] = v + 1.0
        return weights


@dataclass
class ModelArgs(BaseModelArgs):
    model_type: str
    text_config: dict

    @classmethod
    def from_dict(cls, params):
        if "text_config" not in params:
            return cls(model_type=params["model_type"], text_config=params)
        return super().from_dict(params)


class Model(nn.Module):
    def __init__(self, args: ModelArgs, lm_head: bool = True, causal: bool = True):
        """``lm_head=False`` leaves out the output embeddings (untied models
        saved without them); ``causal=False`` lets the full-attention layers
        see the whole sequence."""
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.language_model = TextModel(
            TextModelArgs.from_dict(args.text_config), lm_head, causal
        )

    def __call__(
        self,
        inputs: mx.array,
        input_embeddings: Optional[mx.array] = None,
        position_ids: Optional[mx.array] = None,
        cache: Optional[Any] = None,
        lengths: Optional[mx.array] = None,
        first_block: Optional[mx.array] = None,
        capture: Optional[dict] = None,
    ) -> mx.array:
        return self.language_model(
            inputs, input_embeddings, position_ids, cache, lengths, first_block, capture
        )

    def make_cache(self):
        return self.language_model.make_cache()

    def sanitize(self, weights, release: Optional[bool] = None):
        sanitized = {}
        for key, value in weights.items():
            if key.startswith(("vision_tower", "model.visual", "visual.")):
                continue
            if key.startswith("model.language_model"):
                key = key.replace("model.language_model", "language_model.model")
            elif key.startswith(("language_model.model.", "language_model.lm_head.")):
                pass
            elif key.startswith("language_model."):
                # Saved from the bare backbone, without the ``model.`` prefix.
                key = key.replace("language_model.", "language_model.model.", 1)
            else:
                key = "language_model." + key
            sanitized[key] = value
        return self.language_model.sanitize(sanitized, release)
