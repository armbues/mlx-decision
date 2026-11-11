"""The GLiDE backend: the letter-readout backend with GLiDE's prompt and limits.

Fastino's GLiDE decoders (0.8B, 2B, 9B) are pplx's design: one sequence
per question, non-causal full attention, the last token's hidden state
read out under answer codes. Their own prompt, text only, and the 9B runs
two blocks of middle layers twice (its midloop).
"""

import json
from pathlib import Path

from ...backbones.qwen3_5.tokenizer import QWEN2_PRETOKENIZE_REGEX
from ...backend import Capabilities
from ..letter import LetterBackend, Preset
from ..letter import capabilities as letter_capabilities
from ..letter import load as load_letter
from .config import Midloop, layer_count, read_midloop
from .prompt import describe, options, render

# The release's limit per question's sequence (its test is 8 tokens under
# it); longer input is refused, never cut. It can be raised to the
# backbone's context.
MAX_INPUT_TOKENS = 40000
INPUT_TOKEN_LIMIT = 262144

PRESET = Preset(
    render=render,
    options=options,
    describe=describe,
    max_input_tokens=MAX_INPUT_TOKENS,
    input_token_limit=INPUT_TOKEN_LIMIT,
    images=False,
    # Qwen2Tokenizer's split, as the releases' pinned transformers loads them.
    pretokenize=QWEN2_PRETOKENIZE_REGEX,
)


def midloop(path: Path) -> Midloop | None:
    """The folder's midloop, checked against its backbone's layers."""
    config = json.loads((path / "decision_config.json").read_text())
    try:
        return read_midloop(config, layer_count(path))
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from None


def capabilities(path: Path, options: dict) -> Capabilities:
    """What ``load(path, **options)`` gives the backend, from the folder's config files."""
    midloop(path)
    return letter_capabilities(path, PRESET, options)


def load(
    path: Path, max_input_tokens: int | None = None, fit_weights: Path | None = None
) -> LetterBackend:
    """Load a GLiDE model from a release folder or a converted copy (text only).

    ``max_input_tokens`` sets the limit per question's sequence (default
    40,000, the release's; at most 262,144, the backbone's context); longer
    input is refused, not cut. A midloop in the decision config runs in
    every pass. ``fit_weights`` is a LoRA fit's ``fit.safetensors``: its
    adapters are fused into the backbone's weights (applied unfused when
    they are quantized).
    """
    loop = midloop(path)
    backend = load_letter(path, PRESET, max_input_tokens)
    backend.backbone.language_model.model.midloop = loop
    if fit_weights is not None:
        import mlx.core as mx

        from ...adapters import load_adapters

        load_adapters(backend.adapter_targets(), fit_weights)
        mx.eval(backend.backbone.parameters())
    return backend
