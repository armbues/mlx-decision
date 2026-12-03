"""The d3 backend: the letter-readout backend with d3's prompt and limits.

d3.1-nano's attention mode, ``prefix_bidir``, reads a request's state once
and continues every question from it (``prefix_bidir.PrefixBidirBackend``).
"""

import json
from pathlib import Path

from ...backend import Capabilities
from ..letter import ATTENTION_MODES, LetterBackend, Preset
from ..letter import capabilities as letter_capabilities
from ..letter import load as load_letter
from .prefix_bidir import PrefixBidirBackend
from .prompt import describe, options, render

# The release sets no limit; longer input is refused, never cut. By default
# 32,768 tokens per question: memory grows by about 136 KB a token (d3-flash),
# so d3-flash 4-bit fits a 16 GB Mac up to about there. It can be raised to
# the backbone's context.
MAX_INPUT_TOKENS = 32768
INPUT_TOKEN_LIMIT = 262144
# The bounds the release's runtime sets on its image processor: at least
# 65,536 and at most 1,638,400 pixels (1.6 MP) per image.
MIN_IMAGE_PIXELS = 65536
MAX_IMAGE_PIXELS = 1638400
# The release takes 2 to 10 score levels.
MAX_SCORE_LEVELS = 10

PRESET = Preset(
    render=render,
    options=options,
    describe=describe,
    max_input_tokens=MAX_INPUT_TOKENS,
    input_token_limit=INPUT_TOKEN_LIMIT,
    min_image_pixels=MIN_IMAGE_PIXELS,
    max_image_pixels=MAX_IMAGE_PIXELS,
    max_score_levels=MAX_SCORE_LEVELS,
)


# The modes the releases use (mode -> causal): ``prefix_bidir``'s
# full-attention layers are non-causal within a block.
MODES = {**ATTENTION_MODES, "prefix_bidir": False}


def attention_mode(path: Path) -> str:
    config = json.loads((path / "decision_config.json").read_text())
    return config.get("attention_mode", "causal")


def capabilities(path: Path, options: dict) -> Capabilities:
    """What ``load(path, **options)`` gives the backend, from the folder's config files."""
    return letter_capabilities(path, PRESET, options, modes=MODES)


def load(
    path: Path,
    max_input_tokens: int | None = None,
    vision: bool = False,
    max_image_pixels: int | None = None,
    fit_weights: Path | None = None,
) -> LetterBackend:
    """Load a d3 model from a release folder or a converted copy.

    ``max_input_tokens`` sets the limit per question's sequence (default
    32,768, at most 262,144, the backbone's context); longer input is
    refused, not cut. ``vision=True`` loads the vision tower now, not with the first
    image. Images are resized to the release's bounds (at most 1.6 MP);
    a ``prefix_bidir`` model (d3.1-nano) reads the state once per request;
    ``max_image_pixels`` lowers the maximum. ``fit_weights`` is a LoRA fit's
    ``fit.safetensors``: its adapters are fused into the backbone's weights
    (applied unfused when they are quantized).
    """
    backend = PrefixBidirBackend if attention_mode(path) == "prefix_bidir" else LetterBackend
    return load_letter(
        path,
        PRESET,
        max_input_tokens,
        vision,
        max_image_pixels,
        backend=backend,
        fit_weights=fit_weights,
        modes=MODES,
    )
