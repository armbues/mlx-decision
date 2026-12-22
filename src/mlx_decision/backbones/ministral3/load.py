"""Load a Ministral 3 text model from a Hugging Face folder or a converted copy."""

import json
from pathlib import Path

import mlx.core as mx

from ..qwen3_5.load import quantize_like
from .ministral3 import Model, ModelArgs


def build_text_model(config: dict) -> Model:
    """The text model ``config.json`` describes, its weights not set yet."""
    return Model(ModelArgs.from_dict(config))


def load_text_model(path: str | Path) -> Model:
    """Build the text model described by ``config.json`` and load its weights.

    Weights keep the precision they are stored in; with a ``quantization`` entry
    in the config, layers are quantized where the weights have scales. The
    output embeddings (``lm_head``) are not read.
    """
    path = Path(path)
    config = json.loads((path / "config.json").read_text())
    model = build_text_model(config)
    files = sorted(path.glob("model*.safetensors"))
    if not files:
        raise FileNotFoundError(f"no model*.safetensors files in {path}")
    weights = {}
    for file in files:
        weights.update(mx.load(str(file)))
    # Loaded lazily: a tensor dropped here is never read from disk.
    weights = model.sanitize(weights)
    if (quantization := config.get("quantization")) is not None:
        quantize_like(model, quantization, weights)
    model.load_weights(list(weights.items()), strict=True)
    model.eval()
    mx.eval(model.parameters())
    return model
