"""Write a GLiDE model as an MLX folder, with the backbone optionally quantized.

The letter readout (as stored, never quantized; read in float32), the
decision config with its midloop, the tokenizer and the licence files are
copied as released: the Fastino Community License asks copies, quantized
ones included, to carry it and the base model's licence (``licenses/``).
See ``qwen_convert`` for the backbone.
"""

import shutil
from pathlib import Path

from ..qwen_convert import convert_qwen

COPIED = (
    "readout.safetensors",
    "decision_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "LICENSE",
    "NOTICE",
)
LICENCE_FOLDER = "licenses"


def _load_for_sweep(path: Path):
    from .model import load

    return load(path)


def convert(path: Path, output: Path, source: str, **options) -> None:
    """Convert (see ``convert_qwen``); ``target_bits`` switches to mixed precision."""
    convert_qwen("glide", COPIED, _load_for_sweep, path, output, source, lm_head=False, **options)
    if (path / LICENCE_FOLDER).is_dir():
        shutil.copytree(path / LICENCE_FOLDER, output / LICENCE_FOLDER, dirs_exist_ok=True)
