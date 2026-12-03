"""Write an H2O-Lightning model as an MLX folder, with the backbone optionally quantized.

The serve config, tokenizer and image processor settings are copied as
released. The output embeddings are the tied input embeddings, which also
give the label rows of the readout. See ``qwen_convert`` for the backbone
and the vision tower.
"""

from collections.abc import Callable, Iterable
from pathlib import Path

from ..qwen_convert import convert_qwen

COPIED = (
    "serve_config.json",
    "tokenizer.json",
    "preprocessor_config.json",
    "LICENSE",
    # v2.0: its tokenizer check and the prompt contract's licence.
    "tokenizer_contract.json",
    "LICENSE-cygnet",
    "NOTICE",
)


def head_files(path: Path) -> list[str]:
    """v2.0's calibration head: the manifest its serve config names and the
    weights the manifest names."""
    import json

    from .cygnet import CygnetConfig, is_cygnet

    if not is_cygnet(path):
        return []
    config = CygnetConfig.read(path)
    if config.head is None:
        return []
    manifest = config.head[0]
    names = [manifest]
    if (path / manifest).exists():
        weights = json.loads((path / manifest).read_text()).get("weights")
        if weights:
            names.append(weights)
    return names


def _load_for_sweep(path: Path):
    from .model import load

    # No prefix reuse: the sweep answers the same requests with other weights;
    # no floor, which would hide changes of unsure yes/no answers.
    return load(path, prefix_cache_gb=0, noul_floor=0)


def convert(
    path: Path,
    output: Path,
    source: str,
    bits: int | None = None,
    group_size: int = 64,
    quantize_output_embeddings: bool = True,
    target_bits: float | None = None,
    progress: Callable[[int, int, object, float], None] | None = None,
    shards: Iterable[Path] | None = None,
    revision: str | None = None,
    on_step: Callable[[int, int], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
    fit_weights: Path | None = None,
) -> None:
    """Convert (see ``convert_qwen``); ``target_bits`` switches to mixed precision."""
    convert_qwen(
        "h2o",
        (*COPIED, *head_files(path)),
        _load_for_sweep,
        path,
        output,
        source,
        bits,
        group_size,
        quantize_output_embeddings,
        target_bits,
        progress,
        shards,
        revision,
        on_step=on_step,
        cancelled=cancelled,
        fit_weights=fit_weights,
    )
