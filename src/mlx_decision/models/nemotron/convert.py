"""Write a Nemotron 3.5 Decision model as an MLX folder, optionally quantized.

The LM head is not written: its answer codes' rows go, in float32, into
``answer_rows.safetensors`` with their token ids (the readout reads only
those). ``decision.json``, the prompt template and the tokenizer are copied
as released. See ``qwen_convert`` for the backbone.
"""

from collections.abc import Iterable
from pathlib import Path

from ...backbones.ministral3.load import build_text_model
from ...backbones.qwen3_5.load import source_shards
from ...tokenizer_file import read_tokenizer
from ..qwen_convert import convert_qwen
from ..stored_rows import HEAD, keeping_rows, single_token_ids, write_rows
from .config import TEMPLATE_FILE, check_template, read_codes
from .model import head_rows, load

COPIED = (
    "decision.json",
    TEMPLATE_FILE,
    "tokenizer.json",
    "tokenizer_config.json",
    "LICENSE",
    "NOTICE",
    "README.md",
)


def convert(
    path: Path,
    output: Path,
    source: str,
    shards: Iterable[Path] | None = None,
    target_bits: float | None = None,
    **options,
) -> None:
    """Convert (see ``convert_qwen``); ``target_bits`` switches to mixed precision."""
    # A folder loading would refuse is refused before anything is written.
    codes = read_codes(path)
    check_template(path)
    ids = single_token_ids(read_tokenizer(path / "tokenizer.json"), codes)
    kept: dict = {}
    if target_bits is None:
        files = source_shards(path) if shards is None else shards
        streamed = keeping_rows(files, ids, kept)
    else:
        streamed = shards  # mixed precision reads the folder (and refuses shards)
    convert_qwen(
        "nemotron",
        COPIED,
        load,
        path,
        output,
        source,
        target_bits=target_bits,
        shards=streamed,
        lm_head=False,
        build=build_text_model,
        **options,
    )
    rows = kept.get(HEAD)
    write_rows(output, head_rows(path, ids) if rows is None else rows, ids)
