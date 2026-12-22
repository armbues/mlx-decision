"""A few rows of a matrix in a model's weight files, without reading the rest.

What the families that answer from their answer codes' rows of the LM head
(Base Labs, Nemotron) read instead of the whole head."""

import json
from collections.abc import Sequence
from pathlib import Path

import mlx.core as mx

HEAD = "lm_head.weight"


def single_token_ids(tokenizer, codes: Sequence[str]) -> list[int]:
    """Each answer code's token: every code must be one token that decodes back to it."""
    ids = []
    for code in codes:
        tokens = tokenizer.encode(code, add_special_tokens=False).ids
        if len(tokens) != 1 or tokenizer.decode(tokens) != code:
            raise ValueError(f"the answer code {code!r} is not a single token of the tokenizer")
        ids.append(tokens[0])
    if len(set(ids)) != len(ids):
        raise ValueError("two answer codes share a token")
    return ids


# safetensors dtypes and the NumPy dtype their bytes are read as.
_DTYPES = {"BF16": ("uint16", mx.bfloat16), "F16": ("float16", None), "F32": ("float32", None)}


def header_of(file: Path) -> tuple[dict, int]:
    """A safetensors file's header and where its data starts."""
    import struct

    with open(file, "rb") as handle:
        (length,) = struct.unpack("<Q", handle.read(8))
        return json.loads(handle.read(length)), 8 + length


def tensor_file(path: Path, name: str) -> Path | None:
    """The weight file holding the tensor ``name``, if any does."""
    index = path / "model.safetensors.index.json"
    if index.exists():
        found = json.loads(index.read_text())["weight_map"].get(name)
        return path / found if found else None
    for file in sorted(path.glob("model*.safetensors")):
        if name in header_of(file)[0]:
            return file
    return None


def read_rows(file: Path, name: str, rows: list[int]) -> mx.array:
    """Rows of a 2-D tensor in a safetensors file, in float32, reading only those rows."""
    import numpy as np

    header, start = header_of(file)
    entry = header[name]
    if entry["dtype"] not in _DTYPES:
        raise ValueError(f"{file.name}: {name} is stored as {entry['dtype']}, not a float type")
    stored, view = _DTYPES[entry["dtype"]]
    count, width = entry["shape"]
    if max(rows) >= count:
        raise ValueError(f"{file.name}: {name} has {count} rows, row {max(rows)} asked for")
    first = entry["data_offsets"][0]
    data = np.memmap(file, dtype=stored, mode="r", offset=start + first, shape=(count, width))
    picked = mx.array(np.ascontiguousarray(data[rows]))
    del data
    if view is not None:
        picked = picked.view(view)
    return picked.astype(mx.float32)
