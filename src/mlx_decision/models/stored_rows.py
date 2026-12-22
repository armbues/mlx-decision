"""A few rows of a matrix in a model's weight files, without reading the rest.

What the families that answer from their answer codes' rows of the LM head
(Base Labs, Nemotron) read instead of the whole head, and the file a
converted copy keeps those rows in, in place of the head."""

import json
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path

import mlx.core as mx

HEAD = "lm_head.weight"
# A converted copy's answer-code rows (float32) and their token ids, instead of the head.
ROWS_FILE = "answer_rows.safetensors"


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


def kept_rows(path: Path, ids: list[int]) -> mx.array | None:
    """A converted copy's answer-code rows (float32), checked against the
    tokenizer's code ids; None for a release, which has its LM head."""
    file = path / ROWS_FILE
    if not file.exists():
        return None
    stored = mx.load(str(file))
    if stored["token_ids"].tolist() != ids:
        raise ValueError(f"{path}: {ROWS_FILE} is for other answer-code tokens")
    return stored["rows"].astype(mx.float32)


def write_rows(output: Path, rows: mx.array, ids: list[int]) -> None:
    """The rows file of a converted copy."""
    mx.save_safetensors(
        str(output / ROWS_FILE),
        {"rows": rows, "token_ids": mx.array(ids, dtype=mx.int32)},
        metadata={"format": "mlx"},
    )


def keeping_rows(
    shards: Iterable[Path], ids: list[int], into: dict, names: Sequence[str] = (HEAD,)
) -> Iterator[Path]:
    """Hand over ``shards``; once one that holds a matrix of ``names`` is read,
    keep its rows ``ids`` (taken when the converter asks for the next shard,
    so before a fetching generator deletes the file)."""
    for shard in shards:
        yield shard
        header = header_of(shard)[0]
        for name in names:
            if name in header:
                into[name] = read_rows(shard, name, ids)
