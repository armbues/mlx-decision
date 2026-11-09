"""Reading a release's ``tokenizer.json``."""

from pathlib import Path

from tokenizers import Tokenizer


def read_tokenizer(file: str | Path) -> Tokenizer:
    """The tokenizer in ``file`` without the truncation or padding it may have
    been saved with: a fine-tune that saves ``max_length: 48`` would otherwise
    cut every text it encodes, without a word. Our backends count and limit
    tokens themselves."""
    tokenizer = Tokenizer.from_file(str(file))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    return tokenizer
