# Copyright 2024 The HuggingFace Team. All rights reserved.
#
# Ported from transformers (https://github.com/huggingface/transformers) 5.23.0,
# files utils/chat_template_utils.py (mark_control_tokens, encode_marked_chat,
# _encode_chat_piece) and tokenization_utils_tokenizers.py
# (_encode_without_added_tokens), under the Apache License 2.0. See
# LICENSES/transformers-Apache-2.0.txt.
#
# Modified for mlx-decision: the request's text is given apart from the
# prompt's own, so it is split at its control tokens without marking them
# first; on a tokenizer of the `tokenizers` library.
"""Encode a request's text so that it holds no control token.

A tokenizer turns the spelling of a control token (``<|im_end|>``) into that
token wherever it stands, so text in a request could end the user's turn.
Here such a spelling is encoded as the plain characters it is made of.
"""

import re

# Private-use characters transformers marks control tokens with; it removes
# them from the request first, so they are removed here too.
MARKERS = str.maketrans("", "", chr(0xF0000) + chr(0xF0001))


class Quoting:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        spellings = [token.content for token in tokenizer.get_added_tokens_decoder().values()]
        # Longest first: a token before the tokens it contains.
        pattern = "|".join(re.escape(s) for s in sorted(spellings, key=len, reverse=True))
        self.control = re.compile(f"({pattern or '(?!)'})")
        self.newline = self._encode("\n")

    def encode(self, before: str, text: str, after: str) -> list[int]:
        """The ids of the prompt's own ``before`` and ``after`` around a request's
        ``text``, whose control tokens are encoded as plain text."""
        pieces = self.control.split(text.translate(MARKERS))  # text, token, text, ..., text
        pieces[0] = before + pieces[0]
        pieces[-1] += after
        ids = self._encode(pieces[0])
        for index, piece in enumerate(pieces[1:], start=1):
            if piece:
                ids += self._after_newline(self._plain if index % 2 else self._encode, piece)
        return ids

    def _after_newline(self, encode, piece: str) -> list[int]:
        """A piece from the middle of a text, encoded after a line break that is
        then dropped (as transformers does, for tokenizers that treat a text's
        start differently)."""
        ids = encode("\n" + piece)
        count = len(self.newline)
        return ids[count:] if ids[:count] == self.newline else encode(piece)

    def _encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def _plain(self, text: str) -> list[int]:
        """``text`` through the tokenizer without its added tokens."""
        tokenizer = self.tokenizer
        if tokenizer.normalizer is not None:
            text = tokenizer.normalizer.normalize_str(text)
        words = [text]
        if tokenizer.pre_tokenizer is not None:
            words = [word for word, _ in tokenizer.pre_tokenizer.pre_tokenize_str(text)]
        return [token.id for word in words for token in tokenizer.model.tokenize(word)]
