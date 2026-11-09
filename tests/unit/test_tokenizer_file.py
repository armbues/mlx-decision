"""A release's tokenizer is read without the truncation or padding it was saved with."""

from tokenizers import Tokenizer, models, pre_tokenizers

import mlx_decision
from mlx_decision.tokenizer_file import read_tokenizer
from tiny_models import MARKER_WORDS, write_marker

WORDS = ["[PAD]", "[UNK]", "a", "b", "c"]


def test_saved_truncation_and_padding_are_dropped(tmp_path):
    tokenizer = Tokenizer(models.WordLevel({w: i for i, w in enumerate(WORDS)}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.enable_truncation(max_length=3)
    tokenizer.enable_padding(length=8, pad_id=0, pad_token="[PAD]")
    tokenizer.save(str(tmp_path / "tokenizer.json"))
    assert len(Tokenizer.from_file(str(tmp_path / "tokenizer.json")).encode("a b c a b").ids) == 8
    assert read_tokenizer(tmp_path / "tokenizer.json").encode("a b c a b").ids == [2, 3, 4, 2, 3]


def test_a_laya_release_saved_with_truncation_reads_whole_texts(tmp_path):
    # A Laya fine-tune on the Hub saves ``max_length: 48``: every state would be cut.
    plain = write_marker(tmp_path / "plain", "laya")
    cut = write_marker(tmp_path / "cut", "laya")
    file = cut / "tokenizer" / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(file))
    tokenizer.enable_truncation(max_length=2)
    tokenizer.save(str(file))
    state = " ".join(word for word in MARKER_WORDS if word.islower())
    question = {"team": {"type": "choice", "criteria": {"billing": "billing", "other": "other"}}}
    want = mlx_decision.load(plain).decide(state, question)
    got = mlx_decision.load(cut).decide(state, question)
    assert got.usage.input_tokens == want.usage.input_tokens
    assert got.answers["team"].probabilities == want.answers["team"].probabilities
