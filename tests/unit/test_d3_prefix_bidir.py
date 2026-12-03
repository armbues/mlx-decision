"""d3's ``prefix_bidir`` mode (d3.1-nano) on tiny random models: loading,
the state read once, limits, usage and errors."""

import io
import json
import shutil

import mlx.core as mx
import pytest

import mlx_decision
from mlx_decision.errors import DecisionError
from mlx_decision.models.d3 import prefix_bidir
from mlx_decision.models.d3.prefix_bidir import PrefixBidirBackend, state_end, state_tokens
from mlx_decision.models.letter import LetterBackend
from mlx_decision.registry import detect_family
from mlx_decision.types import parse_request
from tiny_models import write_d3, write_pplx

QUESTIONS = {
    "team": {
        "type": "choice",
        "instructions": "billing or technical",
        "criteria": {"billing": "refund", "technical": None},
    },
    "urgency": {"type": "score", "instructions": "now", "criteria": ["low", "mid", "high"]},
    "refund": {"type": "noul", "instructions": "refund"},
}


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    return write_d3(tmp_path_factory.mktemp("d3") / "tiny-d31", prefix_bidir=True)


@pytest.fixture(scope="module")
def model(folder):
    return mlx_decision.load(folder)


def png(width: int, height: int) -> bytes:
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (width, height), (200, 30, 30)).save(buffer, "PNG")
    return buffer.getvalue()


def test_detected_and_loaded(folder, model):
    assert detect_family(folder).name == "d3"
    assert isinstance(model.backend, PrefixBidirBackend)
    info = model.info()
    assert info["max_input_tokens"] == 32768 and not info["truncates_input"]
    assert info["max_score_levels"] == 10


def test_other_d3_folders_keep_the_plain_backend(tmp_path):
    model = mlx_decision.load(write_d3(tmp_path / "tiny-d3"))
    assert type(model.backend) is LetterBackend


def test_an_unknown_mode_is_still_refused(folder, tmp_path):
    copy = tmp_path / "copy"
    shutil.copytree(folder, copy)
    config = json.loads((copy / "decision_config.json").read_text())
    (copy / "decision_config.json").write_text(json.dumps(config | {"attention_mode": "sliding"}))
    with pytest.raises(ValueError, match="unknown attention mode 'sliding'"):
        mlx_decision.load(copy)


def test_pplx_does_not_take_the_mode(tmp_path):
    folder = write_pplx(tmp_path / "pplx")
    config = json.loads((folder / "decision_config.json").read_text())
    (folder / "decision_config.json").write_text(
        json.dumps(config | {"attention_mode": "prefix_bidir"})
    )
    with pytest.raises(ValueError, match="unknown attention mode 'prefix_bidir'"):
        mlx_decision.load(folder)


def test_the_state_runs_once_per_request(model, monkeypatch):
    calls = []
    original = prefix_bidir.state_cache
    monkeypatch.setattr(
        prefix_bidir, "state_cache", lambda *a, **k: calls.append(1) or original(*a, **k)
    )
    result = model.decide("please refund", QUESTIONS)
    assert len(calls) == 1
    assert list(result.answers) == list(QUESTIONS)
    split = model.backend.encode(parse_request({"state": "please refund", "questions": QUESTIONS}))
    # The state block once, then each question's block.
    assert result.usage.input_tokens == split.input_tokens
    assert split.input_tokens == len(split.state) + sum(len(b.input_ids) for b in split.blocks)


# Comparisons between passes of other shapes run on the CPU: on the GPU,
# float32 matmuls use TF32, which moves the tiny model's answers by about 1e-5.


def test_questions_do_not_see_each_other(model):
    with mx.stream(mx.cpu):
        alone = model.decide("please refund", {"refund": QUESTIONS["refund"]})
        together = model.decide("please refund", QUESTIONS)
    assert alone.answers["refund"].noul == pytest.approx(together.answers["refund"].noul, abs=1e-5)


def test_batches_do_not_change_the_answers(model, monkeypatch):
    with mx.stream(mx.cpu):
        together = model.decide("please refund", QUESTIONS)
        monkeypatch.setattr(prefix_bidir, "BATCH_TOKENS", 1)  # one block per batch
        one_by_one = model.decide("please refund", QUESTIONS)
    for question_id, answer in together.answers.items():
        other = one_by_one.answers[question_id]
        if answer.type == "noul":
            assert other.noul == pytest.approx(answer.noul, abs=1e-5)
        else:
            assert other.probabilities == pytest.approx(answer.probabilities, abs=1e-5)


def test_the_answers_equal_one_pass_per_question_with_the_block_mask(model):
    """The state's pass and its continuation compute what one sequence with the
    state as its first block computes (the release's reference path)."""
    backend = model.backend
    request = parse_request({"state": "please refund", "questions": QUESTIONS})
    with mx.stream(mx.cpu):
        split, hidden = backend.passes(request)
        for block, last in zip(split.blocks, hidden, strict=True):
            ids = split.state + block.input_ids
            first = mx.array([len(split.state)])
            whole = backend.backbone(mx.array(ids)[None], first_block=first)
            assert mx.allclose(whole[0, -1].astype(mx.float32), last, atol=1e-5)


def test_a_question_over_the_limit_is_refused_before_any_pass(folder, model, monkeypatch):
    short = {"short": QUESTIONS["refund"]}
    split = model.backend.encode(parse_request({"state": "please", "questions": short}))
    limit = split.input_tokens + 5
    limited = mlx_decision.load(folder, max_input_tokens=limit)
    monkeypatch.setattr(prefix_bidir, "state_cache", lambda *_: pytest.fail("ran a pass"))
    questions = {**short, "long": {**QUESTIONS["refund"], "instructions": "refund " * 60}}
    with pytest.raises(DecisionError, match=f"the limit is {limit} and input is not cut") as error:
        limited.decide("please", questions)
    assert error.value.param == "questions.long"


def test_images_sit_in_the_state_block(model):
    question = {"refund": QUESTIONS["refund"]}
    plain = model.decide("please", question).usage.input_tokens
    small = model.decide("please", question, images=[png(10, 10)])
    assert small.usage.input_tokens - plain == 64 + 2
    with mx.stream(mx.cpu):
        both = model.decide("please", QUESTIONS, images=[png(10, 10)])
        alone = model.decide("please", {"team": QUESTIONS["team"]}, images=[png(10, 10)])
    assert both.answers["team"].probabilities == pytest.approx(
        alone.answers["team"].probabilities, abs=1e-5
    )


def test_the_state_ends_where_the_state_text_ends():
    text = "x\nState:\nHello.\n\nQuestion:\nq"
    assert text[: state_end(text, "Hello.")].endswith("State:\nHello.")
    assert state_end("State:\n(empty)\n\nQuestion:\n", None) == len("State:\n(empty)")
    # A token that runs past the end belongs to the question.
    assert state_tokens([(0, 3), (3, 6), (6, 9)], 7) == 2
    with pytest.raises(ValueError, match="no state"):
        state_end("Question only", "Hello")


def test_a_converted_copy_keeps_the_mode(folder, tmp_path):
    from mlx_decision.convert import convert

    out = convert(folder, tmp_path / "copy")
    copy = mlx_decision.load(out)
    assert isinstance(copy.backend, PrefixBidirBackend)
    assert copy.decide("please refund", QUESTIONS).answers == (
        mlx_decision.load(folder).decide("please refund", QUESTIONS).answers
    )
    eight = mlx_decision.load(convert(folder, tmp_path / "q8", bits=8))
    assert isinstance(eight.backend, PrefixBidirBackend)
    assert eight.info()["precision"] == "8-bit"
