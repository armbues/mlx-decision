"""Nemotron 3.5 Decision on MLX against the release's own code.

``nemotron/reference.json`` is written by ``scripts/make_nemotron_reference.py``:
the release's ``prepare_decisions`` with its real tokenizer (the token ids of
every question), and the option logits of its model on the tiny random
weights of ``tiny_models.write_nemotron`` in both shapes (CPU, float32). The
tests need the release's small files in the Hugging Face cache (the script
fetches them) and skip otherwise.
"""

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import mlx.core as mx
import pytest

import mlx_decision
from mlx_decision.errors import DecisionError
from mlx_decision.registry import pinned_revision
from mlx_decision.types import parse_request
from tiny_models import NEMOTRON_SHAPES, write_nemotron

HERE = Path(__file__).parent
FILES = (
    "requests.json",
    "marker/requests.json",
    "pplx/v1.2-requests.json",
    "pplx/v1.3-requests.json",
    "nemotron/requests.json",
)
REQUESTS = {case["id"]: case for file in FILES for case in json.loads((HERE / file).read_text())}
FIXTURE = json.loads((HERE / "nemotron" / "reference.json").read_text())
REFERENCE = FIXTURE["results"]
BF16_FILE = HERE / "nemotron" / "reference-bf16.json"
UNNAMED = "instructions is required"  # the release's refusal of a missing field
READ = [case_id for case_id, result in REFERENCE.items() if "refused" not in result]
ANSWERED = [case_id for case_id in READ if "answers" in REFERENCE[case_id]]
# 23,505 tokens: past the 16,384 positions where the queries' scale starts to grow.
LONG = "ledger_18k_truncated"
READINGS = ("accuracy", "throughput")
TOLERANCE = 1e-4


@pytest.fixture(scope="module")
def release() -> Path:
    """The release's small files in the Hugging Face cache; skips without them."""
    from huggingface_hub import snapshot_download

    meta = FIXTURE["meta"]["release"]
    try:
        path = Path(
            snapshot_download(
                meta["repo_id"],
                revision=meta["revision"],
                ignore_patterns=["*.safetensors"],
                local_files_only=True,
            )
        )
    except Exception:
        pytest.skip("Nemotron's files not cached (make_nemotron_reference.py fetches them)")
    if not (path / "tokenizer.json").exists():
        pytest.skip("Nemotron's files incomplete in the cache")
    return path


@pytest.fixture(scope="module")
def models(release, tmp_path_factory):
    folder = tmp_path_factory.mktemp("nemotron")
    written = {
        shape: write_nemotron(folder / shape, release, FIXTURE["meta"]["seed"], shape)
        for shape in NEMOTRON_SHAPES
    }
    return {
        (shape, reading): mlx_decision.load(path, reading=reading)
        for shape, path in written.items()
        for reading in READINGS
    }


@pytest.fixture
def limited(models, monkeypatch):
    """The ``release`` model at a request's input limit."""

    def at(limit: int):
        model = models["release", "accuracy"]
        caps = replace(model.backend.capabilities, max_input_tokens=limit)
        monkeypatch.setattr(model.backend, "capabilities", caps)
        return model

    return at


def request(case_id: str):
    case = REQUESTS[case_id]
    return parse_request(
        {key: case[key] for key in ("state", "questions", "images") if key in case}
    )


def unasked(case_id: str) -> list[str]:
    """The questions without instructions, which mlx-decision asks by their id:
    the release refuses a missing field and writes null and "" as they are."""
    questions = REQUESTS[case_id]["questions"]
    return [name for name, q in questions.items() if q.get("instructions") in (None, "")]


def digest(ids: list[int]) -> str:
    return hashlib.sha256(json.dumps(ids).encode()).hexdigest()


def softmax(logits: list[float]) -> list[float]:
    return mx.softmax(mx.array(logits), stream=mx.cpu).tolist()


def test_the_fixture_covers_every_request():
    assert set(REFERENCE) == set(REQUESTS)
    assert len(READ) == 109 and len(ANSWERED) == 96 and LONG in ANSWERED


def test_the_layouts_are_the_releases_names():
    from mlx_decision.models.nemotron.model import reading_of

    layouts = FIXTURE["meta"]["layouts"]
    assert {reading: reading_of(name) for reading, name in layouts.items()} == {
        reading: reading for reading in READINGS
    }


def test_the_release_is_the_one_the_registry_pins():
    meta = FIXTURE["meta"]["release"]
    assert pinned_revision(meta["repo_id"]) == meta["revision"]


@pytest.mark.parametrize("case_id", READ)
def test_tokens_equal_the_release(limited, case_id):
    """The state part and every question's sequence, token for token."""
    expected = REFERENCE[case_id]
    backend = limited(expected["limit"]).backend
    body = request(case_id)
    state = backend.state_ids(body.state)
    assert len(state) == expected["state"]["tokens"]
    assert digest(state) == expected["state"]["ids_sha256"]
    encoded = backend.encode(body)
    for question, entry in zip(encoded, expected["questions"], strict=True):
        name = entry["question"]
        assert question.question_id == name
        ids = question.input_ids
        if name in unasked(case_id):  # as the release writes it, without the id
            assert ids != state + backend.question_ids(body.questions[name])
            ids = state + backend.question_ids(body.questions[name])
        assert ids[: len(state)] == state
        if "ids" in entry:
            assert ids[len(state) :] == entry["ids"], name
        assert digest(ids) == entry["ids_sha256"], name
        assert len(ids) == entry["tokens"]


@pytest.mark.parametrize("case_id", [c for c, r in REFERENCE.items() if "refused" in r])
def test_what_the_release_refuses_is_refused(limited, case_id):
    """But for a missing instructions field, where the question's id is asked."""
    expected = REFERENCE[case_id]
    model = limited(expected.get("limit", 32768))
    # single_option_choice also has a choice of one option.
    if UNNAMED in expected["refused"] and case_id != "single_option_choice":
        named = request(case_id)
        for name in unasked(case_id):
            named.questions[name].instructions = name
        assert unasked(case_id)
        assert model.decide_request(request(case_id)) == model.decide_request(named)
        return
    with pytest.raises(DecisionError):
        model.decide_request(request(case_id))


@pytest.mark.parametrize(
    ("shape", "reading", "case_id"),
    [
        (shape, reading, case_id)
        for shape in NEMOTRON_SHAPES
        for reading in READINGS
        for case_id in ANSWERED
        # The long one in the release's shape only (15 s).
        if not unasked(case_id) and (shape, case_id) != ("early", LONG)
    ],
)
def test_tiny_models_answer_as_the_release(models, shape, reading, case_id):
    """The whole path in both layouts: prompt, tokenizer, pass, readout. The
    release packs a throughput request into one sequence, or over a limit
    into one per question."""
    expected = REFERENCE[case_id]
    with mx.stream(mx.cpu):
        result = models[shape, reading].decide_request(request(case_id))
    assert result.usage.input_tokens == expected["input_tokens"][reading]
    logits = expected["answers"][shape][reading]
    assert list(result.answers) == list(logits)
    for question_id, answer in result.answers.items():
        reference = softmax(logits[question_id])
        if answer.type == "noul":
            assert answer.noul == pytest.approx(reference[1], abs=TOLERANCE)
        else:
            values = list(answer.probabilities.values())
            assert values == pytest.approx(reference, abs=TOLERANCE), question_id


@pytest.mark.slow
@pytest.mark.weights
@pytest.mark.parametrize("reading", READINGS)
def test_bf16_answers_as_the_release(reading):
    """About 5 min for accuracy and 2.5 for throughput on the M2 Ultra: the
    release folder in bf16 answers the requests of the bf16 reference up to
    4,096 tokens a question, and one past 16,384, as the release's code does in
    bf16 on MPS.

    Measured 2026-12-22 on the M2 Ultra over the whole reference (109 requests,
    338 questions, up to 24,336 tokens): accuracy max 0.031
    (nem_over_1024_options.q10), mean 0.0007; throughput max 0.037
    (nem_option_descriptions.kinds), mean 0.0008; past 16,384 tokens within
    0.015. In each, one top answer changed, an exact tie in the release's.
    """
    import os

    from test_parity import MARGIN, MEAN_TOLERANCE

    BF16_TOLERANCE = 0.04

    root = os.environ.get("MLX_DECISION_MODELS")
    path = Path(root) / "nemotron-3.5-decision-8b" if root else None
    if path is None or not path.is_dir():
        pytest.skip("no nemotron-3.5-decision-8b in MLX_DECISION_MODELS")
    if not BF16_FILE.exists():
        pytest.skip("no reference-bf16.json (scripts/make_nemotron_reference.py --model)")
    reference = json.loads(BF16_FILE.read_text())["results"]
    model = mlx_decision.load(path, reading=reading)
    differences, worst, decided_flips = [], (0.0, None), []
    for case_id, expected in reference.items():
        # Questions without instructions are asked by their id here. No question
        # sees another in either layout, so the rest are read as before.
        body = request(case_id)
        body.questions = {q: body.questions[q] for q in body.questions if q not in unasked(case_id)}
        longest = max(question["tokens"] for question in expected["questions"])
        if not body.questions or (longest > 4096 and case_id != LONG):
            continue
        result = model.decide_request(body)
        for question_id, answer in result.answers.items():
            if answer.type == "noul":
                got = [1 - answer.noul, answer.noul]
            else:
                got = list(answer.probabilities.values())
            want = softmax(expected["answers"][reading][question_id])
            pairs = list(zip(got, want, strict=True))
            differences += [abs(a - b) for a, b in pairs]
            worst = max(worst, (max(abs(a - b) for a, b in pairs), f"{case_id}.{question_id}"))
            first, second = sorted(want, reverse=True)[:2]
            if first - second > MARGIN and got.index(max(got)) != want.index(first):
                decided_flips.append(f"{case_id}.{question_id}")
    mean = sum(differences) / len(differences)
    assert worst[0] <= BF16_TOLERANCE, f"max |dp| {worst[0]:.4f} at {worst[1]}"
    assert mean <= MEAN_TOLERANCE, f"mean |dp| {mean:.5f}"
    assert not decided_flips
