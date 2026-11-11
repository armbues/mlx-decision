"""GLiDE on MLX against the releases' own code, on the parity set.

``glide/reference.json`` is written by ``scripts/make_glide_reference.py``:
the release's prompt text and token ids for every question (its real
tokenizer) and the answers of the tiny random models of
``tiny_models.write_glide`` in the 0.8B and 9B shapes (CPU, float32; the 9B
shape with its midloop, and its last hidden state). The prompt tests need
the 0.8B release's small files in the Hugging Face cache (the script fetches
them) and skip otherwise; the tiny-model tests feed the stored ids and
always run.

The model runs on the CPU here: on the GPU, float32 matmuls use TF32, which
moves the tiny models' probabilities by up to about 1e-3.
"""

import hashlib
import json
from pathlib import Path

import mlx.core as mx
import pytest

import mlx_decision
from mlx_decision.backbones.qwen3_5.tokenizer import QWEN2_PRETOKENIZE_REGEX, load_tokenizer
from mlx_decision.errors import DecisionError
from mlx_decision.models.glide.model import PRESET
from mlx_decision.models.glide.prompt import render
from mlx_decision.models.letter import LetterBackend, read_decision_config
from mlx_decision.models.readout import read_out
from mlx_decision.types import parse_request
from tiny_models import write_glide

HERE = Path(__file__).parent
CASES = [c for c in json.loads((HERE / "requests.json").read_text()) if not c.get("images")]
CASES += json.loads((HERE / "marker" / "requests.json").read_text())
CASES += json.loads((HERE / "glide" / "requests.json").read_text())
REQUESTS = {case["id"]: case for case in CASES}
FIXTURE = json.loads((HERE / "glide" / "reference.json").read_text())
REFERENCE = FIXTURE["results"]
CASE_IDS = [case["id"] for case in CASES]
# Requests the release answers and mlx-decision refuses, as the Jev API does
# (D267): score criteria as an object keyed by level, a single score level.
REFUSED_HERE = {
    "glide_score_object_keyed": "score criteria must be a list",
    "glide_score_object_unordered": "score criteria must be a list",
    "glide_score_one_level": "a score needs at least two levels",
}
# An explicit null ``instructions``: the release writes ``null``, mlx-decision
# nothing, as for a missing one (D267).
NULL_INSTRUCTIONS = "glide_instructions_null"
ANSWERED = [c for c in CASE_IDS if c not in REFUSED_HERE]
# Largest allowed difference of any probability against the reference (CPU,
# float32) and of the last hidden state (values up to about 5).
TOLERANCE = 1e-5
HIDDEN_TOLERANCE = 1e-4
END_TO_END = [
    "ticket",
    "glide_three_of_each",
    "glide_description_equals_key",
    "glide_noul_scalar_criteria",
    "glide_state_mixed_json",
    "glide_trailing_whitespace",
    "special_tokens_in_state",
    "lang_ar",
    "lang_hi",
]


@pytest.fixture(scope="module")
def release() -> Path:
    from huggingface_hub import snapshot_download

    meta = FIXTURE["meta"]["releases"]["0.8b"]
    try:
        path = Path(
            snapshot_download(
                meta["repo_id"],
                revision=meta["revision"],
                allow_patterns=["*.json", "*.jinja", "glide/*.py", "LICENSE", "NOTICE"],
                local_files_only=True,
            )
        )
    except Exception:
        pytest.skip("GLiDE release files not cached (scripts/make_glide_reference.py fetches them)")
    if not all((path / name).exists() for name in ("tokenizer.json", "decision_config.json")):
        pytest.skip("GLiDE release files incomplete in the cache")
    return path


@pytest.fixture(scope="module")
def encoder(release) -> LetterBackend:
    """A backend without weights: enough to render and tokenize."""
    codes, temperature, _ = read_decision_config(release)
    tokenizer = load_tokenizer(release, QWEN2_PRETOKENIZE_REGEX)
    return LetterBackend("tokens", None, None, tokenizer, codes, temperature, PRESET, None)


def request(case_id: str):
    case = REQUESTS[case_id]
    return parse_request({"state": case["state"], "questions": case["questions"]})


def digest(value) -> str:
    data = value.encode() if isinstance(value, str) else json.dumps(value).encode()
    return hashlib.sha256(data).hexdigest()


def test_codes_are_the_releases(release):
    codes, temperature, causal = read_decision_config(release)
    assert len(codes) == 255 and codes[:3] == ["A", "B", "C"] and codes[26] == "AA"
    assert (temperature, causal) == (1.0, False)


@pytest.mark.parametrize("case_id", ANSWERED)
def test_prompts_equal_the_releases(encoder, case_id):
    """Prompt text and token ids as the release makes them; what it refuses
    (over 255 options, or over its limit) mlx-decision refuses too."""
    body = request(case_id)
    for question_id, question in body.questions.items():
        expected = REFERENCE[case_id][question_id]
        if "tokens" not in expected:  # refused while preparing: options
            with pytest.raises(DecisionError, match="at most 255 options") as error:
                render(body.state, question, encoder.codes, where=f"questions.{question_id}")
            assert error.value.param == f"questions.{question_id}.criteria"
            continue
        text = render(body.state, question, encoder.codes)
        if case_id == NULL_INSTRUCTIONS:
            assert expected["prompt"] == text.replace("Question: \n", "Question: null\n")
            continue
        if "prompt" in expected:
            assert text == expected["prompt"]
        else:
            assert digest(text) == expected["prompt_sha256"]
        ids = encoder.tokenizer.encode(text, add_special_tokens=False).ids
        assert len(ids) == expected["tokens"] and digest(ids) == expected["ids_sha256"]
        assert encoder.preset.options(question)[0] == expected["keys"]
        single = parse_request({"state": body.state, "questions": {question_id: question}})
        if "refused" in expected:  # over the release's limit, and over ours
            with pytest.raises(DecisionError, match="input is not cut"):
                encoder.encode(single)
        else:
            assert encoder.encode(single)[0].input_ids == ids


@pytest.mark.parametrize("case_id", sorted(REFUSED_HERE))
def test_refuses_what_jev_refuses(case_id):
    with pytest.raises(DecisionError, match=REFUSED_HERE[case_id]):
        request(case_id)


def answered():
    """A sample of the questions the tiny models answered in the reference: the
    first question of each request up to 1,024 tokens, the 255-option and
    255-level ones, and the shortest and the longest question over 1,024
    tokens (up to 4,096). About 0.1 s a short question on the CPU, 2 s a long
    one; the prompt tests cover every question's ids."""
    short, long = [], []
    for case_id in CASE_IDS:
        entries = REFERENCE[case_id]
        entries = entries.get("release", entries)
        first = True
        for question_id, expected in entries.items():
            if not isinstance(expected, dict) or "tiny" not in expected:
                continue
            item = (case_id, question_id, expected)
            if len(expected["keys"]) == 255:
                short.append(item)
            elif expected["tokens"] > 1024:
                long.append(item)
            elif first:
                short.append(item)
            first = False
    long.sort(key=lambda item: item[2]["tokens"])
    return short + [long[0], long[-1]]


@pytest.fixture(scope="module", params=["0.8b", "9b"])
def tiny(request, tmp_path_factory):
    shape = request.param
    folder = write_glide(tmp_path_factory.mktemp("glide") / f"tiny-{shape}", shape)
    return shape, mlx_decision.load(folder)


def test_tiny_models_answer_as_the_release(tiny):
    """Both shapes from the release's token ids. The 9B shape's last hidden
    state, the readout's input, is the one the release's midloop
    (``RecurrentTextModel``) computes."""
    shape, model = tiny
    backend = model.backend
    assert model.info()["family"] == "glide"
    midloop = backend.backbone.language_model.model.midloop
    assert (midloop and midloop.passes) == (2 if shape == "9b" else None)
    checked = 0
    for case_id, question_id, expected in answered():
        count = len(expected["keys"])
        with mx.stream(mx.cpu):
            hidden = backend.last_hidden(expected["ids"])
            values = read_out(backend.question_features(expected["keys"], hidden))
        where = f"{shape} {case_id}.{question_id}"
        reference = expected["tiny"][shape]
        error = max(abs(a - b) for a, b in zip(values, reference["probabilities"], strict=True))
        assert len(values) == count and error < TOLERANCE, f"{where}: {error:.2e}"
        if shape == "9b":
            pairs = zip(hidden.tolist(), reference["hidden"], strict=True)
            error = max(abs(a - b) for a, b in pairs)
            assert error < HIDDEN_TOLERANCE, f"{where} hidden: {error:.2e}"
        checked += 1
    assert checked > 100


@pytest.fixture(scope="module")
def tiny_with_tokenizer(release, tmp_path_factory):
    folder = write_glide(tmp_path_factory.mktemp("glide") / "tiny-9b", "9b", files_from=release)
    return mlx_decision.load(folder)


@pytest.mark.parametrize("case_id", END_TO_END)
def test_tiny_model_end_to_end(tiny_with_tokenizer, case_id):
    """The whole path: prompt, real tokenizer, midloop, passes, answers."""
    with mx.stream(mx.cpu):
        result = tiny_with_tokenizer.decide_request(request(case_id))
    assert not result.truncated
    tokens = 0
    for question_id, answer in result.answers.items():
        expected = REFERENCE[case_id][question_id]
        tokens += expected["tokens"]
        reference = expected["tiny"]["9b"]["probabilities"]
        if answer.type == "noul":
            assert answer.noul == pytest.approx(reference[0], abs=TOLERANCE)
        else:
            assert list(answer.probabilities) == expected["keys"]
            assert list(answer.probabilities.values()) == pytest.approx(reference, abs=TOLERANCE)
    assert result.usage.input_tokens == tokens
