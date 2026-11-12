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
import os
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


# Real weights: ``reference-<size>-bf16.json`` (the script with ``--model``),
# the release's code in bfloat16 on MPS, readout in bfloat16 as it serves.
SIZES = {"0.8b": "GLiDE-0.8B", "2b": "GLiDE-2B", "9b": "GLiDE-9B"}
# Largest difference of any probability and the mean over the set, against the
# release; set from the measured numbers (see the slow test).
BF16_TOLERANCE = {"0.8b": 0.09, "2b": 0.05, "9b": 0.03}
BF16_MEAN_TOLERANCE = 0.0025
# A top answer may change only where the release's own margin is below this,
# or on a question bf16 is known to move that far (below).
BF16_MARGIN = 0.04
# The 0.8B on "written in English?" after 6,070 tokens: the logit gap is -0.21
# (release) and -0.16 (ours) in float32 on the CPU, but bf16 rounding moves
# it to -0.31 / -0.375 (release, MPS / CPU) and +0.01 / -0.03 (ours, GPU /
# CPU), so the top answer flips (2026-11-11).
BF16_SENSITIVE = {"0.8b": {"thread_6k_twenty_questions.n5"}}


def bf16_reference(size: str) -> dict:
    file = HERE / "glide" / f"reference-{size}-bf16.json"
    if not file.exists():
        pytest.skip(f"no {file.name} (scripts/make_glide_reference.py --model)")
    return json.loads(file.read_text())


@pytest.mark.parametrize("size", list(SIZES))
def test_the_bf16_reference_is_for_the_same_prompts(size):
    bf16 = bf16_reference(size)
    assert bf16["meta"]["revision"] == FIXTURE["meta"]["releases"][size]["revision"]
    assert bf16["meta"]["dtype"] == "torch.bfloat16"
    for case_id, expected in bf16["results"].items():
        tiny = REFERENCE[case_id]
        assert ("refused" in expected) == ("release" in tiny), case_id
        if "refused" in expected:
            continue
        for question_id, entry in expected.items():
            assert entry.get("ids_sha256") == tiny[question_id].get("ids_sha256"), case_id


def compare_with_bf16(model, size: str) -> dict:
    """Every answered question of the bf16 reference against ``model``: the
    largest and mean difference and the top answers that changed."""
    reference = bf16_reference(size)["results"]
    differences, worst, flips = [], (0.0, None), []
    for case_id, expected in reference.items():
        if "refused" in expected or case_id == NULL_INSTRUCTIONS:  # another prompt here
            continue
        expected = {q: e for q, e in expected.items() if "probabilities" in e}
        if not expected:
            continue
        body = request(case_id)
        body.questions = {q: body.questions[q] for q in expected}
        result = model.decide_request(body)
        assert result.usage.input_tokens == sum(e["tokens"] for e in expected.values()), case_id
        for question_id, entry in expected.items():
            answer = result.answers[question_id]
            if answer.type == "noul":
                got = [answer.noul, 1 - answer.noul]  # the release's order: true, false
            else:
                got = list(answer.probabilities.values())
            want = entry["probabilities"]
            pairs = list(zip(got, want, strict=True))
            differences += [abs(a - b) for a, b in pairs]
            worst = max(worst, (max(abs(a - b) for a, b in pairs), f"{case_id}.{question_id}"))
            first, second = (sorted(want, reverse=True) + [0.0])[:2]  # one option: no second
            if got.index(max(got)) != want.index(first):
                flips.append((f"{case_id}.{question_id}", round(first - second, 4)))
    return {
        "worst": worst,
        "mean": sum(differences) / len(differences),
        "questions": len(differences),
        "flips": flips,
    }


@pytest.mark.slow
@pytest.mark.weights
@pytest.mark.parametrize("size", list(SIZES))
def test_bf16_answers_as_the_release(size):
    """The release folder in MLX_DECISION_MODELS (bf16) against the release's
    own code on the text set.

    0.8B, measured 2026-11-11 (57 s): max 0.081 (``BF16_SENSITIVE``'s
    question, its top answer flipped), every other question within 0.026;
    mean 0.0018 over 1,370 probabilities. 2B, 2026-11-11 (84 s): max 0.039
    (lang_hi.team), mean 0.0012, no top answer changed. 9B, 2026-11-12
    (503 s, 20.2 GB): max 0.018 (glide_noul_scalar_criteria.q), mean 0.0008,
    no top answer changed.
    """
    root = os.environ.get("MLX_DECISION_MODELS")
    path = Path(root) / SIZES[size] if root else None
    if path is None or not path.is_dir():
        pytest.skip(f"no {SIZES[size]} in MLX_DECISION_MODELS")
    bf16_reference(size)
    found = compare_with_bf16(mlx_decision.load(path), size)
    worst, at = found["worst"]
    assert worst <= BF16_TOLERANCE[size], f"max |dp| {worst:.4f} at {at}"
    assert found["mean"] <= BF16_MEAN_TOLERANCE, f"mean |dp| {found['mean']:.5f}"
    sensitive = BF16_SENSITIVE.get(size, set())
    assert not [n for n, margin in found["flips"] if margin > BF16_MARGIN and n not in sensitive]
