"""d3.1-nano (``prefix_bidir``) on MLX against the release's own runtime, on the parity set.

``d3/reference-d3.1.json`` is written by ``scripts/make_d31_reference.py``:
per request the release's state block (its token count and digest), every
question's prompt and block, the image grids, the input tokens it counts,
and the answers of the tiny random model of ``tiny_models.write_d3`` with
d3.1-nano's small files (CPU, float32) from the release's default path:
the state block once, each question's block on it. The token tests need
the release's small files in the Hugging Face cache (the script fetches
them) and skip otherwise; the tiny-model tests feed the stored ids and
always run.

The model runs on the CPU here: on the GPU, float32 matmuls use TF32, which
moves the tiny model's probabilities by up to about 1e-3.
"""

import hashlib
import json
from pathlib import Path

import mlx.core as mx
import pytest
from parity_images import open_image

import mlx_decision
from mlx_decision.backbones.qwen3_5.tokenizer import load_tokenizer
from mlx_decision.errors import DecisionError
from mlx_decision.models.d3.model import INPUT_TOKEN_LIMIT, MODES, PRESET
from mlx_decision.models.d3.prefix_bidir import PrefixBidirBackend
from mlx_decision.models.letter import read_decision_config
from mlx_decision.models.qwen import count_image_tokens, open_images, prepare
from mlx_decision.models.readout import read_out
from mlx_decision.models.state_once import continued, question_batches, state_cache
from mlx_decision.types import parse_request
from tiny_models import write_d3

HERE = Path(__file__).parent
CASES = []
for name in ("requests.json", "marker/requests.json", "d3/requests.json", "d3/d3.1-requests.json"):
    CASES += json.loads((HERE / name).read_text())
REQUESTS = {case["id"]: case for case in CASES}
FIXTURE = json.loads((HERE / "d3" / "reference-d3.1.json").read_text())
REFERENCE = FIXTURE["results"]
CASE_IDS = [case["id"] for case in CASES]
# Largest allowed difference of any probability against the reference (CPU,
# float32).
TOLERANCE = 1e-5
# For the full path with the real tokenizer: the state block's end in each
# shape (straddled by whitespace, a newline, an emoji), many questions, images.
END_TO_END = [
    "ticket",
    "japanese",
    "number_state",
    "empty_string_state",
    "d3_null_state",
    "d3_whitespace_state",
    "whitespace_and_newlines",
    "d31_state_ends_with_period",
    "d31_state_ends_with_newline",
    "d31_state_trailing_spaces",
    "d31_state_ends_with_emoji",
    "d31_json_state",
    "d31_nine_questions",
    "d31_255_options_with_others",
    "d31_questions_of_different_lengths",
    "d31_image_state_ends_with_period",
    "d31_image_empty_state",
    "image_three",
    "image_no_state_text",
]


@pytest.fixture(scope="module")
def release() -> Path:
    from huggingface_hub import snapshot_download

    meta = FIXTURE["meta"]
    try:
        path = Path(
            snapshot_download(
                meta["repo_id"],
                revision=meta["revision"],
                allow_patterns=["*.json", "*.py", "*.jinja", "LICENSE", "NOTICE"],
                local_files_only=True,
            )
        )
    except Exception:
        pytest.skip(
            "d3.1-nano release files not cached (scripts/make_d31_reference.py fetches them)"
        )
    if not all((path / name).exists() for name in ("tokenizer.json", "decision_config.json")):
        pytest.skip("d3.1-nano release files incomplete in the cache")
    return path


@pytest.fixture(scope="module")
def encoder(release) -> PrefixBidirBackend:
    """A backend without weights: enough to tokenize and prepare images."""
    codes, temperature, _ = read_decision_config(release, modes=MODES)
    tokenizer = load_tokenizer(release, PRESET.pretokenize)
    return PrefixBidirBackend(
        "tokens", None, None, tokenizer, codes, temperature, PRESET, INPUT_TOKEN_LIMIT, release
    )


def request(case_id: str):
    case = REQUESTS[case_id]
    body = {"state": case["state"], "questions": case["questions"]}
    if case.get("images"):
        body["images"] = [open_image(spec) for spec in case["images"]]
    return parse_request(body)


def digest(ids: list[int]) -> str:
    return hashlib.sha256(json.dumps(ids).encode()).hexdigest()


def test_the_release_is_prefix_bidir(release):
    config = json.loads((release / "decision_config.json").read_text())
    assert config["attention_mode"] == FIXTURE["meta"]["attention_mode"] == "prefix_bidir"
    codes, temperature, causal = read_decision_config(release, modes=MODES)
    assert len(codes) == 255 and (temperature, causal) == (1.0, False)


def refused_questions(case_id: str) -> set[str]:
    return {q for q, e in REFERENCE[case_id].get("questions", {}).items() if "refused" in e}


@pytest.mark.parametrize("case_id", CASE_IDS)
def test_blocks_equal_the_release(encoder, case_id):
    """The state block and every question's block as the release splits them."""
    expected = REFERENCE[case_id]
    if "refused" in expected:
        # Refused by the wire format (a score level that is not text).
        with pytest.raises(DecisionError):
            request(case_id)
        return
    body = request(case_id)
    for question_id in refused_questions(case_id):
        # The release refuses these questions and answers the rest; mlx-decision
        # refuses them too (d3's parity test checks how), so they are left out.
        body.questions.pop(question_id)
    if not body.questions:
        return
    config = encoder.image_config()
    opened = open_images(body.images or [])
    counts = [count_image_tokens(image, index, config) for index, image in opened]
    grids = [list(prepare(image, index, config).grid) for index, image in opened]
    split = encoder.encode(body, counts)
    assert len(split.state) == expected["state_tokens"]
    assert digest(split.state) == expected["state_sha256"]
    if "state_ids" in expected:
        assert split.state == expected["state_ids"]
    assert grids == expected.get("image_grids", [])
    for block in split.blocks:
        reference = expected["questions"][block.question_id]
        ids = split.state + block.input_ids
        assert len(ids) == reference["tokens"], block.question_id
        assert digest(ids) == reference["ids_sha256"], block.question_id
        assert len(block.option_ids) == reference["options"]
        if "block_ids" in reference:
            assert block.input_ids == reference["block_ids"], block.question_id
    if "input_tokens" in expected:
        assert split.input_tokens == expected["input_tokens"]


@pytest.mark.parametrize(
    ("case_id", "token"),
    [("d31_state_ends_with_newline", "\n\n\n"), ("d31_state_trailing_spaces", "   \n\n")],
)
def test_a_straddling_token_belongs_to_the_question(encoder, case_id, token):
    """A state ending in whitespace merges with the question's ``\\n\\n``: that
    token is the first of every question's block, not the state's last."""
    split = encoder.encode(request(case_id))
    state = REQUESTS[case_id]["state"]
    assert not encoder.tokenizer.decode(split.state[-1:]).endswith(state[-1])
    for block in split.blocks:
        assert encoder.tokenizer.decode(block.input_ids[:1]) == token


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    return mlx_decision.load(
        write_d3(tmp_path_factory.mktemp("d31") / "tiny-d31", prefix_bidir=True)
    )


def text_cases():
    """Answered requests without images (their ids are stored)."""
    for case_id in CASE_IDS:
        expected = REFERENCE[case_id]
        if (
            "state_ids" in expected
            and "input_tokens" in expected
            and not REQUESTS[case_id].get("images")
        ):
            yield case_id, expected


def test_tiny_model_answers_as_the_release(tiny):
    """The state block once and the question blocks on its cache, from the stored ids."""
    backend = tiny.backend
    assert isinstance(backend, PrefixBidirBackend)
    checked = 0
    for case_id, expected in text_cases():
        state = expected["state_ids"]
        answered = [(q, e) for q, e in expected["questions"].items() if "probabilities" in e]
        blocks = [e["block_ids"] for _, e in answered]
        with mx.stream(mx.cpu):
            cache = state_cache(backend.backbone, state)
            batches = question_batches(len(state), [len(b) for b in blocks], 32768)
            hidden = continued(backend.backbone, cache, len(state), blocks, batches)
        for (question_id, entry), last in zip(answered, hidden, strict=True):
            option_ids = [str(i) for i in range(entry["options"])]
            with mx.stream(mx.cpu):
                values = read_out(backend.question_features(option_ids, last))
            error = max(abs(a - b) for a, b in zip(values, entry["probabilities"], strict=True))
            assert error < TOLERANCE, f"{case_id}.{question_id}: {error:.2e}"
            checked += 1
    assert checked > 200


def test_the_state_once_pass_equals_one_pass_per_question_with_the_block_mask(tiny):
    """What the state's pass and its continuation compute, one sequence with
    the state as its first block computes too (the release's reference path)."""
    backend = tiny.backend
    worst, checked = 0.0, 0
    for _, expected in text_cases():
        state = expected["state_ids"]
        answered = [e for e in expected["questions"].values() if "probabilities" in e]
        for entry in answered[:3]:
            ids = state + entry["block_ids"]
            with mx.stream(mx.cpu):
                hidden = backend.backbone(mx.array(ids)[None], first_block=mx.array([len(state)]))[
                    0, -1
                ].astype(mx.float32)
                option_ids = [str(i) for i in range(entry["options"])]
                values = read_out(backend.question_features(option_ids, hidden))
            worst = max(
                worst, max(abs(a - b) for a, b in zip(values, entry["probabilities"], strict=True))
            )
            checked += 1
    assert worst < TOLERANCE and checked > 150


@pytest.fixture(scope="module")
def tiny_with_tokenizer(release, tmp_path_factory):
    folder = write_d3(tmp_path_factory.mktemp("d31") / "tiny-d31", files_from=release)
    return mlx_decision.load(folder)


@pytest.mark.parametrize("case_id", END_TO_END)
def test_tiny_model_end_to_end(tiny_with_tokenizer, case_id):
    """The whole path: prompt, real tokenizer, images, the state once, answers."""
    expected = REFERENCE[case_id]
    with mx.stream(mx.cpu):
        result = tiny_with_tokenizer.decide_request(request(case_id))
    assert not result.truncated
    for question_id, answer in result.answers.items():
        reference = expected["questions"][question_id]["probabilities"]
        if answer.type == "noul":
            assert answer.noul == pytest.approx(reference[1], abs=TOLERANCE)
        else:
            assert list(answer.probabilities.values()) == pytest.approx(reference, abs=TOLERANCE)
    assert result.usage.input_tokens == expected["input_tokens"]


BF16_FILE = HERE / "d3" / "reference-d3.1-bf16.json"


def test_the_bf16_reference_is_for_the_same_prompts():
    """The real-weight reference's prompts are the tiny reference's (same tokenizer)."""
    if not BF16_FILE.exists():
        pytest.skip("no reference-d3.1-bf16.json (scripts/make_d31_reference.py --model)")
    bf16 = json.loads(BF16_FILE.read_text())
    assert bf16["meta"]["revision"] == FIXTURE["meta"]["revision"]
    assert bf16["meta"]["dtype"] == "torch.bfloat16"
    assert bf16["meta"]["path"] == "state-once"
    for case_id, expected in bf16["results"].items():
        tiny = REFERENCE[case_id]
        assert expected["state_sha256"] == tiny["state_sha256"], case_id
        for question_id, entry in expected["questions"].items():
            reference = tiny["questions"][question_id]
            assert entry.get("ids_sha256") == reference.get("ids_sha256"), case_id
            assert ("probabilities" in entry) == ("refused" not in entry), case_id


@pytest.mark.slow
@pytest.mark.weights
def test_bf16_answers_as_the_release():
    """About 25 s on the M2 Ultra: the release folder (d3.1-nano, bf16)
    answers the requests of the bf16 reference (every prompt up to 4,096
    tokens, 109 requests, 257 questions) as the release's default path (the
    state once) does in bf16 on MPS.

    Measured 2026-12-03 on the M2 Ultra: max 0.018 (review_mixed.sentiment),
    mean 0.0010, no changed top answers; the release's own run repeats its
    numbers exactly. The other families' 0.04.
    """
    import os

    from test_parity import MARGIN, MEAN_TOLERANCE

    BF16_TOLERANCE = 0.04

    root = os.environ.get("MLX_DECISION_MODELS")
    path = Path(root) / "d3.1-nano" if root else None
    if path is None or not path.is_dir():
        pytest.skip("no d3.1-nano in MLX_DECISION_MODELS")
    if not BF16_FILE.exists():
        pytest.skip("no reference-d3.1-bf16.json (scripts/make_d31_reference.py --model)")
    reference = json.loads(BF16_FILE.read_text())["results"]
    model = mlx_decision.load(path)
    differences, worst, decided_flips = [], (0.0, None), []
    for case_id, expected in reference.items():
        # Questions the release refuses are left out (the token test checks them).
        answered = {q: e for q, e in expected["questions"].items() if "refused" not in e}
        body = request(case_id)
        body.questions = {q: body.questions[q] for q in answered}
        result = model.decide_request(body)
        assert result.usage.input_tokens == expected["input_tokens"], case_id
        for question_id, entry in answered.items():
            answer = result.answers[question_id]
            if answer.type == "noul":
                got = [1 - answer.noul, answer.noul]
            else:
                got = list(answer.probabilities.values())
            want = entry["probabilities"]
            pairs = list(zip(got, want, strict=True))
            differences += [abs(a - b) for a, b in pairs]
            worst = max(worst, (max(abs(a - b) for a, b in pairs), f"{case_id}.{question_id}"))
            first, second = [*sorted(want, reverse=True), 0.0][:2]
            if first - second > MARGIN and got.index(max(got)) != want.index(first):
                decided_flips.append(f"{case_id}.{question_id}")
    mean = sum(differences) / len(differences)
    assert worst[0] <= BF16_TOLERANCE, f"max |dp| {worst[0]:.4f} at {worst[1]}"
    assert mean <= MEAN_TOLERANCE, f"mean |dp| {mean:.5f}"
    assert not decided_flips
