"""H2O-Lightning v2.0 on MLX against the release's own serving code, on the parity set.

``h2o/reference-v2.0.json`` is written by ``scripts/make_h2o2_reference.py``:
v2.0's shim in its default mode with transformers in vLLM's place (letter
reads, residual capture, the 1e-12 floor) on the tiny random model of
``tiny_models.write_h2o`` with a random calibration head in the release's
format (CPU, float32). Per question it holds the prompt's token ids, the
residual the head reads, the re-read's prompt, the head's features and z,
and the answer; per request the input tokens. Requests over 4,096 tokens are
not read there, so only their prompts are compared; ``limits`` holds the
prompts of the long requests under a lowered context. The cases are the
parity set and ``h2o/v2.0-requests.json``, written for v2.0's path (the
re-read's gate, wide questions, the "I don't know" rule, a state over the
context). The tests need the release's small files in the Hugging Face cache
(``scripts/make_h2o2_reference.py`` fetches them) and skip otherwise.

The model runs on the CPU here: on the GPU, float32 matmuls use TF32.
"""

import base64
import hashlib
import json
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest
from parity_images import open_image

import mlx_decision
from mlx_decision.backbones.qwen3_5.tokenizer import load_tokenizer
from mlx_decision.errors import DecisionError
from mlx_decision.models.h2o.cygnet import CygnetBackend
from mlx_decision.models.h2o.model import training_tokenizer
from mlx_decision.state_images import lift_images
from mlx_decision.types import parse_request
from tiny_models import write_h2o

HERE = Path(__file__).parent
FIXTURE = json.loads((HERE / "h2o" / "reference-v2.0.json").read_text())
META, RESULTS = FIXTURE["meta"], FIXTURE["results"]
CASES = {}
for name in (
    "requests.json",
    "marker/requests.json",
    "h2o/requests.json",
    "h2o/v2.0-requests.json",
):
    CASES.update({case["id"]: case for case in json.loads((HERE / name).read_text())})
REFUSED = [case_id for case_id, result in RESULTS.items() if "refused" in result]
PROMPTED = [case_id for case_id in RESULTS if case_id not in REFUSED]
# Largest allowed difference of any probability, feature or z against the
# reference (measured: 3.7e-6 over every request read there).
TOLERANCE = 1e-5
# The whole path, one request per kind of step (the rest of the read
# requests take about 90 s more on the CPU; measured within the tolerance).
END_TO_END = [
    "ticket",
    "single_noul_no_instructions",
    "noul_only_true_criterion",
    "choice_null_descriptions",
    "score_object_levels",
    "instructions_object",
    "nested_state",
    "japanese",
    "h2o2_reread_three_types",
    "h2o2_gate_shared_head_once",
    "h2o2_gate_under",
    "h2o2_gate_over",
    "h2o2_gate_over_with_two",
    "h2o2_21_options",
    "h2o2_26_options",
    "h2o2_27_options",
    "h2o2_idk_by_text",
    "h2o2_noul_threshold",
    "h2o2_json_state",
    "h2o2_image_three_types",
    "h2o2_image_two_images",
    "image_dog_claim",
]
IDK = [
    case_id
    for case_id, result in RESULTS.items()
    if "refused" not in result
    and not result.get("not_read")
    and ("idk" in result or case_id.startswith("h2o2_idk"))
]


def release_folder() -> Path:
    from huggingface_hub import snapshot_download

    try:
        path = Path(
            snapshot_download(
                META["repo_id"],
                revision=META["revision"],
                # What the script fetches: a snapshot without them counts as complete.
                ignore_patterns=["*.safetensors", "assets/*", "di_tools/*"],
                local_files_only=True,
            )
        )
    except Exception:
        pytest.skip(
            "H2O v2.0 release files not cached (scripts/make_h2o2_reference.py fetches them)"
        )
    needed = ("tokenizer.json", "serve_config.json", "calhead_4b_yfr.json", "calhead_4b_yfr.npz")
    if not all((path / name).exists() for name in needed):
        pytest.skip("H2O v2.0 release files incomplete in the cache")
    return path


@pytest.fixture(scope="module")
def release() -> Path:
    return release_folder()


@pytest.fixture(scope="module")
def folder(release, tmp_path_factory) -> Path:
    """The tiny model with the release's files and a random head (the reference's)."""
    return write_h2o(tmp_path_factory.mktemp("h2o2") / "tiny-h2o-v2.0", files_from=release)


@pytest.fixture(scope="module")
def tiny(folder):
    return mlx_decision.load(folder)


@pytest.fixture(scope="module")
def tiny_idk(folder):
    return mlx_decision.load(folder, idk_below=META["idk_below"])


def request(case_id: str):
    """The case as a request (a ``state_from`` state repeated), images in its
    state lifted out as ``load`` does."""
    case = CASES[case_id]
    state = case.get("state")
    if source := case.get("state_from"):
        state = "\n\n".join([CASES[source["case"]]["state"]] * source["times"])
    images = [open_image(spec) for spec in case.get("images") or []]
    state, found = lift_images(state, len(images))
    body = {"state": state, "questions": case["questions"]}
    images += [image for image, _ in found]
    if images:
        body["images"] = images
    return parse_request(body)


def digest(ids: list[int]) -> str:
    return hashlib.sha256(json.dumps(ids).encode()).hexdigest()


# The release's tokenizer check (v2.0's ``tokenizer_contract.json``, copied
# unchanged): 24 strings and their ids under the served tokenizer.
CONTRACT = json.loads((HERE / "h2o" / "tokenizer_contract-v2.0.json").read_text())


def test_the_tokenizer_passes_the_release_contract(release):
    """v2.0 is served with Qwen3.5's own split (v1.4.2 with Qwen2's)."""
    tokenizer = load_tokenizer(release)
    for probe in CONTRACT["probes"]:
        assert tokenizer.encode(probe["text"], add_special_tokens=False).ids == probe["ids"]


def test_the_contract_is_for_the_release_tokenizer(release):
    found = hashlib.sha256((release / "tokenizer.json").read_bytes()).hexdigest()
    assert found == CONTRACT["tokenizer_json_sha256"]


def test_qwen2s_split_fails_the_contract(release):
    tokenizer = training_tokenizer(release)
    failed = [
        probe["text"]
        for probe in CONTRACT["probes"]
        if tokenizer.encode(probe["text"], add_special_tokens=False).ids != probe["ids"]
    ]
    assert failed


@pytest.mark.parametrize("case_id", PROMPTED)
def test_prompts_equal_the_release(tiny, case_id):
    """Every question's token ids (images expanded), the input tokens with the
    shared head once, and the state's cut."""
    prompts = tiny.backend.prompts(request(case_id))
    expected = RESULTS[case_id]
    assert prompts.input_tokens == expected["input_tokens"]
    assert [item.question_id for item in prompts.items] == list(expected["questions"])
    for item in prompts.items:
        question = expected["questions"][item.question_id]
        assert len(item.ids) == question["tokens"], item.question_id
        assert digest(item.ids) == question["ids_sha256"], item.question_id
        assert len(item.names) == question["options"]
        assert prompts.cut == bool(question.get("state_cut", False))


@pytest.mark.parametrize("case_id", REFUSED)
def test_refused_as_the_release(tiny, case_id):
    """Yes/no criteria named other than true and false (refused by the wire
    format), five images."""
    with pytest.raises(DecisionError):
        tiny.decide_request(request(case_id))


@pytest.mark.parametrize("limit", [int(limit) for limit in FIXTURE["limits"]])
def test_a_lowered_context_cuts_states_as_the_release(tiny, limit):
    backend = tiny.backend
    lowered = CygnetBackend(
        "lowered", backend.backbone, backend.tokenizer, backend.config, limit, backend.path
    )
    for case_id, questions in FIXTURE["limits"][str(limit)].items():
        prompts = lowered.prompts(request(case_id))
        assert prompts.cut
        for item in prompts.items:
            expected = questions[item.question_id]
            assert len(item.ids) == expected["tokens"], (case_id, item.question_id)
            assert digest(item.ids) == expected["ids_sha256"], (case_id, item.question_id)


def option_values(answer: dict) -> list[float]:
    return [answer["noul"]] if answer["type"] == "noul" else list(answer["probabilities"].values())


def check_trace(trace, expected: dict, answer_key: str = "answer") -> None:
    assert trace.input_tokens == expected["input_tokens"]
    for question_id, question in expected["questions"].items():
        first = trace.first[question_id]
        assert digest(first.ids) == question["ids_sha256"], question_id
        if "residual" in question and question["options"] <= 26:
            want = np.frombuffer(base64.b64decode(question["residual"]), dtype="<f2")
            # float16 both: one step of its rounding at most.
            assert np.allclose(first.residual.astype(np.float32), want, rtol=2e-3, atol=2e-3)
        reread = trace.reread.get(question_id) or trace.image_reread.get(question_id)
        assert (reread is not None) == ("reread" in question), question_id
        if reread is not None:
            assert digest(reread.ids) == question["reread"]["ids_sha256"], question_id
        assert (question_id in trace.head) == ("head" in question), question_id
        if "head" in question:
            x16, z = trace.head[question_id]
            assert x16 == pytest.approx(question["head"]["x16"], abs=TOLERANCE), question_id
            assert z == pytest.approx(question["head"]["z"], abs=TOLERANCE), question_id
        want = question.get(answer_key, question["answer"])
        assert trace.answers[question_id].p == pytest.approx(option_values(want), abs=TOLERANCE), (
            question_id
        )


@pytest.mark.parametrize("case_id", END_TO_END)
def test_tiny_model_answers_as_the_release(tiny, case_id):
    """Reads, re-reads, the head's inputs and z, answers (about 25 s in all)."""
    with mx.stream(mx.cpu):
        trace = tiny.backend.trace(request(case_id))
    check_trace(trace, RESULTS[case_id])


@pytest.mark.parametrize("case_id", IDK)
def test_the_i_dont_know_rule_answers_as_the_release(tiny_idk, case_id):
    with mx.stream(mx.cpu):
        trace = tiny_idk.backend.trace(request(case_id))
    check_trace(trace, RESULTS[case_id], "answer_idk")


def test_an_answer_through_the_model_as_the_release(tiny):
    """The wire answers and usage of a request with every question type."""
    case_id = "h2o2_reread_three_types"
    with mx.stream(mx.cpu):
        result = tiny.decide_request(request(case_id))
    expected = RESULTS[case_id]
    assert result.usage.input_tokens == expected["input_tokens"]
    assert not result.truncated
    for question_id, answer in result.answers.items():
        want = expected["questions"][question_id]["answer"]
        assert answer.type == want["type"]
        if answer.type == "noul":
            assert answer.noul == pytest.approx(want["noul"], abs=TOLERANCE)
        else:
            assert answer.probabilities == pytest.approx(want["probabilities"], abs=TOLERANCE)
        if answer.type == "choice":
            assert answer.choice == want["choice"]
        if answer.type == "score":
            assert answer.score == pytest.approx(want["score"], abs=TOLERANCE)
