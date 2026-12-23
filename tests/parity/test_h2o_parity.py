"""H2O-Lightning on MLX against the release's own serving code, on the parity set.

``h2o/reference.json`` (v1.4.2) and ``h2o/reference-v1.2.3.json`` are written
by ``scripts/make_h2o_reference.py``: each release's own shim with
transformers in vLLM's place, so the token ids of every question (its
training tokenizer) and the answers of the tiny random model of
``tiny_models.write_h2o`` (CPU, float32), per reading mode. The token and
end-to-end tests need the release's small files in the Hugging Face cache
(the script fetches them) and skip otherwise; the tiny-model test feeds the
stored ids and always runs. ``h2o/reference-bf16.json`` is the script with
``--model``: v1.4.2's weights in bfloat16 on MPS, both modes; the slow tests
compare the release folder in ``MLX_DECISION_MODELS`` with it, and with the
release's own probe answers.

The model runs on the CPU here: on the GPU, float32 matmuls use TF32, which
moves the tiny model's probabilities by up to about 1e-3.
"""

import hashlib
import json
import os
from pathlib import Path

import mlx.core as mx
import pytest
from parity_images import open_image
from test_parity import MARGIN, MEAN_TOLERANCE

import mlx_decision
from mlx_decision.backbones.qwen3_5.load import load_text_model
from mlx_decision.backbones.qwen3_5.tokenizer import load_tokenizer
from mlx_decision.errors import DecisionError
from mlx_decision.models.h2o.model import (
    H2OBackend,
    ServeConfig,
    TwoWaySettings,
    training_tokenizer,
)
from mlx_decision.models.h2o.prompt import PromptSettings
from mlx_decision.state_images import lift_images
from mlx_decision.types import parse_request
from tiny_models import write_h2o

HERE = Path(__file__).parent
CASES = []
for name in ("requests.json", "marker/requests.json", "h2o/requests.json"):
    CASES += json.loads((HERE / name).read_text())
REQUESTS = {case["id"]: case for case in CASES}
FIXTURES = {
    "v1.4.2": json.loads((HERE / "h2o" / "reference.json").read_text()),
    "v1.2.3": json.loads((HERE / "h2o" / "reference-v1.2.3.json").read_text()),
}
VERSIONS = list(FIXTURES)
# v1.2.3's results, one-way: what the H2O code reads today.
FIXTURE = FIXTURES["v1.2.3"]
REFERENCE = {
    case_id: result if "refused" in result else result["causal"]
    for case_id, result in FIXTURE["results"].items()
}
# v1.4.2 reads a record whole up to the context and selects it beyond, so
# its long requests have other prompts than v1.2.3's.
LONG_INPUT = {"reviews_40k_truncated", "h2o_text_over_context", "h2o_json_over_context"}
TEXT_IDS = [case["id"] for case in CASES if not case.get("images")]
IMAGE_IDS = [case["id"] for case in CASES if case.get("images")]
# Largest allowed difference of any probability against the reference (CPU,
# float32).
TOLERANCE = 1e-5
# For the full path with the real tokenizer: one request per prompt shape.
END_TO_END = [
    "ticket",
    "single_noul_no_instructions",
    "noul_only_true_criterion",
    "choice_null_descriptions",
    "score_object_levels",
    "instructions_object",
    "instructions_array",
    "nested_state",
    "array_state_unicode",
    "japanese",
    "lang_hi",
    "special_tokens_in_state",
    "number_state",
    "bool_state",
    "empty_string_state",
    "whitespace_and_newlines",
    "h2o_empty_instructions",
    "h2o_choice_empty_description",
    # several questions: the shared prefix once, each question from a copy
    "ten_nouls",
    "twenty_mixed",
    "log_1k",
    "thread_2k",
    "ledger_3k",
]


# Our reading modes and the fixture's keys (the release's names).
MODES = {"one-way": "causal", "two-way": "bidirectional"}
# Every release in every mode it has.
READINGS = [("v1.2.3", "one-way"), ("v1.4.2", "one-way"), ("v1.4.2", "two-way")]


def results(version: str, reading: str) -> dict:
    """A release's results in one mode by request (a refusal stays as it is)."""
    by_case = FIXTURES[version]["results"]
    return {k: v if "refused" in v else v[MODES[reading]] for k, v in by_case.items()}


def one_way(version: str) -> dict:
    return results(version, "one-way")


def per_reading(case_ids: list[str]) -> list:
    """(version, reading, case) for every release and mode."""
    return [(v, r, c) for v, r in READINGS for c in case_ids]


def per_version(case_ids: list[str]) -> list:
    """(version, case) pairs."""
    return [(v, c) for v in VERSIONS for c in case_ids]


def release_folder(version: str) -> Path:
    from huggingface_hub import snapshot_download

    meta = FIXTURES[version]["meta"]
    try:
        path = Path(
            snapshot_download(
                meta["repo_id"],
                revision=meta["revision"],
                # What the script fetches: a snapshot without them counts as complete.
                ignore_patterns=["model.safetensors", "adapter/*", "assets/*"],
                local_files_only=True,
            )
        )
    except Exception:
        pytest.skip("H2O release files not cached (scripts/make_h2o_reference.py fetches them)")
    if not all((path / name).exists() for name in ("tokenizer.json", "serve_config.json")):
        pytest.skip("H2O release files incomplete in the cache")
    return path


@pytest.fixture(scope="module")
def release() -> Path:
    return release_folder("v1.2.3")


@pytest.fixture(scope="module")
def encoders() -> dict:
    """Per release, a backend without weights: enough to render and tokenize."""
    made = {}

    def get(version: str) -> H2OBackend:
        if version not in made:
            path = release_folder(version)
            config = ServeConfig.read(path)
            made[version] = H2OBackend(
                "tokens", None, training_tokenizer(path), config, 40960, path
            )
        return made[version]

    return get


@pytest.fixture(scope="module")
def encoder(encoders) -> H2OBackend:
    return encoders("v1.2.3")


def request(case_id: str):
    """The case as a request, images in its state lifted out as ``load`` does."""
    case = REQUESTS[case_id]
    body = {"state": case["state"], "questions": case["questions"]}
    if case.get("images"):
        body["images"] = [open_image(spec) for spec in case["images"]]
    images = body.get("images", [])
    body["state"], found = lift_images(case["state"], len(images))
    if found:
        body["images"] = images + [image for image, _ in found]
    return parse_request(body)


def digest(ids: list[int]) -> str:
    return hashlib.sha256(json.dumps(ids).encode()).hexdigest()


# The release's tokenizer check (v1.4.2's ``tokenizer_contract.json``, copied
# unchanged): 24 strings and their ids under the training tokenizer.
CONTRACT = json.loads((HERE / "h2o" / "tokenizer_contract.json").read_text())


def test_the_tokenizer_passes_the_release_contract(release):
    tokenizer = training_tokenizer(release)
    for probe in CONTRACT["probes"]:
        got = tokenizer.encode(probe["text"], add_special_tokens=False).ids
        assert got == probe["token_ids"], probe["id"]


def test_qwen3_5s_split_fails_the_contract(release):
    """Why H2O needs its own: Qwen3.5's pattern keeps marks with their letters."""
    tokenizer = load_tokenizer(release)
    probes = CONTRACT["probes"]
    failed = [
        p["id"]
        for p in probes
        if tokenizer.encode(p["text"], add_special_tokens=False).ids != p["token_ids"]
    ]
    assert len(failed) == 8


@pytest.mark.parametrize("version", VERSIONS)
def test_label_ids_equal_the_release(encoders, version):
    encoder = encoders(version)
    labels = dict(zip(encoder.labels, encoder.label_ids, strict=True))
    assert labels == FIXTURES[version]["meta"]["label_ids"]


def test_v1_4_2_one_way_reads_as_v1_2_3_where_the_prompts_agree():
    """The new weights' release changed the prompt only where its settings did:
    the pixel bound and the long-input rule; the tokenizer is the same."""
    old, new = one_way("v1.2.3"), one_way("v1.4.2")
    assert set(old) == set(new)
    changed = set()
    for case_id, questions in old.items():
        assert ("refused" in questions) == ("refused" in new[case_id]), case_id
        if "refused" in questions:
            continue
        for question_id, entry in questions.items():
            other = new[case_id][question_id]
            if entry["ids_sha256"] != other["ids_sha256"]:
                changed.add(case_id)
            elif "logprobs" in entry:
                assert entry["logprobs"] == pytest.approx(other["logprobs"], abs=1e-6)
    assert changed == LONG_INPUT | {"image_enlarged"}


def test_two_way_reads_the_same_prompts_differently():
    """The mode changes the attention, not the prompt."""
    one, two = one_way("v1.4.2"), results("v1.4.2", "two-way")
    moved = 0
    for case_id, questions in one.items():
        if "refused" in questions:
            assert "refused" in two[case_id]
            continue
        for question_id, entry in questions.items():
            other = two[case_id][question_id]
            assert entry["ids_sha256"] == other["ids_sha256"], case_id
            if "logprobs" in entry:
                moved += entry["logprobs"] != pytest.approx(other["logprobs"], abs=1e-4)
    assert moved > 200


@pytest.mark.parametrize(("version", "case_id"), per_version(TEXT_IDS))
def test_token_ids_equal_the_release(encoders, version, case_id):
    encoder = encoders(version)
    expected = one_way(version)[case_id]
    if "refused" in expected:
        # Refused by the wire format before the release would see it.
        with pytest.raises(DecisionError):
            request(case_id)
        return
    encoded, cut = encoder.encode(request(case_id))
    assert cut == any(e.get("state_cut") for e in expected.values())
    for question in encoded:
        reference = expected[question.question_id]
        assert len(question.input_ids) == reference["tokens"], question.question_id
        assert digest(question.input_ids) == reference["ids_sha256"], question.question_id
        assert len(question.option_ids) == reference["options"]


@pytest.mark.parametrize(("version", "case_id"), per_version(IMAGE_IDS))
def test_image_token_ids_equal_the_release(encoders, version, case_id):
    """Token ids and image grids as the release's processor makes them."""
    from mlx_decision.models.qwen import prepare

    encoder = encoders(version)
    expected = one_way(version)[case_id]
    body = request(case_id)
    if "refused" in expected:
        with pytest.raises(DecisionError, match="at most 4") as error:
            encoder.open_images(body)
        assert error.value.param == "images"
        return
    opened, images = encoder.open_images(body)
    config = encoder.image_config()
    grids = [list(prepare(image, index, config).grid) for index, image in opened]
    encoded, cut = encoder.encode(body, images.tokens)
    assert cut == any(e.get("state_cut") for e in expected.values())
    for question in encoded:
        reference = expected[question.question_id]
        assert grids == reference["image_grids"]
        assert len(question.input_ids) == reference["tokens"], question.question_id
        assert digest(question.input_ids) == reference["ids_sha256"], question.question_id


@pytest.mark.parametrize("case_id", TEXT_IDS)
def test_every_prompt_starts_with_the_shared_prefix(encoder, case_id):
    if "refused" in REFERENCE[case_id]:
        return
    encoded, _, prefix = encoder.encode_with_prefix(request(case_id))
    assert prefix
    assert all(len(prefix) < len(e.input_ids) for e in encoded)


@pytest.mark.parametrize("limit", [256, 1024, 8192])
def test_a_lowered_limit_fits_prompts_as_v1_4_2(limit):
    """From v1.4 each question is fitted to a lowered limit on its own, as the
    release's shim fits them to a smaller vLLM context (at 256 tokens some
    questions are read without the record, their own text cut)."""
    expected = FIXTURES["v1.4.2"]["limits"][str(limit)]
    assert len(expected) >= 5
    path = release_folder("v1.4.2")
    backend = H2OBackend("tokens", None, training_tokenizer(path), ServeConfig.read(path), limit)
    for case_id, questions in expected.items():
        if "refused" in questions:
            with pytest.raises(DecisionError, match=f"the limit is {limit}"):
                backend.encode(request(case_id))
            continue
        encoded, cut = backend.encode(request(case_id))
        assert cut == any(e.get("state_cut") for e in questions.values()), case_id
        for question in encoded:
            reference = questions[question.question_id]
            assert len(question.input_ids) == reference["tokens"], case_id
            assert digest(question.input_ids) == reference["ids_sha256"], case_id


@pytest.mark.parametrize("limit", [1024, 8192])
def test_a_lowered_limit_cuts_states_so_prompts_fit(release, limit):
    backend = H2OBackend(
        "tokens", None, training_tokenizer(release), ServeConfig.read(release), limit
    )

    def tokens(case_id):
        return max((e["tokens"] for e in REFERENCE[case_id].values() if "tokens" in e), default=0)

    long = [
        case_id
        for case_id in TEXT_IDS
        if "refused" not in REFERENCE[case_id]
        and tokens(case_id) > limit
        # long for its options, which are never cut: checked below
        and case_id != "choice_255_options"
    ]
    assert len(long) >= 5
    for case_id in long:
        encoded, cut = backend.encode(request(case_id))
        assert cut, case_id
        assert limit - 16 < max(len(e.input_ids) for e in encoded) <= limit, case_id
    # The questions alone over the limit: refused, not cut away.
    if limit == 1024:
        with pytest.raises(DecisionError, match="the limit is 1024"):
            backend.encode(request("choice_255_options"))


@pytest.fixture(scope="module", params=READINGS, ids=lambda r: "-".join(r))
def tiny(request, tmp_path_factory) -> tuple[str, str, H2OBackend]:
    """The tiny model with a release's labels, temperatures and floor in one
    mode, no tokenizer."""
    version, reading = request.param
    meta = FIXTURES[version]["meta"]
    folder = write_h2o(tmp_path_factory.mktemp("h2o") / "tiny-h2o")
    two_way = None
    if block := meta.get("two_way"):
        two_way = TwoWaySettings(
            "two-way", block["temperature"], block["noul_floor"], block["image_temperature"]
        )
    config = ServeConfig(
        labels=list(meta["label_ids"]),
        temperatures=meta["temperature"],
        noul_floor=meta["noul_floor"],
        prompt=PromptSettings.from_config({}),
        two_way=two_way,
    )
    backbone = load_text_model(folder, lm_head=False)
    ids = list(meta["label_ids"].values())
    backend = H2OBackend("tiny", backbone, None, config, 40960, folder, ids, reading=reading)
    return version, reading, backend


def answer_values(answer: dict) -> list[float]:
    if answer["type"] == "noul":
        return [answer["noul"]]
    return list(answer["probabilities"].values())


def test_tiny_model_answers_as_the_release(tiny):
    """Every text question with stored ids: one pass each, about 20 ms on the CPU."""
    version, reading, tiny = tiny
    reference = results(version, reading)
    checked = 0
    for case_id in TEXT_IDS:
        for question_id, expected in reference[case_id].items():
            if "ids" not in expected:
                continue
            kind = expected["answer"]["type"]
            with mx.stream(mx.cpu):
                values = tiny.probabilities(expected["ids"], expected["options"], kind)
            # A yes/no answer is P(true), the first option; before the floor.
            got = values[:1] if kind == "noul" else values
            want = answer_values(expected["answer_no_floor"])
            assert got == pytest.approx(want, abs=TOLERANCE), f"{case_id}.{question_id}"
            checked += 1
    assert checked > 150


@pytest.fixture(scope="module")
def tiny_models(tmp_path_factory) -> dict:
    """Per release and mode, the tiny model in a folder with the release's files."""
    folders, made = {}, {}

    def get(version: str, reading: str):
        if version not in folders:
            folder = tmp_path_factory.mktemp("h2o") / f"tiny-h2o-{version}"
            folders[version] = write_h2o(folder, files_from=release_folder(version))
        if (version, reading) not in made:
            made[version, reading] = mlx_decision.load(folders[version], reading=reading)
        return made[version, reading]

    return get


@pytest.mark.parametrize(("version", "reading", "case_id"), per_reading(END_TO_END))
def test_tiny_model_end_to_end(tiny_models, version, reading, case_id):
    """The whole path: prompt, real tokenizer, passes, the floor, answers."""
    with mx.stream(mx.cpu):
        result = tiny_models(version, reading).decide_request(request(case_id))
    assert not result.truncated
    tokens = 0
    for question_id, answer in result.answers.items():
        expected = results(version, reading)[case_id][question_id]
        tokens += expected["tokens"]
        if answer.type == "noul":
            assert answer.noul == pytest.approx(expected["answer"]["noul"], abs=TOLERANCE)
        else:
            assert answer.probabilities == pytest.approx(
                expected["answer"]["probabilities"], abs=TOLERANCE
            )
            if answer.type == "choice":
                assert answer.choice == expected["answer"]["choice"]
    assert result.usage.input_tokens == tokens


IMAGE_END_TO_END = [
    "image_dog_claim",
    "image_tall_painting",
    "image_two",
    "image_three",
    "image_no_state_text",
    "image_enlarged",
    "image_tiny",
    "h2o_state_images",
]


@pytest.mark.parametrize(("version", "reading", "case_id"), per_reading(IMAGE_END_TO_END))
def test_tiny_model_answers_images_as_the_release(tiny_models, version, reading, case_id):
    """Images through the whole path (measured within 3.4e-6 of the release)."""
    with mx.stream(mx.cpu):
        result = tiny_models(version, reading).decide_request(request(case_id))
    tokens = 0
    for question_id, answer in result.answers.items():
        expected = results(version, reading)[case_id][question_id]
        tokens += expected["tokens"]
        if answer.type == "noul":
            assert answer.noul == pytest.approx(expected["answer"]["noul"], abs=TOLERANCE)
        else:
            assert answer.probabilities == pytest.approx(
                expected["answer"]["probabilities"], abs=TOLERANCE
            )
    assert result.usage.input_tokens == tokens


BF16 = json.loads((HERE / "h2o" / "reference-bf16.json").read_text())
# Largest allowed difference of any probability against the bf16 reference.
# One-way is further off on an M2 Ultra than on an M5 Pro (max 0.0430 against
# 0.0299), with the same code.
BF16_TOLERANCE = {"one-way": 0.045, "two-way": 0.04}


def bf16_results(reading: str) -> dict:
    """The bf16 reference's results in one mode by request (a refusal as it is)."""
    by_case = BF16["results"]
    return {k: v if "refused" in v else v[MODES[reading]] for k, v in by_case.items()}


def test_the_bf16_reference_is_for_the_same_prompts():
    """Every request in both modes, with the token ids of the tiny reference."""
    meta = BF16["meta"]
    assert meta["revision"] == FIXTURES["v1.4.2"]["meta"]["revision"]
    assert meta["dtype"] == "torch.bfloat16"
    assert meta["modes"] == ["causal", "bidirectional"]
    # The release's start-up check of the stand-in engine passed.
    assert meta["two_way"]["probe_anchor"] <= 0.05
    for reading in MODES:
        real, tiny = bf16_results(reading), results("v1.4.2", reading)
        assert set(real) == set(tiny)
        for case_id, expected in real.items():
            assert ("refused" in expected) == ("refused" in tiny[case_id]), case_id
            if "refused" in expected:
                continue
            for question_id, entry in expected.items():
                assert entry["ids_sha256"] == tiny[case_id][question_id]["ids_sha256"], case_id
                assert "answer_no_floor" in entry, case_id


def option_probabilities(answer: dict) -> dict[str, float]:
    """An answer (the shim's or ours, as JSON) as probabilities by option id."""
    if answer["type"] == "noul":
        return {"true": answer["noul"], "false": 1 - answer["noul"]}
    return answer["probabilities"]


def release_weights() -> Path:
    """v1.4.2's weights in MLX_DECISION_MODELS, or a skip."""
    root = os.environ.get("MLX_DECISION_MODELS")
    path = Path(root) / "h2o-lightning-4b" if root else None
    if path is None or not path.is_dir():
        pytest.skip("no h2o-lightning-4b in MLX_DECISION_MODELS")
    if "two_way" not in json.loads((path / "serve_config.json").read_text()):
        pytest.skip(f"{path} is not v1.4.2 (its serve config has no two_way block)")
    return path


@pytest.mark.slow
@pytest.mark.weights
@pytest.mark.parametrize("reading", list(MODES))
def test_bf16_answers_as_the_release(reading):
    """About 5.5 minutes per mode: the release folder answers the whole parity set.

    Measured 2026-11-03 (v1.4.2): one-way max 0.0299, mean 0.0015, no changed
    top answer; two-way max 0.0314, mean 0.0016, 4 changed top answers, all
    where the reference's top-two margin is within 0.031. On an M2 Ultra
    (2026-12-23): one-way max 0.0430 (h2o_state_images.photos), mean 0.0015,
    one changed top answer, at a margin of 0.016.
    """
    # Before the floor, as the reference's answer_no_floor.
    model = mlx_decision.load(release_weights(), noul_floor=0, reading=reading)
    differences, worst, decided_flips = [], (0.0, None), []
    for case_id, expected in bf16_results(reading).items():
        if "refused" in expected:
            continue
        result = model.decide_request(request(case_id))
        assert result.usage.input_tokens == sum(e["tokens"] for e in expected.values()), case_id
        for question_id, entry in expected.items():
            want = option_probabilities(entry["answer_no_floor"])
            got = option_probabilities(result.answers[question_id].model_dump())
            pairs = [(got[option], p) for option, p in want.items()]
            differences += [abs(a - b) for a, b in pairs]
            worst = max(worst, (max(abs(a - b) for a, b in pairs), f"{case_id}.{question_id}"))
            first, second = sorted(want.values(), reverse=True)[:2]
            top = max(want, key=want.get)
            if first - second > MARGIN and max(got, key=got.get) != top:
                decided_flips.append(f"{case_id}.{question_id}")
    mean = sum(differences) / len(differences)
    assert worst[0] <= BF16_TOLERANCE[reading], f"max |dp| {worst[0]:.4f} at {worst[1]}"
    assert mean <= MEAN_TOLERANCE, f"mean |dp| {mean:.5f}"
    assert not decided_flips


# The release's start-up probes (its shim's requests, h2o/probes.json) and its
# recorded two-way answers to them (serve_config.json), measured by H2O on its
# own engine: an anchor independent of the stand-in reference.
PROBES = json.loads((HERE / "h2o" / "probes.json").read_text())["probes"]


@pytest.mark.slow
@pytest.mark.weights
def test_the_release_probes_read_two_way_as_the_release():
    """Within the release's tolerance (0.05) two-way, and one-way apart from it
    by the release's separation (0.05), as its shim checks an engine.

    Measured 2026-11-03: two-way max 0.0032; one-way up to 0.1030 away.
    """
    path = release_weights()
    block = json.loads((path / "serve_config.json").read_text())["two_way"]
    apart = 0.0
    for reading in MODES:
        model = mlx_decision.load(path, noul_floor=0, reading=reading)
        # The release's answers are at temperature 1.
        model.backend.temperatures = dict.fromkeys(model.backend.temperatures, 1.0)
        worst = 0.0
        for body, recorded in zip(PROBES, block["probe_reference"], strict=True):
            answers = model.decide(body["state"], body["questions"]).to_wire()["answers"]
            for question_id, want in recorded.items():
                got = option_probabilities(answers[question_id])
                worst = max(worst, max(abs(got[k] - p) for k, p in want.items()))
        if reading == "two-way":
            assert worst <= block["probe_tolerance"], f"max |dp| {worst:.4f}"
        else:
            apart = worst
    assert apart >= 0.05, f"one-way reads like two-way (max |dp| {apart:.4f})"
