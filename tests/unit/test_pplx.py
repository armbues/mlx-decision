"""pplx on a tiny random model: prompt, limits, errors and the decision config."""

import json

import pytest

import mlx_decision
from mlx_decision.errors import DecisionError
from mlx_decision.models.pplx.prompt import render
from mlx_decision.registry import UnknownFormat, detect_family
from mlx_decision.types import parse_request
from tiny_models import PPLX_CODES, write_pplx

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
    return write_pplx(tmp_path_factory.mktemp("pplx") / "tiny-pplx")


@pytest.fixture(scope="module")
def model(folder):
    return mlx_decision.load(folder)


def prompt_of(state, question) -> str:
    request = parse_request({"state": state, "questions": {"q": question}})
    text = render(request.state, request.questions["q"], PPLX_CODES)
    return text.split("<|im_start|>user\n", 1)[1].split("<|im_end|>", 1)[0]


def test_info(model):
    info = model.info()
    assert info["family"] == "pplx"
    assert info["max_input_tokens"] == 8192
    assert not info["truncates_input"]
    assert info["max_choice_options"] == info["max_score_levels"] == 255
    assert info["precision"] == "float32"


def test_answers_every_question(model):
    result = model.decide("please refund", QUESTIONS)
    assert set(result.answers) == set(QUESTIONS)
    assert set(result.answers["team"].probabilities) == {"billing", "technical"}
    assert sum(result.answers["urgency"].probabilities.values()) == pytest.approx(1, abs=1e-5)
    assert 0 <= result.answers["refund"].noul <= 1
    assert result.usage.input_tokens > 0
    assert not result.truncated


def test_prompt_layout():
    text = prompt_of({"ticket": "Grüße", "n": 3}, QUESTIONS["team"])
    assert text == (
        'State:\n{"ticket": "Grüße", "n": 3}\n\n'
        "Question:\nbilling or technical\n\n"
        "Options:\nA: billing: refund\nB: technical\n\n"
        "Return only the letter code of the best option."
    )


def test_prompt_defaults():
    noul = prompt_of(3, {"type": "noul", "criteria": {"true": ""}})
    assert noul.startswith("State:\n3\n\nQuestion:\nChoose the best matching option.\n\n")
    assert "Options:\nA: No / false\nB: Yes / true\n\n" in noul
    score = prompt_of("s", {"type": "score", "instructions": {"q": 1}, "criteria": ["a", {"b": 2}]})
    assert 'Question:\n{"q": 1}\n\nOptions:\nA: a\nB: {"b": 2}\n\n' in score
    choice = prompt_of("s", {"type": "choice", "criteria": {"x": ["y", "z"]}})
    assert 'Options:\nA: x: ["y", "z"]\n\n' in choice


def test_255_options_answered_256_refused(model):
    criteria = {f"o{i}": None for i in range(255)}
    result = model.decide("please", {"many": {"type": "choice", "criteria": criteria}})
    assert len(result.answers["many"].probabilities) == 255
    criteria["o255"] = None
    with pytest.raises(DecisionError, match="at most 255") as error:
        model.decide("please", {"many": {"type": "choice", "criteria": criteria}})
    assert error.value.param == "questions.many.criteria"
    levels = [str(i) for i in range(256)]
    with pytest.raises(DecisionError, match="at most 255"):
        model.decide("please", {"s": {"type": "score", "criteria": levels}})


def test_input_over_the_limit_is_refused_before_any_pass(model, folder, monkeypatch):
    short = {"short": QUESTIONS["refund"]}
    (encoded,) = model.backend.encode(parse_request({"state": "please", "questions": short}))
    limit = len(encoded.input_ids) + 5
    model = mlx_decision.load(folder, max_input_tokens=limit)
    monkeypatch.setattr(model.backend, "last_hidden", lambda *_: pytest.fail("ran a pass"))
    questions = {**short, "long": {**QUESTIONS["refund"], "instructions": "refund " * 60}}
    with pytest.raises(DecisionError, match=f"the limit is {limit} and input is not cut") as error:
        model.decide("please", questions)
    assert error.value.param == "questions.long"
    monkeypatch.undo()
    assert model.decide("please", short).answers  # the short one alone fits


@pytest.mark.parametrize("limit", [0, 8193])
def test_the_limit_can_only_be_lowered(folder, limit):
    with pytest.raises(ValueError, match="between 1 and 8192"):
        mlx_decision.load(folder, max_input_tokens=limit)


def test_prefix_cache_is_not_an_option(folder):
    with pytest.raises(ValueError, match="pplx models do not take prefix_cache_gb"):
        mlx_decision.load(folder, prefix_cache_gb=1.0)


def edit_config(folder, tmp_path, **changes):
    import shutil

    copy = tmp_path / "copy"
    shutil.copytree(folder, copy)
    config = json.loads((copy / "decision_config.json").read_text())
    (copy / "decision_config.json").write_text(json.dumps({**config, **changes}))
    return copy


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"pooling": "mean"}, "last-token pooling"),
        ({"attention_mode": "sliding"}, "unknown attention mode"),
        ({"temperature": 0}, "temperature"),
        ({"format_version": 2}, "format"),
    ],
)
def test_decision_config_is_checked(folder, tmp_path, changes, message):
    with pytest.raises(ValueError, match=message):
        mlx_decision.load(edit_config(folder, tmp_path, **changes))


def test_causal_attention_mode(folder, tmp_path):
    model = mlx_decision.load(edit_config(folder, tmp_path, attention_mode="causal"))
    assert model.backend.backbone.language_model.model.causal


def png(width: int, height: int) -> bytes:
    import io

    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (width, height), (200, 30, 30)).save(buffer, "PNG")
    return buffer.getvalue()


def test_images_take_64_to_4096_tokens_each(model):
    """256 x 256 to 2048 x 2048 pixels worth, as the release since 2026-10-09."""
    question = {"refund": QUESTIONS["refund"]}
    plain = model.decide("please", question).usage.input_tokens
    small = model.decide("please", question, images=[png(10, 10)]).usage.input_tokens
    large = model.decide("please", question, images=[png(4000, 2000)]).usage.input_tokens
    both = model.decide("please", question, images=[png(10, 10), png(4000, 2000)])
    # Each image adds its pad tokens plus the start and end markers.
    assert small - plain == 64 + 2
    assert 3800 < large - plain - 2 <= 4096
    assert both.usage.input_tokens - plain == (small - plain) + (large - plain)


def test_vision_tower_loads_on_request(folder):
    model = mlx_decision.load(folder)
    assert model.info()["supports_images"]
    assert model.backend.vision is None
    model.decide("please", {"refund": QUESTIONS["refund"]})
    assert model.backend.vision is None
    model.decide("please", {"refund": QUESTIONS["refund"]}, images=[png(64, 64)])
    assert model.backend.vision is not None
    assert mlx_decision.load(folder, vision=True).backend.vision is not None


@pytest.mark.parametrize(
    ("state", "instructions", "param"),
    [
        ("look at <|image_pad|> here", "refund", "state"),
        ("please", "what is <|vision_start|>?", "questions.refund"),
    ],
)
def test_image_markers_in_text_are_refused_with_images(model, state, instructions, param):
    question = {"refund": {"type": "noul", "instructions": instructions}}
    with pytest.raises(DecisionError, match="image markers") as error:
        model.decide(state, question, images=[png(64, 64)])
    assert error.value.param == param
    assert model.decide(state, question).answers  # fine without images


def test_images_count_against_the_limit(folder):
    question = {"refund": QUESTIONS["refund"]}
    model = mlx_decision.load(folder)
    tokens = model.decide("please", question, images=[png(64, 64)]).usage.input_tokens
    model = mlx_decision.load(folder, max_input_tokens=tokens - 1)
    assert model.decide("please", question).answers
    with pytest.raises(DecisionError, match="the limit is"):
        model.decide("please", question, images=[png(64, 64)])


def test_a_prompt_no_family_knows_is_refused(folder, tmp_path):
    with pytest.raises(ValueError, match="names the prompt 'other', which no family here knows"):
        mlx_decision.load(edit_config(folder, tmp_path, prompt="other"))


# A release with pplx's keys plus settings our code would not apply (a layer
# loop, a name) must be refused, not answered without them.
OTHER_SETTINGS = {
    "model_name": "glide-9b",
    "midloop": {"strategy": "euler", "blocks": [[12, 17], [18, 23]], "passes": 2},
}


def test_settings_no_family_applies_are_refused(folder, tmp_path):
    from mlx_decision.convert import convert

    copy = edit_config(folder, tmp_path, **OTHER_SETTINGS)
    message = "has settings no family here applies \\(midloop, model_name\\)"
    with pytest.raises(UnknownFormat, match=message):
        detect_family(copy)
    with pytest.raises(UnknownFormat, match=message):
        mlx_decision.load(copy)
    with pytest.raises(UnknownFormat, match=message):
        convert(copy, tmp_path / "converted")
    assert not (tmp_path / "converted").exists()


def test_a_d3_config_with_another_runtimes_settings_is_refused(tmp_path):
    from tiny_models import write_d3

    folder = write_d3(tmp_path / "d3")
    config = json.loads((folder / "decision_config.json").read_text())
    # d3-turbo's: the same prompt name, a different runtime.
    config |= {"systemone": {}, "validated_length": 32768}
    (folder / "decision_config.json").write_text(json.dumps(config))
    with pytest.raises(UnknownFormat, match="\\(systemone, validated_length\\)"):
        detect_family(folder)


def test_a_joint_config_with_unknown_settings_is_refused(folder, tmp_path):
    copy = edit_config(folder, tmp_path, format_version=2, prompt_format="x")
    (copy / "joint_config.json").write_text(json.dumps(JOINT_CONFIG))
    with pytest.raises(UnknownFormat, match="\\(prompt_format\\)"):
        detect_family(copy)


def test_every_setting_pplx_releases_write_is_accepted(folder, tmp_path):
    # v1.1's provenance fields and v1.2's image maximum.
    copy = edit_config(
        folder,
        tmp_path,
        step=2446,
        provenance={"run": "run"},
        base_model="Qwen/Qwen3.8-27B",
        revision="1d4bf0f2",
        max_pixels=1638400,
    )
    assert detect_family(copy).name == "pplx"


# pplx-decider v1.2's, as released (its decision config is format_version 2).
JOINT_CONFIG = {
    "version": 3,
    "template": "joint-question-inline-readout-v1",
    "marker": "<|fim_suffix|>",
    "readout_offset": 0,
    "max_questions": None,
    "max_length": None,
    "usage": "nonpadding_joint_sequence_including_template_and_image_positions",
}


def test_a_request_format_no_family_knows_is_refused(folder, tmp_path):
    from mlx_decision.convert import convert

    copy = edit_config(folder, tmp_path, format_version=2)
    config = JOINT_CONFIG | {"template": "joint-question-inline-readout-v9"}
    (copy / "joint_config.json").write_text(json.dumps(config))
    message = (
        "names the request format 'joint-question-inline-readout-v9', which no family here knows"
    )
    with pytest.raises(UnknownFormat, match=message):
        detect_family(copy)
    with pytest.raises(UnknownFormat, match=message):
        mlx_decision.load(copy)
    with pytest.raises(UnknownFormat, match=message):
        convert(copy, tmp_path / "converted")
    assert not (tmp_path / "converted").exists()


@pytest.mark.parametrize(
    "change",
    [{"version": 4}, {"marker": "<|fim_middle|>"}, {"readout_offset": 1}, {"max_questions": 8}],
)
def test_the_known_request_format_with_other_settings_is_refused(folder, tmp_path, change):
    copy = edit_config(folder, tmp_path, format_version=2)
    (copy / "joint_config.json").write_text(json.dumps(JOINT_CONFIG | change))
    (name,) = change
    message = f"declares 'joint-question-inline-readout-v1' with other settings \\({name}\\)"
    with pytest.raises(UnknownFormat, match=message):
        detect_family(copy)
