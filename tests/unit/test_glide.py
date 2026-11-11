"""GLiDE: detection, the refusals of settings it does not apply, limits and capabilities."""

import io
import json
import shutil

import pytest

import mlx_decision
from mlx_decision.errors import DecisionError
from mlx_decision.models.glide.config import read_midloop
from mlx_decision.registry import (
    UnknownFormat,
    detect_family,
    families,
    get_family,
    static_capabilities,
)
from tiny_models import GLIDE_MIDLOOP, write_glide

QUESTIONS = {
    "team": {
        "type": "choice",
        "instructions": "billing or technical",
        "criteria": {"billing": "refund", "technical": None},
    },
    "urgency": {"type": "score", "instructions": "now", "criteria": ["low", "mid", "high"]},
    "refund": {"type": "noul", "instructions": "refund"},
}
# The 9B release's midloop.
RELEASE_MIDLOOP = {**GLIDE_MIDLOOP, "a": 12, "b": 23, "blocks": [[12, 17], [18, 23]], "passes": 2}


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    return write_glide(tmp_path_factory.mktemp("glide") / "tiny-glide")


@pytest.fixture(scope="module")
def model(folder):
    return mlx_decision.load(folder)


@pytest.fixture(scope="module")
def configs(tmp_path_factory):
    """The 9B shape's config files alone: what detection and capabilities read."""
    source = write_glide(tmp_path_factory.mktemp("glide") / "tiny-9b", "9b")
    folder = tmp_path_factory.mktemp("glide") / "configs"
    folder.mkdir(exist_ok=True)
    for name in ("config.json", "decision_config.json", "tokenizer.json"):
        shutil.copy(source / name, folder / name)
    return folder


def edited(configs, tmp_path, **changes):
    """A copy of ``configs`` with these decision config keys set (None: removed)."""
    copy = tmp_path / "copy"
    shutil.copytree(configs, copy)
    config = json.loads((copy / "decision_config.json").read_text())
    config |= changes
    config = {key: value for key, value in config.items() if value is not None}
    (copy / "decision_config.json").write_text(json.dumps(config))
    return copy


def with_midloop(configs, tmp_path, **changes):
    midloop = json.loads((configs / "decision_config.json").read_text())["midloop"]
    return edited(configs, tmp_path, midloop={**midloop, **changes})


@pytest.mark.parametrize("shape", ["0.8b", "9b"])
def test_both_release_shapes_are_glide(configs, folder, shape):
    assert detect_family(folder if shape == "0.8b" else configs).name == "glide"


def test_listed_after_d3_with_fastinos_licence_and_its_files():
    names = [family.name for family in families()]
    assert names.index("glide") == names.index("d3") + 1
    family = get_family("glide")
    assert family.listing.title == "GLiDE" and family.listing.maker == "Fastino"
    assert [m.repo_id for m in family.known_models] == [
        "fastino/GLiDE-9B",
        "fastino/GLiDE-2B",
        "fastino/GLiDE-0.8B",
    ]
    assert all(len(m.revision) == 40 for m in family.known_models)
    assert "Fastino Community License" in family.licence
    assert "Built with Fastino GLiDE" in family.licence
    assert {"config.json", "decision_config.json", "readout.safetensors"} <= set(family.files)
    assert not any(p.startswith(("glide/", "assets/", "requirements")) for p in family.files)
    assert not any(p.endswith((".py", ".jinja")) for p in family.files)


def test_capabilities_before_loading(folder, configs):
    for path in (folder, configs):
        caps = static_capabilities(path)
        assert caps.max_input_tokens == 40000
        assert caps.max_choice_options == 255 and caps.max_score_levels == 255
        assert not caps.supports_images and caps.max_image_pixels is None
        assert not caps.truncates_input


def test_text_only_even_with_a_vision_config(folder, tmp_path):
    # The 0.8B and 2B ship a vision model's config without its weights; before
    # the weights are there, the config alone would say images.
    copy = tmp_path / "copy"
    copy.mkdir()
    for name in ("config.json", "decision_config.json"):
        shutil.copy(folder / name, copy / name)
    assert "vision_config" in json.loads((copy / "config.json").read_text())
    assert not static_capabilities(copy).supports_images


def test_info(model):
    info = model.info()
    assert info["family"] == "glide"
    assert info["max_input_tokens"] == 40000
    assert info["max_choice_options"] == 255 and info["max_score_levels"] == 255
    assert not info["supports_images"] and not info["truncates_input"]


def test_answers_every_question(model):
    result = model.decide("please refund", QUESTIONS)
    assert set(result.answers) == set(QUESTIONS)
    assert list(result.answers["team"].probabilities) == ["billing", "technical"]
    assert sum(result.answers["urgency"].probabilities.values()) == pytest.approx(1, abs=1e-5)
    assert 0 <= result.answers["refund"].noul <= 1
    assert not result.truncated


def test_images_are_refused(model):
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (32, 32)).save(buffer, "PNG")
    with pytest.raises(DecisionError, match="image"):
        model.decide("please", {"refund": QUESTIONS["refund"]}, images=[buffer.getvalue()])


def test_255_options_answered_256_refused(model):
    criteria = {f"o{i}": None for i in range(255)}
    result = model.decide("please", {"many": {"type": "choice", "criteria": criteria}})
    assert len(result.answers["many"].probabilities) == 255
    criteria["o255"] = None
    with pytest.raises(DecisionError, match="at most 255"):
        model.decide("please", {"many": {"type": "choice", "criteria": criteria}})


def test_over_the_limit_is_refused_naming_the_question(folder):
    model = mlx_decision.load(folder, max_input_tokens=40)
    with pytest.raises(DecisionError, match="the limit is 40 and input is not cut") as error:
        model.decide("please " * 50, {"refund": QUESTIONS["refund"]})
    assert error.value.param == "questions.refund"


def test_the_limit_can_be_raised_to_the_backbones_context(folder):
    assert mlx_decision.load(folder, max_input_tokens=262144).info()["max_input_tokens"] == 262144
    assert static_capabilities(folder, max_input_tokens=262144).max_input_tokens == 262144


@pytest.mark.parametrize("limit", [0, 262145])
def test_the_limit_stays_within_the_backbones_context(folder, limit):
    with pytest.raises(ValueError, match="between 1 and 262144"):
        mlx_decision.load(folder, max_input_tokens=limit)


@pytest.mark.parametrize("option", ["vision", "max_image_pixels", "prefix_cache_gb"])
def test_image_and_cache_options_are_not_taken(folder, option):
    with pytest.raises(ValueError, match=f"glide models do not take {option}"):
        mlx_decision.load(folder, **{option: 1})


def test_another_prompt_format_is_refused_naming_it(configs, tmp_path):
    copy = edited(configs, tmp_path, prompt_format="quick-empty-think-high-v2")
    with pytest.raises(UnknownFormat, match="prompt format 'quick-empty-think-high-v2'"):
        detect_family(copy)
    with pytest.raises(UnknownFormat):
        mlx_decision.load(copy)


@pytest.mark.parametrize(
    ("changes", "named"),
    [
        ({"loop": {"blocks": [[8, 11]]}}, "\\(loop\\)"),
        ({"prompt": "d3"}, "\\(prompt\\)"),
        ({"max_len": 7999, "trunc_head": 1024}, "\\(max_len, trunc_head\\)"),
    ],
)
def test_settings_glide_does_not_apply_are_refused_naming_them(configs, tmp_path, changes, named):
    with pytest.raises(UnknownFormat, match=f"settings no family here applies {named}"):
        detect_family(edited(configs, tmp_path, **changes))


def test_the_encoder_size_is_refused_until_it_is_supported(configs, tmp_path):
    # GLiDE 0.4B's settings.
    copy = edited(
        configs,
        tmp_path,
        backbone="encoder",
        attention_mode="noncausal_bidirectional_encoder",
        midloop=None,
    )
    with pytest.raises(UnknownFormat, match="encoder models \\(GLiDE 0.4B\\) are not supported"):
        detect_family(copy)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"strategy": "rk4"}, "strategy 'rk4' is not supported"),
        ({"conv": "B"}, "conv 'B' is not supported"),
        ({"n_gate": 2}, "parameters \\(n_gate 2\\)"),
        ({"n_lora": 8}, "parameters \\(n_lora 8\\)"),
        ({"gamma": 0.5}, "gamma 0.5 is not supported"),
        ({"param_file": "mid.safetensors"}, "settings no family here applies \\(param_file\\)"),
        ({"blocks": [[2, 4], [4, 6]]}, "blocks \\[2, 4\\] and \\[4, 6\\] overlap"),
        ({"blocks": [[4, 2]]}, "block \\[4, 2\\] is not"),
        ({"blocks": []}, "must be a list"),
        ({"passes": -1}, "passes must be a whole number"),
        ({"passes": 1.5}, "passes must be a whole number"),
    ],
)
def test_midloops_it_does_not_run_are_refused_naming_the_setting(
    configs, tmp_path, changes, message
):
    copy = with_midloop(configs, tmp_path, **changes)
    with pytest.raises(UnknownFormat, match=message):
        detect_family(copy)


def test_a_block_past_the_last_layer_is_refused(configs, tmp_path):
    copy = with_midloop(configs, tmp_path, blocks=[[6, 12]], b=12)
    assert detect_family(copy).name == "glide"  # the layer count is in config.json
    with pytest.raises(ValueError, match="block \\[6, 12\\] goes past the last layer"):
        static_capabilities(copy)


def test_the_releases_midloop():
    midloop = read_midloop({"midloop": RELEASE_MIDLOOP}, layers=32)
    assert midloop.blocks == ((12, 17), (18, 23)) and midloop.passes == 2


def test_a_midloop_without_blocks_is_one_block_from_a_to_b():
    config = {"midloop": {**RELEASE_MIDLOOP, "blocks": None}}
    assert read_midloop(config).blocks == ((12, 23),)


def test_blocks_run_in_the_order_of_their_last_layer():
    config = {"midloop": {"blocks": [[18, 23], [12, 17]], "passes": 2}}
    assert read_midloop(config).blocks == ((12, 17), (18, 23))


def test_no_midloop_and_one_pass():
    assert read_midloop({}) is None
    assert read_midloop({"midloop": {"blocks": [[1, 2]]}}).passes == 1


@pytest.fixture(scope="module")
def tiny_9b(tmp_path_factory):
    return mlx_decision.load(write_glide(tmp_path_factory.mktemp("glide") / "tiny-9b", "9b"))


def test_the_9b_shape_loads_with_its_midloop(tiny_9b):
    midloop = tiny_9b.backend.backbone.language_model.model.midloop
    assert midloop.blocks == ((2, 4), (6, 8)) and midloop.passes == 2
    result = tiny_9b.decide("please refund", QUESTIONS)
    assert sum(result.answers["team"].probabilities.values()) == pytest.approx(1, abs=1e-5)


def test_one_pass_is_the_plain_backbone_and_two_are_not(tiny_9b):
    import mlx.core as mx

    from mlx_decision.models.glide.config import Midloop

    model = tiny_9b.backend.backbone.language_model.model
    ids = mx.array([[5, 9, 2, 7, 1, 3, 8, 4]])
    kept = model.midloop
    try:
        model.midloop = None
        plain = model(ids)
        model.midloop = Midloop(kept.blocks, 1)
        one = model(ids)
        model.midloop = kept
        two = model(ids)
    finally:
        model.midloop = kept
    assert mx.array_equal(plain, one)
    assert not mx.allclose(plain, two, atol=1e-3)


def test_a_midloop_runs_without_a_cache(tiny_9b):
    import mlx.core as mx

    language_model = tiny_9b.backend.backbone.language_model
    with pytest.raises(ValueError, match="midloop runs without a cache"):
        language_model(mx.array([[1, 2, 3]]), cache=language_model.make_cache())


# Converting


@pytest.fixture(scope="module")
def release_9b(tmp_path_factory):
    """The 9B shape with the release's notice and the base model's licence."""
    folder = write_glide(tmp_path_factory.mktemp("glide") / "release-9b", "9b")
    (folder / "NOTICE").write_text("test notice\n")
    (folder / "licenses").mkdir()
    (folder / "licenses" / "Qwen3.5-9B-LICENSE").write_text("Apache License 2.0\n")
    return folder


@pytest.mark.parametrize("bits", [8, 4])
def test_a_converted_copy_is_glide_with_its_midloop_and_licences(release_9b, tmp_path, bits):
    from mlx_decision.convert import convert
    from mlx_decision.registry import MARKER_FILE

    out = convert(release_9b, tmp_path / f"q{bits}", bits=bits)
    marker = json.loads((out / MARKER_FILE).read_text())
    assert marker["family"] == "glide" and marker["quantization"]["bits"] == bits
    assert not marker["vision"]
    for name in ("readout.safetensors", "decision_config.json", "LICENSE", "NOTICE"):
        assert (out / name).read_bytes() == (release_9b / name).read_bytes(), name
    assert (out / "licenses" / "Qwen3.5-9B-LICENSE").exists()
    copy = mlx_decision.load(out)
    assert copy.info()["family"] == "glide" and copy.info()["precision"] == f"{bits}-bit"
    assert copy.backend.backbone.language_model.model.midloop.passes == 2
    original = mlx_decision.load(release_9b).decide("please refund", QUESTIONS)
    answers = copy.decide("please refund", QUESTIONS)
    difference = abs(answers.answers["refund"].noul - original.answers["refund"].noul)
    assert difference < (0.02 if bits == 8 else 0.1)


def test_mixed_precision(release_9b, tmp_path, monkeypatch):
    from mlx_decision.convert import convert
    from mlx_decision.models import qwen_convert
    from mlx_decision.models.qwen_convert import SENSITIVITY_FILE
    from mlx_decision.registry import MARKER_FILE

    monkeypatch.setattr(
        qwen_convert,
        "calibration_requests",
        lambda: [{"state": "please refund", "questions": QUESTIONS}],
    )
    out = convert(release_9b, tmp_path / "mixed", target_bits=4.5, group_size=32)
    assert json.loads((out / SENSITIVITY_FILE).read_text())["average_bits"] <= 4.5
    marker = json.loads((out / MARKER_FILE).read_text())
    assert marker["family"] == "glide" and marker["mixed"]["target_bits"] == 4.5
    assert "quantized_output_embeddings" not in marker  # the release has none
    assert (out / "licenses" / "Qwen3.5-9B-LICENSE").exists()
    model = mlx_decision.load(out)
    assert model.info()["precision"] == "mixed 4.5-bit"
    assert model.decide("please refund", QUESTIONS).answers


def test_no_output_embeddings_to_keep(folder, tmp_path):
    from mlx_decision.convert import convert

    with pytest.raises(ValueError, match="glide models have no output embeddings to keep"):
        convert(folder, tmp_path / "out", bits=4, quantize_output_embeddings=False)


# Training


def test_glide_takes_the_readout_fit_and_lora():
    from mlx_decision.training import plan

    assert plan.kinds("glide") == ["readout", "lora", "calibrate"]
    assert plan.resolve("glide", "auto") == ["readout", "calibrate"]


def test_the_lora_estimate_counts_the_midloops_repeats(folder, release_9b):
    from mlx_decision.training import plan

    assert plan.pass_layers(folder) == 8
    # 12 layers, and the blocks 2-4 and 6-8 once more.
    assert plan.pass_layers(release_9b) == 12 + 3 + 3


def test_a_lora_fit_through_the_midloop_is_served_as_it_was_trained(release_9b, tmp_path):
    import mlx.core as mx
    from test_readout_fit import labelled

    from mlx_decision.fitted import FIT_FILE
    from mlx_decision.training import evaluate, fit

    data, validation = labelled(40), labelled(12)
    device = mx.default_device()
    # On the CPU: the GPU's float32 matmuls round fused and unfused weights apart.
    mx.set_default_device(mx.cpu)
    try:
        result = fit(
            release_9b, data, output=tmp_path / "fitted", method="lora", validation=validation
        )
        scored = evaluate(tmp_path / "fitted", validation).models[0].questions
    finally:
        mx.set_default_device(device)
    assert result.kinds == ["lora", "calibrate"]
    assert {name.split(".")[0] for name in mx.load(str(tmp_path / "fitted" / FIT_FILE))} == {
        "lora",
        "readout",
        "calibration",
    }
    fitted = mlx_decision.load(tmp_path / "fitted")
    assert fitted.info()["family"] == "glide"
    assert fitted.backend.base.backbone.language_model.model.midloop.passes == 2
    for question_id, entry in result.metrics.items():
        after = entry["after"]
        assert scored[question_id]["accuracy"] == after["accuracy"]
        assert scored[question_id]["log_loss"] == pytest.approx(after["log_loss"], abs=2e-4)


def test_a_fit_on_images_is_refused(folder, tmp_path):
    from test_image_data import image_folder

    from mlx_decision.training import fit

    with pytest.raises((DecisionError, ValueError), match="image"):
        fit(folder, image_folder(tmp_path / "pets", 6), output=tmp_path / "fitted")
