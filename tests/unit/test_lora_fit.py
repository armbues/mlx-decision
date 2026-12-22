"""The ``lora`` kind end to end on the tiny Clef, pplx, d3, Base Labs, Nemotron, H2O,
d1 LFM3 and d1 models: fits on text and images, the fitted folder served as trained,
soft labels, a cancelled run, a fitted base's readout (Clef: its head) as the
start, and the refusals."""

import json
from contextlib import contextmanager

import mlx.core as mx
import pytest
from test_image_data import PET, image_folder
from test_readout_fit import labelled
from test_soft_labels import fits_both_ways

import mlx_decision
from mlx_decision.fitted import FIT_FILE
from mlx_decision.registry import MARKER_FILE
from mlx_decision.training import Cancelled, evaluate, fit
from tiny_models import (
    write_baselabs,
    write_clef,
    write_d1,
    write_d1lfm3,
    write_d3,
    write_h2o,
    write_marker,
    write_nemotron,
    write_pplx,
)

WRITERS = {
    "clef": lambda folder: write_clef(folder, vision=True),
    "pplx": write_pplx,
    "pplx-joint-27b": lambda folder: write_pplx(folder, joint="27b"),
    "pplx-joint-flash": lambda folder: write_pplx(folder, joint="flash"),
    "pplx-v1.3-flash": lambda folder: write_pplx(folder, joint="flash", version="1.3"),
    "d3-prefix-bidir": lambda folder: write_d3(folder, prefix_bidir=True),
    "d3": write_d3,
    "baselabs-elephant": lambda folder: write_baselabs(folder, shape="elephant"),
    "baselabs-mammoth": lambda folder: write_baselabs(folder, shape="mammoth"),
    "baselabs-joey": lambda folder: write_baselabs(folder, shape="joey"),
    "nemotron": write_nemotron,
    "h2o-v1.2.3": write_h2o,
    "h2o-v1.4": lambda folder: write_h2o(folder, two_way=True),
    "d1lfm3": write_d1lfm3,
    "d1": write_d1,
}
TEXT_ONLY = {"nemotron", "d1"}
# Clef answers from its joint head, which trains in the readouts' place.
HEADS = {"clef"}


@pytest.fixture(params=list(WRITERS))
def base(request, tmp_path):
    return WRITERS[request.param](tmp_path / f"tiny-{request.param}")


@pytest.fixture(params=[layout for layout in WRITERS if layout not in HEADS])
def reading_base(request, tmp_path):
    """A family that reads out."""
    return WRITERS[request.param](tmp_path / f"tiny-{request.param}")


@pytest.fixture(params=[layout for layout in WRITERS if layout not in TEXT_ONLY])
def image_base(request, tmp_path):
    """A family that takes images."""
    return WRITERS[request.param](tmp_path / f"tiny-{request.param}")


@contextmanager
def on_cpu():
    device = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(device)


def test_a_lora_fit_is_served_as_it_was_trained(base, tmp_path):
    data, validation = labelled(40), labelled(12)
    events = []
    # On the CPU: the GPU's float32 matmuls round fused and unfused weights apart.
    with on_cpu():
        result = fit(
            base, data, output=tmp_path / "fitted", method="lora", validation=validation,
            on_event=events.append,
        )  # fmt: skip
        scored = evaluate(tmp_path / "fitted", validation).models[0].questions
    assert result.kinds == ["lora", "calibrate"]
    training = result.report["training"]
    assert training["rank"] == 8 and training["scale"] == 2.0
    assert training["learning_rate"] == 1e-4 and training["targets"] == "mlp"
    assert len(training["epochs"]) <= 2 and training["kept"] in training["checks"]
    assert training["trainable_parameters"] > training["adapter_parameters"] > 0
    assert training["seconds_per_example"] > 0
    assert result.report["options"]["rank"] == 8
    assert result.report["calibration"]["questions"] == {"team": "temperature",
                                                         "urgent": "temperature"}  # fmt: skip
    assert any(e.stage == "train" and e.total for e in events)

    marker = json.loads((tmp_path / "fitted" / MARKER_FILE).read_text())
    assert marker["fit"]["kinds"] == ["lora", "calibrate"]
    assert marker["fit"]["lora"] == {"rank": 8, "scale": 2.0, "targets": "mlp"}
    tensors = mx.load(str(tmp_path / "fitted" / FIT_FILE))
    trained = "head" if mlx_decision.load(base).info()["family"] == "clef" else "readout"
    assert {name.split(".")[0] for name in tensors} == {"lora", trained, "calibration"}
    assert tensors["lora.scale"].item() == 2.0

    # The served folder (adapters fused) answers the report's questions as the
    # run scored them.
    for question_id, entry in result.metrics.items():
        after = entry["after"]
        assert scored[question_id]["accuracy"] == after["accuracy"]
        assert scored[question_id]["log_loss"] == pytest.approx(after["log_loss"], abs=2e-4)


def test_a_lora_fit_changes_the_network(reading_base, tmp_path):
    base = reading_base
    fit(base, labelled(40), output=tmp_path / "fitted", method="lora", epochs=1,
        calibration="none")  # fmt: skip
    request = {"state": "please refund", "questions": {"team": labelled(1)[0].request[
        "questions"]["team"]}}  # fmt: skip
    plain = mlx_decision.load(base).backend
    fitted = mlx_decision.load(tmp_path / "fitted").backend
    # The base network's hidden states and the fitted one's differ.
    checked = mlx_decision.load(base).check(request)
    before = plain.features(checked)["team"].hidden
    after = fitted.base.features(checked)["team"].hidden
    assert not mx.allclose(before, after, atol=1e-6).item()


def test_lora_fits_images(image_base, tmp_path):
    base = image_base
    folder = image_folder(tmp_path / "pets", 12)
    result = fit(base, folder, output=tmp_path / "fitted", method="lora", epochs=1)
    assert result.kinds == ["lora", "calibrate"]
    assert result.report["training"]["examples"] > 0
    model = mlx_decision.load(tmp_path / "fitted")
    red, blue = (
        model.decide("a picture", {"pet": PET}, images=[str(folder / "images" / name)])
        .answers["pet"]
        .probabilities
        for name in ("0.png", "1.png")
    )
    assert red != blue


def test_lora_fits_soft_labels(base, tmp_path):
    result = fits_both_ways(tmp_path, base, labelled(40), method="lora", epochs=1)
    assert result.kinds == ["lora", "calibrate"]


def test_a_cancelled_lora_fit_writes_nothing(base, tmp_path):
    output = tmp_path / "fitted"
    seen = []

    def on_event(event):
        seen.append(event)

    def cancel():
        return any(e.stage == "train" and e.step for e in seen)

    with pytest.raises(Cancelled):
        fit(base, labelled(40), output=output, method="lora", on_event=on_event, cancel=cancel)
    assert not output.exists()
    assert not any(path.name.startswith(".fitted") for path in tmp_path.iterdir())


def test_a_lora_fit_starts_from_a_fitted_base_readout(reading_base, tmp_path, monkeypatch):
    base = reading_base
    monkeypatch.setattr("mlx_decision.training.readout.STEPS", 100)
    data = labelled(40)
    fit(base, data, output=tmp_path / "readout", method="readout")
    readout = mx.load(str(tmp_path / "readout" / FIT_FILE))
    # A learning rate too small to move anything: the rows stay the readout fit's.
    fit(tmp_path / "readout", data, output=tmp_path / "lora", method="lora", epochs=1,
        learning_rate=1e-12)  # fmt: skip
    marker = json.loads((tmp_path / "lora" / MARKER_FILE).read_text())
    assert marker["base"] == json.loads((tmp_path / "readout" / MARKER_FILE).read_text())["base"]
    fitted = mx.load(str(tmp_path / "lora" / FIT_FILE))
    first = json.loads((tmp_path / "readout" / MARKER_FILE).read_text())["fit"]["questions"]
    second = marker["fit"]["questions"]
    for i, question in enumerate(first):
        if f"readout.{i}.rows" not in readout:
            continue
        j = second.index(question)
        assert mx.allclose(fitted[f"readout.{j}.rows"], readout[f"readout.{i}.rows"], atol=1e-6)
        assert mx.allclose(fitted[f"readout.{j}.bias"], readout[f"readout.{i}.bias"], atol=1e-6)


def release_head(base) -> dict:
    return mx.load(str(base / "joint_head.safetensors"))


def test_a_clef_lora_fit_trains_the_adapters_and_the_head_together(tmp_path):
    base = write_clef(tmp_path / "tiny-clef")
    result = fit(base, labelled(40), output=tmp_path / "fitted", method="lora", epochs=1,
                 learning_rate=1e-3)  # fmt: skip
    assert result.kinds == ["lora", "calibrate"]
    training = result.report["training"]
    assert training["head_start"] == "release"
    released = release_head(base)
    assert training["head_parameters"] == sum(value.size for value in released.values())
    assert training["trainable_parameters"] == (
        training["adapter_parameters"] + training["head_parameters"]
    )
    tensors = mx.load(str(tmp_path / "fitted" / FIT_FILE))
    # Both moved: the head off the release's, the adapters off zero.
    head = {name[5:]: value for name, value in tensors.items() if name.startswith("head.")}
    assert head.keys() == released.keys()
    assert any(not mx.allclose(head[name], released[name], atol=1e-6).item() for name in head)
    assert all(head[name].dtype == released[name].dtype for name in head)
    moved = [name for name, value in tensors.items()
             if name.endswith("lora_b") and mx.abs(value).max().item() > 0]  # fmt: skip
    assert moved
    # The folder serves: head loaded, adapters fused.
    model = mlx_decision.load(tmp_path / "fitted")
    assert model.info()["family"] == "clef"
    request = labelled(1)[0].request
    fitted = model.decide(request["state"], request["questions"]).answers
    plain = mlx_decision.load(base).decide(request["state"], request["questions"]).answers
    assert fitted["team"].probabilities != plain["team"].probabilities


def test_a_clef_lora_fit_starts_from_a_fitted_base_head(tmp_path):
    base = write_clef(tmp_path / "tiny-clef")
    data = labelled(40)
    # Several steps: the head fit's warm-up starts at a learning rate of zero.
    fit(base, labelled(120), output=tmp_path / "head", method="head", early_stop=False)
    trained = mx.load(str(tmp_path / "head" / FIT_FILE))
    # A learning rate too small to move anything: the head stays the head fit's.
    events = []
    result = fit(tmp_path / "head", data, output=tmp_path / "lora", method="lora", epochs=1,
                 learning_rate=1e-12, on_event=events.append)  # fmt: skip
    assert result.report["training"]["head_start"] == "fitted"
    assert any(e.message == "the head starts from head's" for e in events)
    marker = json.loads((tmp_path / "lora" / MARKER_FILE).read_text())
    assert marker["base"] == json.loads((tmp_path / "head" / MARKER_FILE).read_text())["base"]
    fitted = mx.load(str(tmp_path / "lora" / FIT_FILE))
    released = release_head(base)
    names = [name for name in trained if name.startswith("head.")]
    assert names
    for name in names:
        assert mx.allclose(fitted[name], trained[name], atol=1e-6).item()
    assert any(not mx.allclose(fitted[n], released[n[5:]], atol=1e-6).item() for n in names)
    # A LoRA fit as the base: its head belongs to its adapters, so the release's.
    again = fit(tmp_path / "lora", data, output=tmp_path / "again", method="lora", epochs=1,
                learning_rate=1e-12)  # fmt: skip
    assert again.report["training"]["head_start"] == "release"


def test_lora_settings_are_refused_where_they_do_not_apply(tmp_path):
    base = write_d3(tmp_path / "tiny-d3")
    with pytest.raises(ValueError, match="apply to lora"):
        fit(base, labelled(20), output=tmp_path / "x", method="readout", rank=4)
    with pytest.raises(ValueError, match="rank must be"):
        fit(base, labelled(20), output=tmp_path / "x", method="lora", rank=0)
    laya = write_marker(tmp_path / "tiny-laya", "laya")
    with pytest.raises(ValueError, match="cannot be fitted with lora"):
        fit(laya, labelled(20), output=tmp_path / "x", method="lora")


def test_a_lora_fit_on_a_quantized_copy_is_refused(tmp_path):
    from mlx_decision.convert import convert

    base = write_d3(tmp_path / "tiny-d3")
    copy = tmp_path / "tiny-d3-8bit"
    convert(base, copy, bits=8)
    with pytest.raises(ValueError, match="quantized copy"):
        fit(copy, labelled(20), output=tmp_path / "x", method="lora")
    assert not (tmp_path / "x").exists()


def test_the_summary_names_auto_s_pick_and_the_lora_path():
    from mlx_decision.training.console import method_lines

    takes = "minutes on a small model, hours on a large one"
    assert method_lines("readout", "auto", True) == [
        "  auto picked readout: trains the answer rows on the model's frozen features, seconds",
        f"  --method lora adapts the network itself: {takes}",
    ]
    assert method_lines("lora", "lora", True) == [f"  lora: adapts the network itself: {takes}"]
    assert method_lines("head", "auto", True, "clef") == [
        "  auto picked head: trains the decision head on the model's stored states",
        f"  --method lora adapts the network itself and trains the head with it: {takes}",
    ]
    assert method_lines("finetune", "auto", False) == [
        "  auto picked finetune: trains the model's own weights"
    ]
    assert method_lines("calibrate", "calibrate", True)[-1].startswith("  --method lora")


def test_training_fit_says_which_method_ran(tmp_path):
    from typer.testing import CliRunner

    from mlx_decision.cli import app
    from mlx_decision.data.format import write_examples

    base = write_d1lfm3(tmp_path / "tiny-d1lfm3")
    write_examples(tmp_path / "data.jsonl", labelled(40))
    args = ["training", "fit", "-m", str(base), "--data", str(tmp_path / "data.jsonl")]
    result = CliRunner().invoke(app, [*args, "-o", str(tmp_path / "out"), "--method", "lora",
                                      "--rank", "4", "--epochs", "1", "--yes"])  # fmt: skip
    assert result.exit_code == 0, result.output
    assert "  lora: adapts the network itself: minutes on a small model" in result.stderr
    assert "method: lora, then calibrate (rank 4, learning rate 0.0001;" in result.stdout
    shown = CliRunner().invoke(app, ["training", "fit", "--help"], terminal_width=200).output
    help_text = " ".join(shown.replace("│", " ").split())
    assert (
        "lora (Clef, pplx, d3, GLiDE, Base Labs, Nemotron, H2O-Lightning, d1 LFM3, d1:" in help_text
    )
    assert "--rank" in help_text and "four an epoch" in help_text
    assert "--learning-rate" in help_text


@pytest.mark.parametrize(
    ("layout", "reading", "other"),
    [
        ("h2o-v1.4", "two-way", "one-way"),
        ("h2o-v1.4", "one-way", "two-way"),
        ("nemotron", "accuracy", "throughput"),
        ("nemotron", "throughput", "accuracy"),
    ],
)
def test_a_lora_fit_records_its_reading_and_is_served_in_it(layout, reading, other, tmp_path):
    base = WRITERS[layout](tmp_path / "tiny")
    data, validation = labelled(40), labelled(12)
    # On the CPU: the GPU's float32 matmuls round fused and unfused weights apart.
    with on_cpu():
        result = fit(base, data, output=tmp_path / "fitted", method="lora", epochs=1,
                     validation=validation, reading=reading)  # fmt: skip
        scored = evaluate(tmp_path / "fitted", validation).models[0].questions
    marker = json.loads((tmp_path / "fitted" / MARKER_FILE).read_text())
    assert marker["fit"]["reading"] == reading
    assert marker["fit"]["kinds"] == ["lora", "calibrate"]
    # Served in the fit's reading without being asked, as the run scored it.
    model = mlx_decision.load(tmp_path / "fitted")
    assert model.backend.base.reading == reading
    for question_id, entry in result.metrics.items():
        assert scored[question_id]["accuracy"] == entry["after"]["accuracy"]
        assert scored[question_id]["log_loss"] == pytest.approx(
            entry["after"]["log_loss"], abs=2e-4
        )
    with pytest.raises(ValueError, match=f"fitted on {reading} reading"):
        mlx_decision.load(tmp_path / "fitted", reading=other)


def test_a_lora_fit_drops_the_prefixes_kept_from_before_it(tmp_path):
    """H2O one-way keeps computed prefixes between requests; after training they
    are another network's, so the fit's answers are scored on fresh ones."""
    base = write_h2o(tmp_path / "tiny-h2o")
    data, validation = labelled(40), labelled(12)
    with on_cpu():
        result = fit(base, data, output=tmp_path / "fitted", method="lora", epochs=1,
                     learning_rate=1e-2, validation=validation)  # fmt: skip
        scored = evaluate(tmp_path / "fitted", validation).models[0].questions
    changed = False
    for question_id, entry in result.metrics.items():
        assert scored[question_id]["log_loss"] == pytest.approx(
            entry["after"]["log_loss"], abs=2e-4
        )
        changed |= abs(entry["after"]["log_loss"] - entry["before"]["log_loss"]) > 1e-3
    assert changed


@pytest.mark.parametrize(
    ("layout", "family", "passes"),
    [
        # A joint request is one pass: both its questions train in it.
        ("clef", "clef", 16),
        ("pplx-joint-flash", "pplx", 16),
        ("baselabs-joey", "baselabs", 32),
        ("nemotron", "nemotron", 32),
        ("h2o-v1.4", "h2o", 32),
        ("d1", "d1", 32),
    ],
)
def test_training_fit_fits_with_lora(layout, family, passes, tmp_path):
    from typer.testing import CliRunner

    from mlx_decision.cli import app
    from mlx_decision.data.format import write_examples

    base = WRITERS[layout](tmp_path / f"tiny-{family}")
    write_examples(tmp_path / "data.jsonl", labelled(40))
    out = tmp_path / "out"
    args = ["training", "fit", "-m", str(base), "--data", str(tmp_path / "data.jsonl")]
    result = CliRunner().invoke(app, [*args, "-o", str(out), "--method", "lora", "--epochs", "1",
                                      "--yes"])  # fmt: skip
    assert result.exit_code == 0, result.output
    assert "method: lora, then calibrate (rank 8, learning rate 0.0001;" in result.stdout
    readout = CliRunner().invoke(app, [*args, "-o", str(tmp_path / "readout"), "--yes"])
    does = "and trains the head with it" if family == "clef" else "itself: minutes"
    assert "  --method lora adapts the network itself" in readout.stderr
    assert does in readout.stderr
    marker = json.loads((out / MARKER_FILE).read_text())
    assert marker["fit"]["kinds"] == ["lora", "calibrate"]
    report = json.loads((out / "training.json").read_text())
    assert report["data"]["fit"] == 16 and report["training"]["examples"] == passes
    model = mlx_decision.load(out)
    assert model.info()["family"] == family
    request = labelled(1)[0].request
    assert model.decide(request["state"], request["questions"]).answers.keys() == {
        "team",
        "urgent",
    }


def test_a_text_only_family_s_lora_fit_refuses_images(tmp_path):
    from mlx_decision.training import lora, plan

    base = write_d1(tmp_path / "tiny-d1")
    assert plan.lora_parameters(base) == lora.add_adapters(mlx_decision.load(base).backend)
    folder = image_folder(tmp_path / "pets", 12)
    with pytest.raises(ValueError, match="images"):
        fit(base, folder, output=tmp_path / "fitted", method="lora", epochs=1)
    assert not (tmp_path / "fitted").exists()


@pytest.mark.parametrize("nax", [True, False])
def test_the_lora_estimate_counts_adapters_the_largest_step_and_kept_images(
    image_base, nax, tmp_path, monkeypatch
):
    """Without NAX the step holds the gated delta rule's state for each of its
    tokens (the families with DeltaNet layers)."""
    from mlx_decision.data.dataset import read_for
    from mlx_decision.data.format import training_splits
    from mlx_decision.training import lora, plan

    monkeypatch.setattr(plan, "gpu_has_nax", lambda: nax)
    base = image_base
    model = mlx_decision.load(base)
    assert plan.lora_parameters(base) == lora.add_adapters(model.backend)
    folder = image_folder(tmp_path / "pets", 12)
    examples = read_for(folder).examples
    # Image tokens from the headers, as the loaded model counts them.
    count = plan.lora_image_tokens(model.backend.family, base, {})
    for example in examples[:2]:
        passes = model.backend.training_passes(model.check(example.request))
        frozen = passes[0].frozen
        # The vision tower's rows: after the head's inputs, the prefix length
        # (Base Labs, d3's prefix_bidir) or the set. Clef's count holds the
        # image's start and end tokens too.
        family = model.backend.family
        after = family in ("clef", "baselabs", "d1lfm3") or isinstance(frozen[0], int)
        rows = frozen[1] if after else frozen[0]
        assert count(example.request["images"][0]) == rows.shape[0] + 2 * (family == "clef")
    splits = training_splits(examples, holdout=0.2)
    longest, kept = plan.lora_tokens(splits.fit + splits.dev, base, {})
    assert kept == sum(count(e.request["images"][0]) for e in splits.fit + splits.dev)
    hidden, _, layers = plan.lora_sizes(base)
    lora_estimate = plan.estimate(["lora", "calibrate"], base, {}, splits)
    calibrate = plan.estimate(["calibrate"], base, {}, splits)
    every, _ = plan.lora_tokens(splits.holdout + splits.fit + splits.dev, base, {})
    step = plan.lora_step_tokens(splits.holdout + splits.fit + splits.dev, base, {})
    assert step == every  # passes with images run one at a time
    extra = (
        plan.lora_parameters(base) * plan.LORA_PARAMETER_BYTES
        + plan.LORA_STEP_BYTES
        + plan.LORA_TOKEN_BYTES * step * hidden * layers
        + kept * hidden * plan.FEATURE_BYTES
    )
    if not nax:
        extra += step * plan.delta_state_bytes(base)
    if family == "clef":  # its head trains with the adapters
        extra += plan.head_parameters(base)[0] * plan.HEAD_PARAMETER_BYTES
    assert lora_estimate.peak_bytes == calibrate.peak_bytes + extra
    assert longest <= every


def test_a_lora_fit_over_the_working_set_names_the_readout_fit(tmp_path, monkeypatch):
    from mlx_decision.memory import ModelTooLargeError
    from mlx_decision.training.fitting import prepare

    base = write_d3(tmp_path / "tiny-d3")
    prepared = prepare(base, labelled(40))
    readout = prepared.estimate(["readout", "calibrate"], False).peak_bytes
    assert prepared.estimate(["lora", "calibrate"], False).peak_bytes > readout
    monkeypatch.setattr("mlx_decision.memory.working_set", lambda: readout)
    with pytest.raises(ModelTooLargeError) as error:
        fit(base, labelled(40), output=tmp_path / "fit", method="lora")
    assert "What would fit: a readout fit (--method readout, about" in str(error.value)
    assert not (tmp_path / "fit").exists()
    # Clef's lighter fit is its head fit.
    clef = write_clef(tmp_path / "tiny-clef")
    prepared = prepare(clef, labelled(40))
    head = prepared.estimate(["head", "calibrate"], False).peak_bytes
    assert prepared.estimate(["lora", "calibrate"], False).peak_bytes > head
    monkeypatch.setattr("mlx_decision.memory.working_set", lambda: head)
    with pytest.raises(ModelTooLargeError) as error:
        fit(clef, labelled(40), output=tmp_path / "fit", method="lora")
    assert "What would fit: a head fit (--method head, about" in str(error.value)


def test_a_lora_fit_checks_its_memory_again_with_the_counted_step(tmp_path, monkeypatch):
    """The guess passes the check before loading; the passes, once made, hold
    more tokens than guessed, and the run is refused before its first step."""
    from mlx_decision.memory import ModelTooLargeError, required_bytes
    from mlx_decision.training import plan
    from mlx_decision.training.fitting import prepare

    base = write_d3(tmp_path / "tiny-d3")
    monkeypatch.setattr(plan, "lora_step_tokens", lambda *args: 0)
    prepared = prepare(base, labelled(40))
    kinds = ["lora", "calibrate"]
    budget = round(required_bytes(base, {})) + prepared.extra(kinds, False)
    steps = []
    monkeypatch.setattr("mlx_decision.training.lora.train", lambda *a, **k: steps.append(1))
    monkeypatch.setattr("mlx_decision.memory.working_set", lambda: budget)
    with pytest.raises(ModelTooLargeError, match="for training"):
        fit(base, labelled(40), output=tmp_path / "fit", method="lora")
    assert not steps and not (tmp_path / "fit").exists()


def test_a_lora_fit_reports_its_counted_step(base, tmp_path):
    from mlx_decision.training import plan

    events = []
    result = fit(base, labelled(40), output=tmp_path / "fit", method="lora", epochs=1,
                 on_event=events.append)  # fmt: skip
    counted = result.report["training"]["step_tokens"]
    assert counted > 0
    guess = plan.lora_step_tokens(labelled(40), base, {})
    larger = [e for e in events if e.message and "largest training step" in e.message]
    assert bool(larger) == (counted > guess)


def test_the_largest_lora_step_is_a_full_text_batch(tmp_path):
    """Text passes go in batches of up to 16 rows and 4,096 padded tokens; a
    longer pass alone; a pass with images alone."""
    from mlx_decision.data.format import Example
    from mlx_decision.training import lora, plan

    base = write_d3(tmp_path / "tiny-d3")

    def rows(length: int, count: int = 20) -> list[Example]:
        question = {"type": "noul", "instructions": "x"}
        body = {"state": "w " * (length // 2), "questions": {"q": question}}
        return [Example(f"r{i}", body, {"q": "true"}) for i in range(count)]

    short = plan.lora_tokens(rows(100), base, {})[0]
    assert plan.lora_step_tokens(rows(100), base, {}) == lora.BATCH_ROWS * short
    middle = plan.lora_tokens(rows(4000), base, {})[0]
    assert plan.lora_step_tokens(rows(4000), base, {}) == (lora.BATCH_TOKENS // middle) * middle
    long = plan.lora_tokens(rows(40_000), base, {})[0]
    assert long > lora.BATCH_TOKENS
    assert plan.lora_step_tokens(rows(40_000), base, {}) == long
    assert plan.lora_step_tokens([], base, {}) == 0


@pytest.mark.parametrize(
    ("architecture", "release", "nax"),
    [
        ("applegpu_g17s", "26.2", True),
        ("applegpu_g17s", "26.1", False),
        ("applegpu_g14d", "26.7", False),
        ("applegpu_g17p", "26.2", False),
        ("applegpu_g18p", "27.0", True),
        ("something else", "26.2", False),
        ("applegpu_g17s", "", False),
    ],
)
def test_nax_as_mlx_tests_it(architecture, release, nax, monkeypatch):
    import platform

    import mlx.core as mx

    from mlx_decision.training import plan

    monkeypatch.setattr(mx, "device_info", lambda: {"architecture": architecture})
    monkeypatch.setattr(platform, "mac_ver", lambda: (release, ("", "", ""), "arm64"))
    plan.gpu_has_nax.cache_clear()
    try:
        assert plan.gpu_has_nax() is nax
    finally:
        plan.gpu_has_nax.cache_clear()


def test_the_delta_state_is_only_counted_for_deltanet_layers(tmp_path):
    from mlx_decision.training import plan

    assert plan.delta_state_bytes(write_d3(tmp_path / "d3")) > 0
    assert plan.delta_state_bytes(write_d1(tmp_path / "d1")) == 0
