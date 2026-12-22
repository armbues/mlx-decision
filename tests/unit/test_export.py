"""The fused export: ``convert`` on a LoRA-fitted model writes a fitted model whose
base, the weights with the adapters fused in, sits inside it. On the tiny
models: a plain export answers exactly as the fitted folder and without it,
a quantized one loads and serves, other fits are refused."""

import json
import shutil

import mlx.core as mx
import pytest
from test_readout_fit import labelled
from typer.testing import CliRunner

import mlx_decision
from mlx_decision.adapters import LoRALinear, fused_weight, read_adapters
from mlx_decision.cli import app
from mlx_decision.convert import convert
from mlx_decision.events import Cancelled
from mlx_decision.export import WEIGHTS
from mlx_decision.fitted import FIT_FILE, BaseModelError, open_folder
from mlx_decision.pool import discover
from mlx_decision.registry import MARKER_FILE
from mlx_decision.training import evaluate, fit
from tiny_models import (
    write_baselabs,
    write_clef,
    write_d1,
    write_d1lfm3,
    write_d3,
    write_glide,
    write_h2o,
    write_nemotron,
    write_pplx,
)

WRITERS = {
    "clef": write_clef,
    "pplx": lambda folder: write_pplx(folder, joint="flash"),
    "d3": write_d3,
    "glide": lambda folder: write_glide(folder, "0.8b"),
    "baselabs": lambda folder: write_baselabs(folder, shape="joey"),
    "nemotron": write_nemotron,
    "h2o": lambda folder: write_h2o(folder, two_way=True),
    "d1lfm3": write_d1lfm3,
    "d1": write_d1,
}
# The families convert quantizes; the others are exported as stored.
QUANTIZED = ("clef", "pplx", "d3", "glide", "baselabs", "nemotron", "h2o")
REQUESTS = [example.request for example in labelled(4)]


def lora_fit(tmp_path, family: str = "d3", **options):
    base = WRITERS[family](tmp_path / f"tiny-{family}")
    fitted = tmp_path / "fitted"
    fit(base, labelled(40), output=fitted, method="lora", epochs=1, learning_rate=1e-3, **options)
    return base, fitted


def answers(model) -> list[dict]:
    """Every option's probability, per request and question."""
    return [model.backend.score(model.check(request)).probabilities for request in REQUESTS]


@pytest.mark.parametrize("family", list(WRITERS))
def test_a_plain_export_answers_as_the_fitted_model_without_its_base(family, tmp_path):
    base, fitted = lora_fit(tmp_path, family)
    expected = answers(mlx_decision.load(fitted))
    stored = mx.load(str(fitted / FIT_FILE))
    out = convert(fitted, tmp_path / "export")
    assert sorted(path.name for path in out.iterdir()) == [
        FIT_FILE, MARKER_FILE, "training.json", WEIGHTS,
    ]  # fmt: skip
    marker = json.loads((out / MARKER_FILE).read_text())
    assert marker["base"] == {"path": WEIGHTS}
    trained = "head" if family == "clef" else "readout"
    assert marker["fit"]["kinds"] == [trained, "calibrate"] and "lora" not in marker["fit"]
    origin = json.loads((fitted / MARKER_FILE).read_text())
    assert marker["export"] == {
        "fit": "fitted",
        "kinds": ["lora", "calibrate"],
        "base": origin["base"],
        "fingerprint": origin["fingerprint"],
        "lora": {"rank": 8, "scale": 2.0, "targets": "mlp"},
    }
    assert marker["fit"]["metrics"] == origin["fit"]["metrics"]
    # The fit's other parts, as they were; the adapters are in the weights now.
    kept = mx.load(str(out / FIT_FILE))
    assert kept.keys() == {name for name in stored if not name.startswith("lora.")}
    assert all(mx.array_equal(kept[name], stored[name]).item() for name in kept)
    assert json.loads((out / "training.json").read_text()) == json.loads(
        (fitted / "training.json").read_text()
    )
    # It moves as one folder, and neither the base nor the fit is needed.
    moved = tmp_path / "elsewhere" / "moved"
    moved.parent.mkdir()
    out.rename(moved)
    shutil.rmtree(base)
    shutil.rmtree(fitted)
    model = mlx_decision.load(moved)
    assert model.info()["family"] == family
    assert answers(model) == expected
    # The weights alone are a plain model of the family, without the fit's parts.
    plain = mlx_decision.load(moved / WEIGHTS)
    assert plain.info()["family"] == family and "fit" not in plain.info()


@pytest.mark.parametrize("family", QUANTIZED)
def test_a_quantized_export_loads_and_serves(family, tmp_path):
    # Without the closing calibration: on easy labels its temperature is the
    # smallest allowed, which multiplies the 8-bit rounding by 20.
    _, fitted = lora_fit(tmp_path, family, calibration="none")
    expected = answers(mlx_decision.load(fitted))
    out = convert(fitted, tmp_path / "q8", bits=8)
    inner = json.loads((out / WEIGHTS / MARKER_FILE).read_text())
    assert inner["family"] == family and inner["quantization"]["bits"] == 8
    assert inner["fused"] == {"rank": 8, "scale": 2.0}
    assert inner["source"] == f"tiny-{family}"
    model = mlx_decision.load(out)
    assert model.info()["precision"] == "8-bit"
    found = answers(model)
    for got, want in zip(found, expected, strict=True):
        assert got.keys() == want.keys()
        for question_id in want:
            for option, value in want[question_id].items():
                assert got[question_id][option] == pytest.approx(value, abs=0.05)
    # Measured against the fitted model as any two models are.
    scored = evaluate(out, labelled(12), compare=fitted)
    assert [entry.name for entry in scored.models] == ["q8", "fitted"]


def test_a_mixed_precision_export_sweeps_with_the_adapters_fused(tmp_path):
    _, fitted = lora_fit(tmp_path, "clef")
    seen = []
    out = convert(fitted, tmp_path / "mixed", target_bits=4.5,
                  progress=lambda *step: seen.append(step))  # fmt: skip
    inner = json.loads((out / WEIGHTS / MARKER_FILE).read_text())
    assert inner["mixed"]["target_bits"] == 4.5 and inner["fused"]["rank"] == 8
    assert seen and (out / WEIGHTS / "quantization_sensitivity.json").exists()
    assert answers(mlx_decision.load(out))[0].keys() == {"team", "urgent"}


@pytest.mark.parametrize("family", ["d1lfm3", "d1"])
def test_a_family_without_a_converter_is_exported_as_stored(family, tmp_path):
    base, fitted = lora_fit(tmp_path, family)
    with pytest.raises(ValueError, match=f"{family} models cannot be quantized: export without"):
        convert(fitted, tmp_path / "q8", bits=8)
    assert not (tmp_path / "q8").exists() and not (tmp_path / ".q8.partial").exists()
    out = convert(fitted, tmp_path / "export")
    # Every file of the base, the weight file's tensors named and typed as before.
    assert sorted(p.name for p in (out / WEIGHTS).iterdir()) == sorted(
        p.name for p in base.iterdir()
    )
    before = mx.load(str(base / "model.safetensors"))
    after = mx.load(str(out / WEIGHTS / "model.safetensors"))
    assert after.keys() == before.keys()
    assert all(after[name].dtype == before[name].dtype for name in before)
    changed = [name for name in before if not mx.array_equal(after[name], before[name]).item()]
    pairs, _ = read_adapters(fitted / FIT_FILE)
    assert len(changed) == len(pairs) > 0
    assert all("feed_forward" in name and "vision" not in name for name in changed)


def test_other_fits_and_exports_are_refused_with_the_reason(tmp_path, monkeypatch):
    monkeypatch.setattr("mlx_decision.training.readout.STEPS", 100)
    base = write_d3(tmp_path / "tiny-d3")
    readout = fit(base, labelled(40), output=tmp_path / "readout", method="readout").path
    with pytest.raises(ValueError, match="was fitted with readout, then calibrate: only a lora"):
        convert(readout, tmp_path / "x")
    calibrated = fit(base, labelled(40), output=tmp_path / "calibrated", method="calibrate").path
    with pytest.raises(ValueError, match="was fitted with calibrate: only a lora fit"):
        convert(calibrated, tmp_path / "x")
    lora = fit(base, labelled(40), output=tmp_path / "lora", method="lora", epochs=1).path
    out = convert(lora, tmp_path / "export")
    with pytest.raises(ValueError, match="is an export already"):
        convert(out, tmp_path / "x")
    assert not (tmp_path / "x").exists() and not (tmp_path / ".x.partial").exists()
    # Its weights convert as any model of the family.
    again = convert(out / WEIGHTS, tmp_path / "weights-q8", bits=8)
    assert mlx_decision.load(again).info()["precision"] == "8-bit"
    with pytest.raises(FileExistsError):
        convert(lora, out)


def test_an_export_without_its_weights_says_so(tmp_path):
    _, fitted = lora_fit(tmp_path)
    out = convert(fitted, tmp_path / "export")
    shutil.rmtree(out / WEIGHTS)
    with pytest.raises(BaseModelError, match="its weights folder weights is missing"):
        mlx_decision.load(out)


def test_an_h2o_export_is_served_in_its_fit_s_reading(tmp_path):
    _, fitted = lora_fit(tmp_path, "h2o", reading="one-way")
    out = convert(fitted, tmp_path / "export")
    model = mlx_decision.load(out)
    assert model.backend.base.reading == "one-way"
    assert answers(model) == answers(mlx_decision.load(fitted))
    with pytest.raises(ValueError, match="fitted on one-way reading"):
        mlx_decision.load(out, reading="two-way")


def test_a_cancelled_export_writes_nothing(tmp_path):
    _, fitted = lora_fit(tmp_path)
    seen = []
    with pytest.raises(Cancelled):
        convert(fitted, tmp_path / "export", on_event=seen.append,
                cancel=lambda: any(event.stage == "convert" for event in seen))  # fmt: skip
    assert not (tmp_path / "export").exists() and not (tmp_path / ".export.partial").exists()


def test_adapters_that_do_not_fit_the_base_are_refused(tmp_path):
    _, fitted = lora_fit(tmp_path)
    tensors = mx.load(str(fitted / FIT_FILE))
    extra = {
        "lora.layers.99.mlp.gate_proj.lora_a": tensors["lora.layers.0.mlp.gate_proj.lora_a"],
        "lora.layers.99.mlp.gate_proj.lora_b": tensors["lora.layers.0.mlp.gate_proj.lora_b"],
    }
    mx.save_safetensors(str(fitted / FIT_FILE), {**tensors, **extra})
    with pytest.raises(ValueError, match="do not fit this model"):
        convert(fitted, tmp_path / "export")
    assert not (tmp_path / ".export.partial").exists()


def test_the_fused_weight_is_the_one_loading_makes():
    mx.random.seed(3)
    linear = LoRALinear(12, 6, 4, 2.0)
    linear.linear.weight = mx.random.normal((6, 12)).astype(mx.bfloat16)
    linear.lora_b = mx.random.normal((4, 6)) * 0.1
    fused = fused_weight(linear.linear.weight, linear.lora_a, linear.lora_b, 2.0)
    assert fused.dtype == mx.bfloat16
    assert mx.array_equal(fused, linear.fuse().weight).item()


def test_read_adapters_gives_pairs_and_refuses_broken_files(tmp_path):
    file = tmp_path / "fit.safetensors"
    a, b = mx.ones((8, 2)), mx.zeros((2, 4))
    mx.save_safetensors(str(file), {"lora.layers.0.mlp.up_proj.lora_a": a,
                                    "lora.layers.0.mlp.up_proj.lora_b": b,
                                    "lora.scale": mx.array(4.0), "readout.0.rows": a})  # fmt: skip
    pairs, scale = read_adapters(file)
    assert list(pairs) == ["layers.0.mlp.up_proj"] and scale == 4.0
    mx.save_safetensors(str(file), {"readout.0.rows": a})
    assert read_adapters(file) == ({}, 1.0)
    mx.save_safetensors(str(file), {"lora.layers.0.mlp.up_proj.lora_a": a,
                                    "lora.scale": mx.array(4.0)})  # fmt: skip
    with pytest.raises(ValueError, match="has no lora_b"):
        read_adapters(file)
    mx.save_safetensors(str(file), {"lora.layers.0.mlp.up_proj.lora_a": a})
    with pytest.raises(ValueError, match="have no scale"):
        read_adapters(file)


# What takes an export: the command line, a pool, a fit.


def test_convert_and_run_on_the_command_line(tmp_path):
    _, fitted = lora_fit(tmp_path)
    out = tmp_path / "out"
    result = CliRunner().invoke(app, ["convert", "-m", str(fitted), "-o", str(out), "-q"])
    assert result.exit_code == 0, result.output
    assert f"wrote {out}" in result.output
    assert json.loads((out / WEIGHTS / MARKER_FILE).read_text())["quantization"]["bits"] == 8
    asked = CliRunner().invoke(
        app, ["run", "-m", str(out), "-s", "please refund my order", "--noul", "Is it urgent?",
              "--json"],
    )  # fmt: skip
    assert asked.exit_code == 0, asked.output
    refused = CliRunner().invoke(app, ["convert", "-m", str(out), "-o", str(tmp_path / "again")])
    assert refused.exit_code != 0 and "is an export already" in refused.output
    events = CliRunner().invoke(
        app, ["convert", "-m", str(fitted), "-o", str(tmp_path / "plain"), "--events"]
    )
    assert events.exit_code == 0, events.output
    last = json.loads(events.stdout.splitlines()[-1])
    assert last["stage"] == "done" and last["metrics"]["path"] == str(tmp_path / "plain")


def test_a_pool_takes_exports_each_with_its_own_weights(tmp_path):
    _, fitted = lora_fit(tmp_path)
    models = tmp_path / "models"
    convert(fitted, models / "first")
    convert(fitted, models / "second", bits=8)
    specs = discover([models])
    assert [spec.name for spec in specs] == ["first", "second"]
    assert all(spec.fit is not None and spec.family.name == "d3" for spec in specs)
    # A readout on fused weights shares them like any base, named after its export.
    assert [spec.base.name for spec in specs] == ["first-weights", "second-weights"]
    assert [spec.base.path for spec in specs] == [models / "first" / WEIGHTS,
                                                  models / "second" / WEIGHTS]  # fmt: skip
    assert open_folder(models / "first").base_name == "first-weights"


def test_a_fit_starts_from_an_export_s_weights(tmp_path, monkeypatch):
    monkeypatch.setattr("mlx_decision.training.readout.STEPS", 100)
    _, fitted = lora_fit(tmp_path)
    out = convert(fitted, tmp_path / "export")
    with pytest.raises(ValueError, match="holds the weights this fit starts from"):
        fit(out, labelled(40), output=out, method="readout", overwrite=True)
    assert (out / WEIGHTS).is_dir()
    again = fit(out, labelled(40), output=tmp_path / "again", method="readout").path
    marker = json.loads((again / MARKER_FILE).read_text())
    assert marker["base"] == {"path": str((out / WEIGHTS).resolve())}
    assert marker["fit"]["kinds"] == ["readout", "calibrate"]
    assert answers(mlx_decision.load(again))[0].keys() == {"team", "urgent"}
    # The weights folder as the base, by its own path: the same.
    direct = fit(out / WEIGHTS, labelled(40), output=tmp_path / "direct", method="readout").path
    assert json.loads((direct / MARKER_FILE).read_text())["base"] == marker["base"]


def test_the_studio_lists_an_export_with_where_it_came_from(tmp_path):
    from fastapi.testclient import TestClient

    from mlx_decision.config import Config
    from mlx_decision.pool import ModelPool
    from mlx_decision.studio import create_studio

    base, fitted = lora_fit(tmp_path)
    models = tmp_path / "models"
    convert(fitted, models / "support-q8", bits=8)
    shutil.copytree(base, models / "tiny-d3")
    pool = ModelPool(discover([models]), budget=10**9)
    app = create_studio(pool, workspace=tmp_path / "ws", config=Config(tmp_path / "config.toml"))
    with TestClient(app, base_url="http://127.0.0.1:8000", client=("127.0.0.1", 50000)) as client:
        client.get(f"/?token={app.state.session.token}")
        listed = {m["name"]: m for m in client.get("/studio/api/models").json()["models"]}
        assert list(listed) == ["support-q8", "tiny-d3"]
        export = listed["support-q8"]
        assert export["fitted"] and export["family"] == "d3" and export["error"] is None
        assert export["base"] == "support-q8-weights"
        assert export["export"] == {"fit": "fitted", "base": str(base)}
        assert listed["tiny-d3"]["export"] is None
        body = {**REQUESTS[0], "model": "support-q8"}
        answered = client.post("/v1/systemone", json=body)
        assert answered.status_code == 200, answered.text
        assert answered.json()["answers"].keys() == {"team", "urgent"}
