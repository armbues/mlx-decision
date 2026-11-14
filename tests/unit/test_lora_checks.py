"""A LoRA fit's long runs on the tiny d3: the dev loss checked four times an
epoch, the best check kept, the early stop after two worse checks, and a
stop that keeps what there is (a second one discards)."""

import io
import json
import os
import signal

import mlx.core as mx
import pytest
from test_readout_fit import labelled

import mlx_decision
from mlx_decision.fitted import FIT_FILE
from mlx_decision.registry import MARKER_FILE
from mlx_decision.training import Cancelled, fit, lora
from mlx_decision.training.console import format_fit, interrupt_stops, kept_line
from terminal import Terminal
from tiny_models import write_d3

# 120 examples: 48 train, each question a pass, 16 passes a step: 6 steps an epoch.
EXAMPLES = 120
STEPS = 6


@pytest.fixture
def base(tmp_path):
    return write_d3(tmp_path / "tiny-d3")


def scripted(monkeypatch, values):
    """Dev checks that measure ``values`` in turn (then the last one again), and
    the adapters as they were at each check."""
    seen, left = [], list(values)

    def dev_loss(backend, trainee, items):
        seen.append({name: mx.array(value) for name, value in lora.adapters(backend).items()})
        return left.pop(0) if len(left) > 1 else left[0]

    monkeypatch.setattr(lora, "dev_loss", dev_loss)
    return seen


@pytest.mark.parametrize(
    ("count", "steps"),
    [
        (1, {1}),
        (3, {3}),
        (4, {1, 2, 3, 4}),
        (6, {2, 3, 4, 6}),
        (8, {2, 4, 6, 8}),
        (100, {25, 50, 75, 100}),
    ],
)
def test_the_dev_loss_is_checked_four_times_an_epoch(count, steps):
    assert lora.check_steps(count) == steps


def test_the_best_check_is_kept_and_two_worse_ones_end_the_run(base, tmp_path, monkeypatch):
    seen = scripted(monkeypatch, [1.0, 0.8, 0.9, 0.85, 0.1])
    events = []
    result = fit(base, labelled(EXAMPLES), output=tmp_path / "fitted", method="lora", epochs=3,
                 calibration="none", on_event=events.append)  # fmt: skip
    training = result.report["training"]
    assert [c["dev_loss"] for c in training["checks"]] == [1.0, 0.8, 0.9, 0.85]
    assert [c["step"] for c in training["checks"]] == [2, 3, 4, 6]
    assert [c["epochs"] for c in training["checks"]] == [0.333, 0.5, 0.667, 1.0]
    assert training["kept"] == {"check": 2, "step": 3, "epochs": 0.5, "dev_loss": 0.8}
    assert training["stopped_early"] and "stopped" not in training
    assert "best_epoch" not in training
    assert training["epochs"] == [
        {"epoch": 1, "loss": training["epochs"][0]["loss"], "dev_loss": 0.85,
         "seconds": training["epochs"][0]["seconds"]}
    ]  # fmt: skip
    # The folder holds the adapters as they were at the kept check.
    stored = mx.load(str(tmp_path / "fitted" / FIT_FILE))
    assert len(seen) == 4
    for name, value in seen[1].items():
        assert mx.allclose(stored[f"lora.{name}"], value, atol=1e-7).item(), name
    assert any(not mx.allclose(seen[3][n], seen[1][n], atol=1e-7).item() for n in seen[1])
    checks = [e for e in events if e.stage == "train" and e.metrics and "check" in e.metrics]
    assert [e.metrics["best"] for e in checks] == [True, True, False, False]
    first = "dev check 1 at step 2 (0.333 epochs): dev loss 1.0, the best so far"
    assert checks[0].message == first
    assert checks[3].message.endswith("stopping early (two checks in a row worse than the best)")
    assert "kept the dev check at step 3 (0.5 of 3 epochs); stopped early" in format_fit(
        result.report, "fitted"
    )


def test_without_early_stop_every_check_runs_and_the_best_is_kept(base, tmp_path, monkeypatch):
    scripted(monkeypatch, [1.0, 0.9, 0.95, 0.97, 0.99, 0.5, 0.6, 0.7])
    result = fit(base, labelled(EXAMPLES), output=tmp_path / "fitted", method="lora", epochs=2,
                 calibration="none", early_stop=False)  # fmt: skip
    training = result.report["training"]
    assert len(training["checks"]) == 8 and not training["stopped_early"]
    assert training["kept"]["check"] == 6 and training["kept"]["step"] == STEPS + 3
    assert [row["dev_loss"] for row in training["epochs"]] == [0.97, 0.7]


def test_an_epoch_of_fewer_than_four_steps_is_checked_at_its_end(base, tmp_path):
    result = fit(base, labelled(40), output=tmp_path / "fitted", method="lora", epochs=2,
                 calibration="none", early_stop=False)  # fmt: skip
    training = result.report["training"]
    # 16 train examples, two questions each: two steps an epoch.
    assert [c["step"] for c in training["checks"]] == [2, 4]
    assert [c["epochs"] for c in training["checks"]] == [1.0, 2.0]


def stop_after(events, seen) -> bool:
    return any(seen(e) for e in events)


def is_check(event) -> bool:
    return event.stage == "train" and bool(event.metrics) and "check" in event.metrics


def test_a_stop_ends_the_training_and_the_fit_finishes_from_its_best_check(base, tmp_path):
    events = []
    result = fit(
        base, labelled(EXAMPLES), output=tmp_path / "fitted", method="lora", epochs=5,
        early_stop=False, on_event=events.append, stop=lambda: stop_after(events, is_check),
    )  # fmt: skip
    training = result.report["training"]
    # Stopped at the step after the first check, which is the only one, so kept.
    assert training["stopped"] == {"step": 2, "epochs": 0.333}
    assert training["kept"]["check"] == 1 and len(training["checks"]) == 1
    assert training["epochs"][0]["steps"] == 2 and training["epochs"][0]["dev_loss"] is not None
    assert not training["stopped_early"]
    said = [e.message for e in events if e.message]
    assert (
        "stopped at step 2: finishing from the dev check at step 2 (stop again to discard the run)"
        in said
    )
    # The run went on: calibration, scoring, the folder.
    assert result.kinds == ["lora", "calibrate"]
    assert [e.stage for e in events][-1] == "done"
    marker = json.loads((tmp_path / "fitted" / MARKER_FILE).read_text())
    assert marker["fit"]["kinds"] == ["lora", "calibrate"]
    request = labelled(1)[0].request
    answers = mlx_decision.load(tmp_path / "fitted").decide(request["state"], request["questions"])
    assert answers.answers.keys() == {"team", "urgent"}
    assert "; stopped at step 2" in format_fit(result.report, "fitted")


def test_a_stop_before_the_first_check_discards_and_says_so(base, tmp_path):
    events = []

    def stepped(event) -> bool:
        return event.stage == "train" and bool(event.step)

    with pytest.raises(Cancelled):
        fit(base, labelled(EXAMPLES), output=tmp_path / "fitted", method="lora",
            on_event=events.append, stop=lambda: stop_after(events, stepped))  # fmt: skip
    assert events[-1].message == "stopped before the first dev check: nothing to keep"
    assert not (tmp_path / "fitted").exists()
    assert not any(path.name.startswith(".fitted") for path in tmp_path.iterdir())


def test_a_cancel_after_a_stop_discards_the_run(base, tmp_path):
    events = []

    def finishing(event) -> bool:
        return event.stage in ("calibrate", "after")

    with pytest.raises(Cancelled):
        fit(
            base, labelled(EXAMPLES), output=tmp_path / "fitted", method="lora", epochs=5,
            on_event=events.append, stop=lambda: stop_after(events, is_check),
            cancel=lambda: stop_after(events, finishing),
        )  # fmt: skip
    assert any(e.message and e.message.startswith("stopped at step") for e in events)
    assert not (tmp_path / "fitted").exists()


def test_a_stop_cancels_a_kind_that_keeps_nothing(base, tmp_path):
    with pytest.raises(Cancelled):
        fit(base, labelled(40), output=tmp_path / "fitted", method="readout", stop=lambda: True)
    assert not (tmp_path / "fitted").exists()


def test_the_first_ctrl_c_stops_the_second_discards_and_the_third_interrupts():
    stream = io.StringIO()
    before = signal.getsignal(signal.SIGINT)
    with interrupt_stops(stream) as (stop, cancel):
        os.kill(os.getpid(), signal.SIGINT)
        assert stop.is_set() and not cancel.is_set()
        assert "stopping after the current step (Ctrl-C again to discard the run)" in (
            stream.getvalue()
        )
        os.kill(os.getpid(), signal.SIGINT)
        assert cancel.is_set()
        assert "discarding the run at its next step" in stream.getvalue()
        with pytest.raises(KeyboardInterrupt):
            os.kill(os.getpid(), signal.SIGINT)
    assert signal.getsignal(signal.SIGINT) is before


def test_the_report_names_the_kept_check():
    training = {"kept": {"check": 3, "step": 1200, "epochs": 0.75, "dev_loss": 1.1}}
    assert kept_line(training, 2) == "kept the dev check at step 1,200 (0.75 of 2 epochs)"
    assert kept_line(training | {"stopped": {"step": 1410, "epochs": 0.88}}, 2).endswith(
        "; stopped at step 1,410"
    )


def test_ctrl_c_in_the_terminal_keeps_a_lora_fit_s_best_check(base, tmp_path):
    from mlx_decision.data.format import write_examples

    write_examples(tmp_path / "data.jsonl", labelled(EXAMPLES))
    out = tmp_path / "out"
    # Epochs enough to be training still when Ctrl-C comes.
    term = Terminal(
        ["training", "fit", "-m", str(base), "--data", str(tmp_path / "data.jsonl"), "-o",
         str(out), "--method", "lora", "--epochs", "2000", "--no-early-stop", "--yes"],
        tmp_path,
    )  # fmt: skip
    term.expect("dev check 1 at step 2", timeout=120)
    term.send("\x03")
    text = term.expect("stopped at step", timeout=60)
    assert "stopping after the current step (Ctrl-C again to discard the run)" in text
    assert term.wait() == 0
    text = term.text()
    assert "kept the dev check at step" in text and "; stopped at step" in text
    report = json.loads((out / "training.json").read_text())
    assert report["training"]["stopped"]["step"] < 2000 * STEPS
    assert (out / MARKER_FILE).exists()
