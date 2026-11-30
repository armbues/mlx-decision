"""The training rule in spans (GPUs without NAX) against the whole pass."""

import mlx.core as mx
import pytest

from mlx_decision.backbones.qwen3_5 import gated_delta


def _inputs(length):
    mx.random.seed(0)
    shape = (1, length)
    return dict(
        q=mx.random.normal((*shape, 2, 128)) * 0.1,
        k=mx.random.normal((*shape, 2, 128)) * 0.1,
        v=mx.random.normal((*shape, 4, 64)),
        a=mx.random.normal((*shape, 4)),
        b=mx.random.normal((*shape, 4)),
        A_log=mx.random.normal((4,)) * 0.1,
        dt_bias=mx.random.normal((4,)) * 0.1,
    )


def _loss_and_grads(inputs):
    names = ["q", "k", "v", "a", "b"]

    def loss(*arrays):
        y, state = gated_delta.gated_delta_training(*arrays, inputs["A_log"], inputs["dt_bias"])
        return (y * y).sum() + (state * state).sum()

    value, grads = mx.value_and_grad(loss, argnums=tuple(range(5)))(*[inputs[n] for n in names])
    return value.item(), grads


@pytest.mark.parametrize("length", [100, 64, 20])
def test_training_in_spans_matches_the_whole_pass(length, monkeypatch):
    inputs = _inputs(length)
    monkeypatch.setattr(gated_delta, "gpu_has_nax", lambda: True)
    whole, whole_grads = _loss_and_grads(inputs)
    monkeypatch.setattr(gated_delta, "gpu_has_nax", lambda: False)
    monkeypatch.setattr(gated_delta, "TRAINING_SPAN", 32)
    spanned, spanned_grads = _loss_and_grads(inputs)
    assert spanned == pytest.approx(whole, rel=1e-6)
    for got, want in zip(spanned_grads, whole_grads, strict=True):
        assert mx.allclose(got, want, rtol=1e-5, atol=1e-6).item()


def test_a_pass_is_split_into_spans_only_without_nax(monkeypatch):
    calls = []
    real = mx.fast.gated_delta_update

    def counted(q, *rest):
        calls.append(q.shape[1])
        return real(q, *rest)

    monkeypatch.setattr(mx.fast, "gated_delta_update", counted)
    monkeypatch.setattr(gated_delta, "TRAINING_SPAN", 32)
    inputs = _inputs(100)
    for nax, spans in [(True, [100]), (False, [32, 32, 32, 4])]:
        calls.clear()
        monkeypatch.setattr(gated_delta, "gpu_has_nax", lambda nax=nax: nax)
        gated_delta.gated_delta_training(**inputs)
        assert calls == spans
