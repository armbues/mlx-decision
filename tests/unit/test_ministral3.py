"""The Ministral 3 backbone (adapted from mlx-lm) on tiny random models, on the CPU."""

import json

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx.utils import tree_flatten

from mlx_decision.backbones.ministral3.load import load_text_model
from mlx_decision.backbones.ministral3.ministral3 import (
    DecoderLayer,
    Model,
    ModelArgs,
    attention_scale,
)
from mlx_decision.backbones.qwen3_5.cache import fork_cache, repeat_cache
from mlx_decision.backbones.qwen3_5.load import quantize_text_model, save_text_model
from mlx_decision.training.checkpoint import checkpointed
from tiny_models import nemotron_config, write_nemotron

VOCAB = 300
# transformers' own float32 rounding against float64 is 3e-5 on these models,
# and 1e-4 at 16,500 tokens; ours is as far from it.
CLOSE = 1e-4
CLOSE_LONG = 3e-4


@pytest.fixture(autouse=True)
def cpu():
    with mx.stream(mx.cpu):
        yield


def config(shape: str) -> dict:
    return {**nemotron_config(shape), "vocab_size": VOCAB}


def build(shape: str) -> Model:
    mx.random.seed(0)
    model = Model(ModelArgs.from_dict(config(shape)))
    for layer in model.language_model.layers:
        # Large enough for attention to be far from uniform.
        layer.self_attn.q_proj.weight *= 4
        layer.self_attn.k_proj.weight *= 4
    mx.eval(model.parameters())
    return model


@pytest.fixture(scope="module")
def models() -> dict[str, Model]:
    """One per shape; ``early`` scales its queries from token 64 on."""
    return {shape: build(shape) for shape in ("release", "early")}


def ids(n: int, start: int = 1) -> mx.array:
    return mx.array([[(start + 7 * i + i // 11) % VOCAB for i in range(n)]])


def far(a: mx.array, b: mx.array) -> float:
    return mx.abs(a - b).max().item()


def reference(model: Model, shape: str):
    """transformers' model with the same weights, attending both ways as the
    release sets it up."""
    torch = pytest.importorskip("torch")
    module = pytest.importorskip("transformers.models.ministral3.modeling_ministral3")
    settings = module.Ministral3Config(**{**config(shape), "is_causal": False})
    settings._attn_implementation = "sdpa"
    theirs = module.Ministral3Model(settings).eval()
    for layer in theirs.layers:
        layer.self_attn.is_causal = False
    weights = {
        name.removeprefix("language_model.model."): torch.from_numpy(np.array(value))
        for name, value in tree_flatten(model.parameters())
    }
    theirs.load_state_dict(weights, strict=True)

    def run(tokens: mx.array, mask: mx.array | None = None) -> mx.array:
        if mask is None:
            mask = mx.ones((1, 1, tokens.shape[1], tokens.shape[1]), dtype=mx.bool_)
        with torch.no_grad():
            out = theirs(
                input_ids=torch.from_numpy(np.array(tokens)).long(),
                attention_mask=torch.from_numpy(np.array(mask)),
                use_cache=False,
            )
        return mx.array(out.last_hidden_state.numpy())

    return run


@pytest.mark.parametrize("shape", ["release", "early"])
def test_hidden_states_equal_transformers(models, shape):
    x = ids(200)
    assert far(models[shape](x), reference(models[shape], shape)(x)) < CLOSE


def test_hidden_states_equal_transformers_past_the_original_length(models):
    x = ids(16_500)
    assert far(models["release"](x), reference(models["release"], "release")(x)) < CLOSE_LONG


@pytest.mark.parametrize("shape", ["release", "early"])
def test_a_first_block_equals_transformers_with_its_mask(models, shape):
    x, block = ids(150), 90
    seen = np.ones((1, 1, 150, 150), dtype=bool)
    seen[:, :, :block, block:] = False
    theirs = reference(models[shape], shape)(x, mx.array(seen))
    assert far(models[shape](x, first_block=mx.array([block])), theirs) < CLOSE


def test_every_token_sees_later_ones(models):
    x = ids(20)
    changed = mx.concatenate([x[:, :-1], x[:, -1:] + 1], axis=1)
    assert far(models["release"](x)[0, 0], models["release"](changed)[0, 0]) > 1e-4


def test_the_query_scale_grows_with_each_multiple_of_the_original_length():
    scale = attention_scale(6, 13, 0.1, 8)[:, 0].tolist()  # positions 13 to 18
    expected = [1 + 0.1 * np.log(1 + position // 8) for position in range(13, 19)]
    assert scale == pytest.approx(expected, abs=1e-6)
    assert attention_scale(8, 0, 0.1, 8).tolist() == [[1.0]] * 8


@pytest.mark.parametrize("shape", ["release", "early"])
@pytest.mark.parametrize("state", [1, 40, 64, 90])
def test_a_block_after_a_cache_equals_the_pass_with_a_first_block(models, shape, state):
    model, x = models[shape], ids(120)
    whole = model(x, first_block=mx.array([state]))
    cache = model.make_cache()
    parts = [model(x[:, :state], cache=cache), model(x[:, state:], cache=cache)]
    assert far(mx.concatenate(parts, axis=1), whole) < 2e-5


@pytest.mark.parametrize("cached", [0, 50])
def test_padded_rows_answer_as_alone(models, cached):
    """Right-padded rows, continuing from a repeated cache or not; the rows
    pass the length the queries are scaled from."""
    model = models["early"]
    prefix = model.make_cache()
    if cached:
        model(ids(cached), cache=prefix)
    rows = [ids(n, start)[0].tolist() for n, start in ((90, 3), (4, 50), (31, 90))]
    batch = mx.array([row + [0] * (90 - len(row)) for row in rows])
    lengths = mx.array([len(row) for row in rows])
    out = model(batch, cache=repeat_cache(prefix, 3) if cached else None, lengths=lengths)
    for index, row in enumerate(rows):
        alone = model(mx.array([row]), cache=fork_cache(prefix) if cached else None)
        assert far(out[index, : len(row)], alone[0]) < 2e-5, index
    # The cache the rows continued from is left as it was.
    if cached:
        assert [c.keys.shape[::2] for c in prefix] == [(1, cached)] * 3


def test_padded_rows_keep_their_first_blocks(models):
    model = models["early"]
    rows, blocks = [ids(80)[0].tolist(), ids(30, 9)[0].tolist()], [70, 12]
    batch = mx.array([rows[0], rows[1] + [0] * 50])
    out = model(batch, lengths=mx.array([80, 30]), first_block=mx.array(blocks))
    for index, (row, block) in enumerate(zip(rows, blocks, strict=True)):
        alone = model(mx.array([row]), first_block=mx.array([block]))
        assert far(out[index, : len(row)], alone[0]) < 2e-5


def test_input_embeddings_replace_the_token_ids(models):
    model, x = models["release"], ids(12)
    embedded = model.language_model.model.embed_tokens(x)
    assert mx.array_equal(model(x, embedded), model(x))


def test_what_it_does_not_do_is_refused(models):
    model, x = models["release"], ids(8)
    with pytest.raises(ValueError, match="position ids"):
        model(x, position_ids=mx.zeros((3, 1, 8)))
    cache = model.make_cache()
    model(x, cache=cache)
    with pytest.raises(ValueError, match="without cached tokens"):
        model(x, cache=cache, first_block=mx.array([2]))
    for change in (
        {"sliding_window": 4096},
        {"layer_types": ["full_attention", "sliding_attention", "full_attention"]},
    ):
        with pytest.raises(ValueError, match="sliding-window"):
            ModelArgs.from_dict({**config("release"), **change})


def test_checkpointed_gradients_equal_plain_ones(models):
    model, x = models["early"], ids(80)

    def loss(model):
        return model(x, first_block=mx.array([60]))[0, -1].square().sum()

    value_and_grad = nn.value_and_grad(model, loss)
    _, plain = value_and_grad(model)
    with checkpointed(DecoderLayer):
        _, again = value_and_grad(model)
    grads = dict(tree_flatten(plain))
    assert set(grads) == {name for name, _ in tree_flatten(model.parameters())}
    for name, value in tree_flatten(again):
        assert mx.allclose(value, grads[name], rtol=1e-4, atol=1e-5), name
    assert far(grads["language_model.model.layers.0.self_attn.q_proj.weight"], mx.array(0)) > 0


def test_a_release_folder_loads_without_its_lm_head(tmp_path):
    folder = write_nemotron(tmp_path / "release")
    model = load_text_model(folder)
    stored = {}
    for file in folder.glob("model*.safetensors"):
        stored |= mx.load(str(file))
    loaded = dict(tree_flatten(model.parameters()))
    assert {"language_model." + name for name in stored} - set(loaded) == {
        "language_model.lm_head.weight"
    }
    assert all(mx.array_equal(value, stored[name[15:]]) for name, value in loaded.items())
    assert not model.training


def test_half_precision_stays_half_precision(tmp_path, models):
    folder = tmp_path / "bf16"
    model = build("early")
    model.set_dtype(mx.bfloat16)
    save_text_model(model, folder, config("early"))
    loaded = load_text_model(folder)
    cache = loaded.make_cache()
    out = loaded(ids(80), cache=cache)
    assert out.dtype == cache[0].keys.dtype == mx.bfloat16
    # Rounding to bf16 moves the values by 0.05 (rms), as in PyTorch.
    moved = out.astype(mx.float32) - models["early"](ids(80))
    assert moved.square().mean().sqrt().item() < 0.1


def test_a_quantized_copy_loads_as_saved(tmp_path):
    folder = tmp_path / "8bit"
    model = build("early")
    entry = quantize_text_model(model, bits=8, group_size=32)
    save_text_model(model, folder, {**config("early"), "quantization": entry})
    loaded = load_text_model(folder)
    assert "scales" in loaded.language_model.model.embed_tokens
    assert mx.array_equal(loaded(ids(80)), model(ids(80)))
    (folder / "config.json").write_text(json.dumps(config("early")))
    with pytest.raises(ValueError):
        load_text_model(folder)
