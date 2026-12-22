"""Tiny random models with the real file layout, for tests without weights."""

import json
from pathlib import Path

import mlx.core as mx
from tokenizers import Tokenizer, decoders, models, pre_tokenizers

from mlx_decision.backbones.qwen3_5.load import save_text_model
from mlx_decision.backbones.qwen3_5.qwen3_5 import Model, ModelArgs
from mlx_decision.models.clef.head import JointSchemaHead

QWEN3_5 = {
    "model_type": "qwen3_5",
    "text_config": {
        "model_type": "qwen3_5_text",
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 4,
        "full_attention_interval": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "linear_num_value_heads": 4,
        "linear_num_key_heads": 2,
        "linear_key_head_dim": 16,
        "linear_value_head_dim": 16,
        "linear_conv_kernel_dim": 4,
        "vocab_size": 256,
        "tie_word_embeddings": False,
        "rope_parameters": {
            "mrope_interleaved": True,
            "mrope_section": [1, 1, 0],
            "partial_rotary_factor": 0.25,
            "rope_theta": 10000,
            "rope_type": "default",
        },
    },
}
CLEF_HEAD = {
    "hidden_size": 64,
    "width": 32,
    "routing_layers": 1,
    "layers": 1,
    "heads": 4,
    "feedforward": 64,
}
WORDS = ["[UNK]", "yes", "no", "billing", "technical", "sales", "STATE:", "OPTION"]
WORDS += ["<|vision_start|>", "<|image_pad|>", "<|vision_end|>"]
VISION = {
    "depth": 2,
    "hidden_size": 32,
    "intermediate_size": 48,
    "num_heads": 4,
    "in_channels": 3,
    "patch_size": 4,
    "temporal_patch_size": 2,
    "spatial_merge_size": 2,
    "out_hidden_size": 64,
    "num_position_embeddings": 36,
    "hidden_act": "gelu_pytorch_tanh",
}
# Patches of 4 x 4 merged 2 x 2: an image costs (H/8) x (W/8) tokens, 1 to 64.
PROCESSOR = {
    "image_processor": {
        "patch_size": 4,
        "merge_size": 2,
        "temporal_patch_size": 2,
        "size": {"shortest_edge": 64, "longest_edge": 4096},
        "image_mean": [0.5, 0.5, 0.5],
        "image_std": [0.5, 0.5, 0.5],
        "rescale_factor": 1 / 255,
    }
}


def qwen3_5(seed: int = 0) -> Model:
    mx.random.seed(seed)
    model = Model(ModelArgs.from_dict(QWEN3_5))
    mx.eval(model.parameters())
    return model


def write_clef(folder: Path, seed: int = 0, vision: bool = False) -> Path:
    """A Clef release folder: tiny backbone, head and a word-level tokenizer.

    With ``vision``, the folder also has a tiny vision tower in its own
    shard and a ``processor_config.json``, as the release does.
    """
    config = {**QWEN3_5, "vision_config": VISION} if vision else QWEN3_5
    save_text_model(qwen3_5(seed), folder, config)
    if vision:
        write_vision(folder, seed)
    head = JointSchemaHead(**CLEF_HEAD)
    mx.eval(head.parameters())
    head.save_weights(str(folder / "joint_head.safetensors"))
    (folder / "joint_head_config.json").write_text(json.dumps(CLEF_HEAD))
    tokenizer = Tokenizer(
        models.WordLevel({word: i for i, word in enumerate(WORDS)}, unk_token="[UNK]")
    )
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.save(str(folder / "tokenizer.json"))
    (folder / "LICENSE").write_text("test licence\n")
    return folder


def write_vision(folder: Path, seed: int) -> None:
    from mlx_decision.backbones.qwen3_5.vision import VisionArgs, VisionModel, save_vision_model

    mx.random.seed(seed + 1)
    model = VisionModel(VisionArgs.from_config({"vision_config": VISION}))
    mx.eval(model.parameters())
    save_vision_model(model, folder)
    (folder / "processor_config.json").write_text(json.dumps(PROCESSOR))


PPLX_TEXT = {
    **QWEN3_5["text_config"],
    "num_hidden_layers": 8,
    "head_dim": 64,
    "vocab_size": 248320,  # the release's, so real token ids can be fed in
    "rope_parameters": {**QWEN3_5["text_config"]["rope_parameters"], "mrope_section": [3, 3, 2]},
}
PPLX_VISION = {
    "depth": 2,
    "hidden_size": 32,
    "intermediate_size": 64,
    "num_heads": 2,
    "in_channels": 3,
    "patch_size": 16,
    "temporal_patch_size": 2,
    "spatial_merge_size": 2,
    "out_hidden_size": 64,
    "num_position_embeddings": 16,
    "hidden_act": "gelu_pytorch_tanh",
    "deepstack_visual_indexes": [],
    "model_type": "qwen3_5_vision",
    "rope_parameters": {"rope_theta": 10000.0, "rope_type": "axial"},
}
PPLX_CONFIG = {
    "architectures": ["Qwen3_5Model"],
    "model_type": "qwen3_5",
    "image_token_id": 248056,
    "video_token_id": 248057,
    "vision_start_token_id": 248053,
    "vision_end_token_id": 248054,
    "tie_word_embeddings": False,
    "text_config": {
        **PPLX_TEXT,
        "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 2,
        "mtp_num_hidden_layers": 0,
        "attn_output_gate": True,
        "rms_norm_eps": 1e-6,
        "hidden_act": "silu",
        "max_position_embeddings": 262144,
        "partial_rotary_factor": 0.25,
    },
    "vision_config": PPLX_VISION,
}
# The release's small files that describe its prompt and answers.
PPLX_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "processor_config.json",
    "decision_config.json",
)


# pplx v1.2: the joint request format's files, and how each release's
# config differs from v1.1's (the 27B is v1.1's shape; flash ties its
# embeddings and has no BOS token). Keys transformers does not read are
# kept, so loading must ignore them too.
PPLX_JOINT_FILES = PPLX_FILES + ("joint_config.json",)
PPLX_JOINT_PROTOCOL = {
    "version": 3,
    "template": "joint-question-inline-readout-v1",
    "marker": "<|fim_suffix|>",
    "readout_offset": 0,
    "max_questions": None,
    "max_length": None,
    "usage": "nonpadding_joint_sequence_including_template_and_image_positions",
}
PPLX_JOINT_SHAPES = {
    "27b": {
        "top": {"language_model_only": False},
        "text": {"bos_token_id": 248044, "output_gate_type": "swish"},
        "temperature": 1.3823494677922652,
    },
    "flash": {
        "top": {"tie_word_embeddings": True},
        "text": {"bos_token_id": None, "tie_word_embeddings": True},
        "temperature": 1.5539092221462472,
    },
}
# pplx v1.3: request format version 4 (one sequence per question), the
# separator after the state, and each release's new temperature; configs and
# weights are v1.2's shapes.
PPLX_V13_PROTOCOL = {
    "version": 4,
    "template": "joint-chunked-readout-v1",
    "marker": "<|fim_suffix|>",
    "readout_offset": 0,
    "max_questions": None,
    "max_length": None,
    "usage": "nonpadding_joint_sequence_including_template_and_image_positions",
    "separator": "<|fim_middle|>",
}
PPLX_V13_TEMPERATURES = {"27b": 1.2263882168038833, "flash": 1.3302962111834522}
PPLX_CODES = [chr(65 + i) for i in range(26)]
PPLX_CODES += [a + b for a in PPLX_CODES for b in PPLX_CODES][: 255 - 26]
PPLX_SPECIAL = ["<|im_start|>", "<|im_end|>", "<think>", "</think>"]
PPLX_SPECIAL += ["<|vision_start|>", "<|image_pad|>", "<|vision_end|>"]
PPLX_WORDS = ["[UNK]", "system", "user", "assistant", "State", "Question", "Options", ":"]
PPLX_WORDS += ["billing", "technical", "sales", "refund", "please", "crash", "now"]
PPLX_JOINT_SPECIAL = ["<|fim_suffix|>", "<|endoftext|>"]


def write_pplx_tokenizer(folder: Path, joint: str | None = None, version: str = "1.2") -> None:
    """A word-level tokenizer and decision config for a pplx folder without release files.

    ``joint`` (``"27b"`` or ``"flash"``) writes v1.2's files instead: the
    marker among the special tokens, decision config format 2 with the
    release's temperature and image maximum, ``joint_config.json`` and a
    ``tokenizer_config.json`` naming the tokens the prompt escapes.
    ``version="1.3"`` with ``joint`` writes v1.3's: the separator among the
    special tokens, the request format version 4 and the new keys.
    """
    v13 = bool(joint) and version == "1.3"
    special = PPLX_SPECIAL + (PPLX_JOINT_SPECIAL if joint else [])
    special += ["<|fim_middle|>"] if v13 else []
    words = PPLX_WORDS + special + PPLX_CODES
    tokenizer = Tokenizer(
        models.WordLevel({word: i for i, word in enumerate(words)}, unk_token="[UNK]")
    )
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.add_special_tokens(special)
    tokenizer.save(str(folder / "tokenizer.json"))
    config = {
        "format_version": 1,
        "codes": PPLX_CODES,
        "token_ids": [words.index(code) for code in PPLX_CODES],
        "temperature": 1.0087417621345625,
        "attention_mode": "noncausal_full_attention",
        "pooling": "last",
    }
    if joint:
        config |= {
            "format_version": 2,
            "temperature": PPLX_JOINT_SHAPES[joint]["temperature"],
            "max_pixels": 1638400,
        }
        protocol = PPLX_JOINT_PROTOCOL
        if v13:
            protocol = PPLX_V13_PROTOCOL
            config |= {
                "temperature": PPLX_V13_TEMPERATURES[joint],
                "model_type": "qwen3_5",
                "training_objective": {"distillation": 1.0, "readout_frozen": True},
            }
        (folder / "joint_config.json").write_text(json.dumps(protocol, indent=2) + "\n")
        tokenizer_config = {
            "eos_token": "<|im_end|>",
            "pad_token": "<|endoftext|>",
            "bos_token": None,
            "unk_token": None,
            "model_specific_special_tokens": {
                "image_token": "<|image_pad|>",
                "vision_bos_token": "<|vision_start|>",
                "vision_eos_token": "<|vision_end|>",
            },
        }
        (folder / "tokenizer_config.json").write_text(json.dumps(tokenizer_config, indent=2) + "\n")
    (folder / "decision_config.json").write_text(json.dumps(config, indent=2) + "\n")


def _random(name: str, shape: tuple[int, ...], seed: int):
    """Weights drawn with NumPy, seeded by name, so they never depend on the MLX version."""
    import zlib

    import numpy as np

    rng = np.random.default_rng([seed, zlib.crc32(name.encode())])
    if len(shape) == 1:
        return rng.uniform(-0.3, 0.3, shape).astype(np.float32)
    return rng.normal(0, 0.05, shape).astype(np.float32)


def write_pplx(
    folder: Path,
    seed: int = 0,
    files_from: Path | None = None,
    joint: str | None = None,
    version: str = "1.2",
) -> Path:
    """A pplx release folder: tiny backbone with vision tower and readout, float32.

    Names and layouts are the release's (``language_model.*`` and
    ``visual.*`` without a ``model.`` prefix, PyTorch's convolution kernels,
    no ``lm_head``), the vision tower shares the first shard with the
    embeddings, as in the release. The vocabulary has the release's size;
    ``files_from`` (a release folder) supplies the tokenizer, processor and
    decision config. Without it the folder gets a word-level tokenizer
    (``PPLX_WORDS``, the prompt's special tokens and the answer codes) and a
    decision config with the release's codes and temperature.

    ``joint`` makes a v1.2 folder in the shape of that release (``"27b"``
    or ``"flash"``, ``PPLX_JOINT_SHAPES``): the same tiny weights, the
    release's config differences and the joint request format's files.
    With ``version="1.3"`` (and ``joint``) the folder is v1.3's: the same
    weights' shapes, with v1.3's files (``files_from`` a v1.3 release) or
    their word-level stand-ins.
    """
    import shutil

    from mlx.utils import tree_flatten

    if version not in ("1.2", "1.3") or (version == "1.3" and not joint):
        raise ValueError(f"version {version!r} needs joint and is 1.2 or 1.3")

    from mlx_decision.backbones.qwen3_5.vision import VisionArgs, VisionModel

    # Lazily built: only the names and shapes are used, nothing is allocated.
    text = Model(ModelArgs.from_dict({"model_type": "qwen3_5", "text_config": PPLX_TEXT}))
    vision = VisionModel(VisionArgs.from_config(PPLX_CONFIG))
    shapes = {}
    for name, value in tree_flatten(text.parameters()):
        if name.startswith("language_model.lm_head"):
            continue
        shape = tuple(value.shape)
        if "conv1d.weight" in name:
            shape = (shape[0], shape[2], shape[1])
        shapes[name.replace("language_model.model.", "language_model.", 1)] = shape
    for name, value in tree_flatten(vision.parameters()):
        shape = tuple(value.shape)
        if name == "patch_embed.proj.weight":
            v = PPLX_VISION
            patch = (v["in_channels"], v["temporal_patch_size"], v["patch_size"], v["patch_size"])
            shape = (shape[0], *patch)
        shapes[f"visual.{name}"] = shape

    first = {n for n in shapes if n.startswith(("visual.", "language_model.embed_tokens."))}
    shards = {
        "model-00001-of-00002.safetensors": sorted(first),
        "model-00002-of-00002.safetensors": sorted(set(shapes) - first),
    }
    folder.mkdir(parents=True, exist_ok=True)
    weight_map = {}
    total = 0
    for file, names in shards.items():
        tensors = {name: mx.array(_random(name, shapes[name], seed)) for name in names}
        mx.save_safetensors(str(folder / file), tensors, metadata={"format": "pt"})
        weight_map.update(dict.fromkeys(names, file))
        total += sum(t.nbytes for t in tensors.values())
    index = {"metadata": {"total_size": total}, "weight_map": dict(sorted(weight_map.items()))}
    (folder / "model.safetensors.index.json").write_text(json.dumps(index, indent=2) + "\n")
    config = PPLX_CONFIG
    if joint:
        shape = PPLX_JOINT_SHAPES[joint]
        config = {
            **config,
            **shape["top"],
            "text_config": {**config["text_config"], **shape["text"]},
        }
    (folder / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    readout = _random("readout", (255, PPLX_TEXT["hidden_size"]), seed) * 3
    mx.save_safetensors(
        str(folder / "readout.safetensors"), {"weight": mx.array(readout)}, {"format": "pt"}
    )
    if files_from:
        for name in PPLX_JOINT_FILES if joint else PPLX_FILES:
            shutil.copy(Path(files_from) / name, folder / name)
    else:
        write_pplx_tokenizer(folder, joint, version)
    (folder / "LICENSE").write_text("test licence\n")
    return folder


# The release's small files that describe a d3 model's prompt and answers.
D3_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
    "decision_config.json",
)


def write_d3(
    folder: Path, seed: int = 0, files_from: Path | None = None, prefix_bidir: bool = False
) -> Path:
    """A d3 release folder: pplx's layout (the same names, shards and readout),
    with ``files_from`` (a release folder) supplying the tokenizer, processors
    and decision config. Without it the folder gets pplx's word-level
    tokenizer and a decision config naming d3's prompt; ``prefix_bidir``
    sets d3.1-nano's attention mode in it."""
    import shutil

    write_pplx(folder, seed)
    if files_from:
        for name in D3_FILES:
            shutil.copy(Path(files_from) / name, folder / name)
    else:
        config = json.loads((folder / "decision_config.json").read_text())
        config |= {"format_id": "d3-code-readout-v1", "prompt": "d3", "temperature": 1.0}
        if prefix_bidir:
            config["attention_mode"] = "prefix_bidir"
        (folder / "decision_config.json").write_text(json.dumps(config, indent=2) + "\n")
    return folder


# GLiDE's two release shapes. The 0.8B (and 2B) ship a vision model's
# config without vision weights and tie their embeddings; the 9B ships a
# flat text config, two shards, twice as many DeltaNet value heads as key
# heads and a midloop. The tiny midloop's blocks each hold a full-attention
# layer (3 and 7) and leave layers after them, as the release's do.
GLIDE_SHAPES = {
    "0.8b": {"layers": 8, "value_heads": 2, "tied": True, "shards": 1, "midloop": None},
    "9b": {
        "layers": 12,
        "value_heads": 4,
        "tied": False,
        "shards": 2,
        "midloop": {"blocks": [[2, 4], [6, 8]], "passes": 2},
    },
}
# The release's small files that describe its prompt and answers.
GLIDE_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "decision_config.json",
)
# The 9B release's midloop keys besides blocks and passes.
GLIDE_MIDLOOP = {"conv": "A", "strategy": "euler", "gamma": 1.0, "n_gate": 0, "n_lora": 0}


def glide_config(shape: str = "0.8b") -> dict:
    """The ``config.json`` of a tiny GLiDE model in the release ``shape``."""
    spec = GLIDE_SHAPES[shape]
    text = {
        **PPLX_CONFIG["text_config"],
        "num_hidden_layers": spec["layers"],
        "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * (spec["layers"] // 4),
        "linear_num_value_heads": spec["value_heads"],
        "tie_word_embeddings": spec["tied"],
    }
    if shape == "9b":
        return {"architectures": ["Qwen3_5ForCausalLM"], **text}
    return {
        **PPLX_CONFIG,
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "tie_word_embeddings": spec["tied"],
        "text_config": text,
    }


def write_glide(
    folder: Path, shape: str = "0.8b", seed: int = 0, files_from: Path | None = None
) -> Path:
    """A GLiDE release folder in ``shape`` (``"0.8b"`` or ``"9b"``, ``GLIDE_SHAPES``):
    tiny backbone and readout, float32.

    Names and layouts are the release's (``model.language_model.*``,
    PyTorch's convolution kernels, no ``lm_head``, no vision weights). The
    vocabulary has the release's size; ``files_from`` (a release folder)
    supplies the tokenizer, chat template and decision config, whose
    midloop, if any, gets the tiny model's blocks. Without it the folder
    gets pplx's word-level tokenizer and a decision config in the
    release's format.
    """
    import shutil

    from mlx.utils import tree_flatten

    spec = GLIDE_SHAPES[shape]
    config = glide_config(shape)
    text = config if shape == "9b" else config["text_config"]
    # Lazily built: only the names and shapes are used, nothing is allocated.
    model = Model(ModelArgs.from_dict({"model_type": "qwen3_5", "text_config": text}))
    shapes = {}
    for name, value in tree_flatten(model.parameters()):
        if name.startswith("language_model.lm_head"):
            continue
        dims = tuple(value.shape)
        if "conv1d.weight" in name:
            dims = (dims[0], dims[2], dims[1])
        shapes[name.replace("language_model.model.", "model.language_model.", 1)] = dims

    names = sorted(shapes)
    count = spec["shards"]
    if count == 1:
        shards = {"model-00001-of-00001.safetensors": names}
    else:
        first = {n for n in names if n.startswith("model.language_model.embed_tokens.")}
        shards = {
            "model-00001-of-00002.safetensors": sorted(first),
            "model-00002-of-00002.safetensors": sorted(set(names) - first),
        }
    folder.mkdir(parents=True, exist_ok=True)
    weight_map = {}
    total = 0
    for file, part in shards.items():
        tensors = {name: mx.array(_random(name, shapes[name], seed)) for name in part}
        mx.save_safetensors(str(folder / file), tensors, metadata={"format": "pt"})
        weight_map.update(dict.fromkeys(part, file))
        total += sum(t.nbytes for t in tensors.values())
    index = {"metadata": {"total_size": total}, "weight_map": dict(sorted(weight_map.items()))}
    (folder / "model.safetensors.index.json").write_text(json.dumps(index, indent=2) + "\n")
    (folder / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    readout = _random("readout", (255, text["hidden_size"]), seed) * 3
    mx.save_safetensors(
        str(folder / "readout.safetensors"), {"weight": mx.array(readout)}, {"format": "pt"}
    )

    if files_from:
        for name in GLIDE_FILES:
            shutil.copy(Path(files_from) / name, folder / name)
    else:
        write_pplx_tokenizer(folder)
    decision = json.loads((folder / "decision_config.json").read_text())
    decision.pop("midloop", None)
    if not files_from:
        decision |= {
            "temperature": 1.0,
            "prompt_format": "quick-empty-think-medium-v1",
            "model_name": f"glide-{shape}",
        }
    if spec["midloop"]:
        blocks = spec["midloop"]["blocks"]
        decision["midloop"] = {
            **GLIDE_MIDLOOP,
            "a": blocks[0][0],
            "b": blocks[-1][1],
            **spec["midloop"],
        }
    (folder / "decision_config.json").write_text(json.dumps(decision, indent=2) + "\n")
    (folder / "LICENSE").write_text("test licence\n")
    return folder


H2O_TEXT = {**PPLX_TEXT, "tie_word_embeddings": True}
H2O_CONFIG = {
    "architectures": ["Qwen3_5ForConditionalGeneration"],
    "model_type": "qwen3_5",
    "image_token_id": 248056,
    "video_token_id": 248057,
    "vision_start_token_id": 248053,
    "vision_end_token_id": 248054,
    "tie_word_embeddings": True,
    "text_config": {**PPLX_CONFIG["text_config"], "tie_word_embeddings": True},
    "vision_config": PPLX_VISION,
}
# The release's small files that describe its prompt, answers and images.
H2O_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "preprocessor_config.json",
    "serve_config.json",
)


H2O_SERVE_CONFIG = {
    "model": "h2oai/h2o-lightning-4b",
    "temperature": {"choice": 0.75, "noul": 0.8, "score": 0.65},
    "noul_floor": 0.801,
    "prompt": {
        "chat_template": True,
        "enable_thinking": False,
        "system": "You are a decision engine.",
        "layout": "plain",
        "state_compact": True,
        "prefill": "Answer:",
        "max_state_tokens": 32000,
    },
    "labels": PPLX_CODES,
    "max_options": 255,
    "image": {"max_images": 4, "max_pixels": 1048576, "temperature": 0.65},
}
# v1.4's block: two-way reading by default, with its own calibration.
H2O_TWO_WAY = {
    "default": "bidirectional",
    "temperature": {"choice": 1.0, "noul": 0.5, "score": 2.0},
    "noul_floor": 0,
    "image_temperature": 0.9,
}
H2O_WORDS = ["[UNK]", "record:", "question:", "options:", "Answer:", "billing", "technical"]
H2O_WORDS += ["sales", "refund", "please", "crash", "now", "true", "false"]


def write_h2o_tokenizer(folder: Path, two_way: bool = False) -> None:
    """A word-level tokenizer and serve config for an H2O folder without release
    files; ``two_way`` adds v1.4's ``two_way`` block to the serve config."""
    words = H2O_WORDS + PPLX_SPECIAL + PPLX_CODES
    tokenizer = Tokenizer(
        models.WordLevel({word: i for i, word in enumerate(words)}, unk_token="[UNK]")
    )
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.add_special_tokens(PPLX_SPECIAL)
    tokenizer.save(str(folder / "tokenizer.json"))
    config = {**H2O_SERVE_CONFIG, **({"two_way": H2O_TWO_WAY} if two_way else {})}
    (folder / "serve_config.json").write_text(json.dumps(config, indent=1) + "\n")


def write_h2o(
    folder: Path, seed: int = 0, files_from: Path | None = None, two_way: bool = False
) -> Path:
    """An H2O-Lightning release folder: tiny backbone with vision tower, float32.

    As the release: one ``model.safetensors`` without an index, the
    transformers names (``model.language_model.*``, ``model.visual.*``),
    PyTorch's convolution kernels, tied embeddings (no ``lm_head``) and the
    release's vocabulary size. ``files_from`` (a release folder) supplies
    the tokenizer, chat template, image processor and serve config; without
    it the folder gets a word-level tokenizer (``H2O_WORDS``, the prompt's
    special tokens and pplx's 255 codes as labels) and a serve config with
    the release's settings and those labels: v1.2.3's, which reads one-way
    only, or with ``two_way`` v1.4's, two-way by default.
    """
    import shutil

    from mlx.utils import tree_flatten

    from mlx_decision.backbones.qwen3_5.vision import VisionArgs, VisionModel

    # Lazily built: only the names and shapes are used, nothing is allocated.
    text = Model(ModelArgs.from_dict({"model_type": "qwen3_5", "text_config": H2O_TEXT}))
    vision = VisionModel(VisionArgs.from_config(H2O_CONFIG))
    shapes = {}
    for name, value in tree_flatten(text.parameters()):
        shape = tuple(value.shape)
        if "conv1d.weight" in name:
            shape = (shape[0], shape[2], shape[1])
        shapes[name.replace("language_model.model.", "model.language_model.", 1)] = shape
    assert not any("lm_head" in name for name in shapes)
    for name, value in tree_flatten(vision.parameters()):
        shape = tuple(value.shape)
        if name == "patch_embed.proj.weight":
            v = PPLX_VISION
            patch = (v["in_channels"], v["temporal_patch_size"], v["patch_size"], v["patch_size"])
            shape = (shape[0], *patch)
        shapes[f"model.visual.{name}"] = shape
    folder.mkdir(parents=True, exist_ok=True)
    tensors = {name: mx.array(_random(name, shape, seed)) for name, shape in sorted(shapes.items())}
    mx.save_safetensors(str(folder / "model.safetensors"), tensors, metadata={"format": "pt"})
    (folder / "config.json").write_text(json.dumps(H2O_CONFIG, indent=2) + "\n")
    if files_from:
        for name in H2O_FILES:
            shutil.copy(Path(files_from) / name, folder / name)
        if (Path(files_from) / H2O_CALHEAD).exists():
            write_h2o_calhead(folder, Path(files_from), seed)
    else:
        write_h2o_tokenizer(folder, two_way)
    (folder / "LICENSE").write_text("test licence\n")
    return folder


# v2.0's calibration head (``calhead_4b_yfr.json``, its weights in the ``.npz``
# it names) reads the residual stream of four layers. A tiny model's head reads
# these of its eight, at its width.
H2O_CALHEAD = "calhead_4b_yfr.json"
H2O_TINY_RESIDUAL_LAYERS = [2, 4, 5, 7]


def write_h2o_calhead(folder: Path, release: Path, seed: int = 0) -> None:
    """The release's calibration head in its format, with random weights for a
    tiny model: the manifest names the tiny model's layers and width, the
    weights are drawn from ``seed``, and the serve config pins the manifest's
    MD5 as the release pins its own. As the release's head: 12 output
    features, the residual's leading principal components (8 here), a
    linear base and three tanh nets, which ``ep`` 0 leaves out."""
    import hashlib

    import numpy as np

    manifest = json.loads((release / H2O_CALHEAD).read_text())
    released = np.load(release / manifest["weights"])
    rng = np.random.default_rng(seed)
    layers, dim, components, hidden = H2O_TINY_RESIDUAL_LAYERS, H2O_TEXT["hidden_size"], 8, 8
    width, inputs = len(layers) * dim, 12 + components
    weights = {
        "d": np.int64(components),
        "ep": np.int64(0),
        "zlo": released["zlo"],
        "zhi": released["zhi"],
        "pca_mu": rng.normal(0.0, 0.1, width).astype(np.float32),
        "pca_sd": rng.uniform(0.5, 1.5, width).astype(np.float32),
        "pca_mean": rng.normal(0.0, 0.1, width),
        "pca_comp": rng.normal(0.0, 1.0 / np.sqrt(width), (2 * components, width)),
        # The output features' scales as the release's head has them.
        "scale_mu": np.concatenate([released["scale_mu"][:12], np.zeros(components)]),
        "scale_sd": np.concatenate([released["scale_sd"][:12], np.ones(components)]),
        "base_mu": np.concatenate([released["base_mu"][:12], np.zeros(components)]),
        "base_sd": np.concatenate([released["base_sd"][:12], np.ones(components)]),
        "base_th": rng.normal(0.0, 0.1, inputs + 1),
        "n_nets": np.int64(3),
        "n_layers": np.int64(3),
    }
    for net in range(3):
        for index, (rows, columns) in enumerate(((hidden, inputs), (hidden, hidden), (1, hidden))):
            weights[f"net{net}_W{index}"] = rng.normal(0.0, 0.3, (rows, columns))
            weights[f"net{net}_b{index}"] = np.zeros(rows)
    path = folder / manifest["weights"]
    np.savez(path, **weights)
    manifest["residual"] = {**manifest["residual"], "layers": layers, "dim": dim}
    manifest["weights_md5"] = hashlib.md5(path.read_bytes()).hexdigest()
    manifest["fit_set"] = f"random (tests/tiny_models.py, seed {seed})"
    (folder / H2O_CALHEAD).write_text(json.dumps(manifest, indent=1) + "\n")
    config = json.loads((folder / "serve_config.json").read_text())
    config["calibrators"]["residual"]["md5"] = hashlib.md5(
        (folder / H2O_CALHEAD).read_bytes()
    ).hexdigest()
    text = json.dumps(config, indent=1, ensure_ascii=False)
    (folder / "serve_config.json").write_text(text + "\n")


# Base Labs: elephant-1 has Qwen3.5-9B's head ratios (attention 16 : 4 key-value
# heads, linear attention 32 : 16), mammoth-1 Qwen3.5-27B's (24 : 4, 48 : 16),
# joey-1 Qwen3.5-2B's (8 : 2, 16 : 16). joey-1 ties its head to the embeddings
# yet stores an `lm_head.weight` too: its tiny folder does the same, with a
# stored head that differs from the embeddings, which shows which one is read.
BASELABS_TIED = {"joey"}
BASELABS_SHAPES = {
    "elephant": {
        "num_attention_heads": 4,
        "num_key_value_heads": 1,
        "linear_num_value_heads": 4,
        "linear_num_key_heads": 2,
    },
    "mammoth": {
        "num_attention_heads": 6,
        "num_key_value_heads": 1,
        "linear_num_value_heads": 6,
        "linear_num_key_heads": 2,
    },
    "joey": {
        "num_attention_heads": 4,
        "num_key_value_heads": 1,
        "linear_num_value_heads": 2,
        "linear_num_key_heads": 2,
    },
}
BASELABS_OVERRIDES = {
    "attention": {"full_attention": "block_bidirectional", "linear_attention": "causal"},
    "readout": "slot_lm",
    "head_dim": 256,
    "n_slots": 256,
}
BASELABS_READOUT = {"readout": "slot_lm", "head_dim": 256, "n_slots": 256}
# The release's small files that describe its prompt (readout.json is written).
BASELABS_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "processor_config.json",
)
BASELABS_WORDS = ["[UNK]", "system", "user", "assistant", "<state>", "</state>", "Question"]
BASELABS_WORDS += ["Options", ":", "billing", "technical", "sales", "refund", "please"]
BASELABS_WORDS += ["crash", "now"]
# Every one- and two-letter code, a superset of the release's 256.
BASELABS_CODES = [chr(65 + i) for i in range(26)]
BASELABS_CODES += [a + b for a in BASELABS_CODES for b in BASELABS_CODES]


def baselabs_config(shape: str = "elephant") -> dict:
    """A Base Labs release's ``config.json`` with a tiny backbone in ``shape``'s
    head ratios (``BASELABS_SHAPES``): the release's keys, among them the
    ``modeling_overrides``, an MTP layer count without MTP weights and a
    vision tower; ``tie_word_embeddings`` at both levels for joey."""
    tied = shape in BASELABS_TIED
    text = {
        **PPLX_CONFIG["text_config"],
        **BASELABS_SHAPES[shape],
        "tie_word_embeddings": tied,
        "mtp_num_hidden_layers": 1,
        "mamba_ssm_dtype": "float32",
        "eos_token_id": 248044,
        "dtype": "float32",
    }
    return {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "dtype": "float32",
        "image_token_id": 248056,
        "model_type": "qwen3_5",
        "text_config": text,
        "tie_word_embeddings": tied,
        "use_cache": not tied,  # as the releases: joey-1's says false
        "video_token_id": 248057,
        "vision_config": PPLX_VISION,
        "vision_end_token_id": 248054,
        "vision_start_token_id": 248053,
        "modeling_overrides": BASELABS_OVERRIDES,
    }


def write_baselabs_tokenizer(folder: Path) -> None:
    """A word-level tokenizer for a Base Labs folder without release files."""
    words = BASELABS_WORDS + PPLX_SPECIAL + BASELABS_CODES
    tokenizer = Tokenizer(
        models.WordLevel({word: i for i, word in enumerate(words)}, unk_token="[UNK]")
    )
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.add_special_tokens(PPLX_SPECIAL)
    tokenizer.save(str(folder / "tokenizer.json"))


def write_baselabs(
    folder: Path,
    seed: int = 0,
    shape: str = "elephant",
    files_from: Path | None = None,
    stored_head: bool = True,
) -> Path:
    """A Base Labs release folder (elephant-1, mammoth-1 or joey-1): tiny
    backbone with vision tower, float32.

    As the release: transformers' names (``model.language_model.*``,
    ``model.visual.*``), PyTorch's convolution kernels, a stored ``lm_head``
    over the release's vocabulary, ``config.json`` with the
    ``modeling_overrides`` and ``readout.json``. ``shape`` gives the head
    ratios and the files: elephant and joey one ``model.safetensors``, mammoth
    two shards with an index (``lm_head``, the embeddings and the first layers
    in the first). joey's config ties the head to the embeddings; its stored
    ``lm_head`` is drawn on its own, so it differs from them, and transformers
    then keeps the stored head (it ties only equal tensors); without
    ``stored_head`` the folder has no ``lm_head``. ``files_from``
    (a release folder) supplies the tokenizer, chat template and
    processor; without it the folder gets a word-level
    tokenizer (``BASELABS_WORDS``, the special tokens and every one- and
    two-letter code).
    """
    import shutil

    from mlx.utils import tree_flatten

    from mlx_decision.backbones.qwen3_5.vision import VisionArgs, VisionModel

    config = baselabs_config(shape)
    # Lazily built: only the names and shapes are used, nothing is allocated.
    # Untied here, so the names include the stored lm_head.
    text_config = {**config["text_config"], "tie_word_embeddings": False}
    text_args = {"model_type": "qwen3_5", "text_config": text_config}
    text = Model(ModelArgs.from_dict(text_args))
    vision = VisionModel(VisionArgs.from_config(config))
    shapes = {}
    for name, value in tree_flatten(text.parameters()):
        shape_ = tuple(value.shape)
        if "conv1d.weight" in name:
            shape_ = (shape_[0], shape_[2], shape_[1])
        if name == "language_model.lm_head.weight":
            shapes["lm_head.weight"] = shape_
            continue
        shapes[name.replace("language_model.model.", "model.language_model.", 1)] = shape_
    assert "lm_head.weight" in shapes
    if not stored_head:
        del shapes["lm_head.weight"]
    for name, value in tree_flatten(vision.parameters()):
        shape_ = tuple(value.shape)
        if name == "patch_embed.proj.weight":
            v = PPLX_VISION
            patch = (v["in_channels"], v["temporal_patch_size"], v["patch_size"], v["patch_size"])
            shape_ = (shape_[0], *patch)
        shapes[f"model.visual.{name}"] = shape_
    folder.mkdir(parents=True, exist_ok=True)
    names = sorted(shapes)
    if shape != "mammoth":
        shards = {"model.safetensors": names}
    else:
        layers = [n for n in names if n.startswith("model.language_model.layers.")]
        first = {"lm_head.weight", "model.language_model.embed_tokens.weight"}
        first |= set(layers[: len(layers) * 3 // 4])
        first &= set(names)
        shards = {
            "model-00001-of-00002.safetensors": sorted(first),
            "model-00002-of-00002.safetensors": sorted(set(names) - first),
        }
    weight_map, total = {}, 0
    for file, part in shards.items():
        tensors = {name: mx.array(_random(name, shapes[name], seed)) for name in part}
        mx.save_safetensors(str(folder / file), tensors, metadata={"format": "pt"})
        weight_map.update(dict.fromkeys(part, file))
        total += sum(t.nbytes for t in tensors.values())
    if len(shards) > 1:
        index = {"metadata": {"total_size": total}, "weight_map": dict(sorted(weight_map.items()))}
        (folder / "model.safetensors.index.json").write_text(json.dumps(index, indent=2) + "\n")
    (folder / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    (folder / "readout.json").write_text(json.dumps(BASELABS_READOUT, indent=2))
    if files_from:
        for name in BASELABS_FILES:
            shutil.copy(Path(files_from) / name, folder / name)
    else:
        write_baselabs_tokenizer(folder)
    (folder / "LICENSE").write_text("test licence\n")
    return folder


# Nemotron 3.5 Decision (Ministral 3, read both ways). ``release``: its position
# settings; ``early``: the original length cut to 64 tokens, so short inputs
# reach the query scaling and the YaRN frequencies of long ones.
NEMOTRON_SHAPES = {"release": 16384, "early": 64}
NEMOTRON_CONFIG = {
    "architectures": ["NemotronForDecision"],
    "attention_bias": False,
    "attention_dropout": 0.0,
    "bos_token_id": 1,
    "eos_token_id": 11,
    "head_dim": 16,
    "hidden_act": "silu",
    "hidden_size": 64,
    "initializer_range": 0.02,
    "intermediate_size": 128,
    "is_causal": False,
    "mask_token_id": 100,
    "max_position_embeddings": 262144,
    "mlp_bias": False,
    "model_max_length": 131073,
    "model_type": "ministral3",
    "num_attention_heads": 4,
    "num_hidden_layers": 3,
    "num_key_value_heads": 2,
    "pad_token_id": None,
    "rms_norm_eps": 1e-05,
    "rope_parameters": {
        "beta_fast": 32.0,
        "beta_slow": 1.0,
        "factor": 16.0,
        "llama_4_scaling_beta": 0.1,
        "mscale": 1.0,
        "mscale_all_dim": 1.0,
        "original_max_position_embeddings": 16384,
        "rope_theta": 5000000.0,
        "rope_type": "yarn",
    },
    "sliding_window": None,
    "state_end_token_id": 101,
    "tie_word_embeddings": False,
    "torch_dtype": "float32",
    "use_cache": False,
    "vocab_size": 131072,
}
# The release's small files that describe its prompt and answers.
NEMOTRON_FILES = (
    "decision.json",
    "decision_template.jinja",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "LICENSE",
    "NOTICE",
)


def nemotron_config(shape: str = "release") -> dict:
    """The ``config.json`` of a tiny Nemotron model in ``shape`` (``NEMOTRON_SHAPES``)."""
    rope = {
        **NEMOTRON_CONFIG["rope_parameters"],
        "original_max_position_embeddings": NEMOTRON_SHAPES[shape],
    }
    return {**NEMOTRON_CONFIG, "rope_parameters": rope}


def _write_nemotron_files(folder: Path) -> None:
    """The small files ``write_nemotron`` needs without a release: the template
    and settings as released, but a tokenizer that knows the control tokens,
    the bytes and the two-letter answer codes only."""
    from itertools import product
    from string import ascii_letters, ascii_uppercase, digits

    from mlx_decision.models.nemotron import config, prompt

    letters = ascii_uppercase + ascii_letters[:26] + digits
    pairs = [a + b for a, b in product(ascii_uppercase, repeat=2)]
    codes = [*letters, *pairs][:256]
    settings = {
        "labels": {"choice": codes, "score": codes, "noul": codes[:2]},
        **config.DECISION_SETTINGS,
    }
    (folder / "decision.json").write_text(json.dumps(settings, indent=2) + "\n")
    start, answer = (text.replace("\n", "\\n") for text in (prompt.STATE_START, prompt.ANSWER))
    (folder / config.TEMPLATE_FILE).write_text(
        "{%- if decision_part != 'question' -%}\n"
        f"{{{{- '{start}' -}}}}\n"
        "{%- endif -%}\n"
        "{{- decision_content -}}\n"
        "{%- if decision_part != 'state' -%}\n"
        f"{{{{- '{answer}' -}}}}\n"
        "{%- endif -%}\n"
    )
    control = [f"<SPECIAL_{index}>" for index in range(120)]
    control[:3] = ["<unk>", "<s>", "</s>"]
    control[10:14] = ["<|im_start|>", "<|im_end|>", "<think>", "</think>"]
    words = [*control, *sorted(pre_tokenizers.ByteLevel.alphabet()), *pairs]
    tokenizer = Tokenizer(
        models.BPE({word: index for index, word in enumerate(words)}, [tuple(p) for p in pairs])
    )
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.add_special_tokens(control)
    tokenizer.save(str(folder / "tokenizer.json"))


def write_nemotron(
    folder: Path, files_from: Path | None = None, seed: int = 0, shape: str = "release"
) -> Path:
    """A Nemotron 3.5 Decision release folder: tiny random weights, float32.

    Names and layouts are the release's (``model.*`` and ``lm_head.weight`` in
    shards with an index), the vocabulary its size; ``files_from`` (a release
    folder) supplies the tokenizer, the prompt template and ``decision.json``;
    without it they are made here, with a small byte-level tokenizer.
    """
    import shutil

    config = nemotron_config(shape)
    width, vocab, inner = (
        config[key] for key in ("hidden_size", "vocab_size", "intermediate_size")
    )
    heads, kv = (
        config[key] * config["head_dim"] for key in ("num_attention_heads", "num_key_value_heads")
    )
    shapes = {
        "lm_head.weight": (vocab, width),
        "model.embed_tokens.weight": (vocab, width),
        "model.norm.weight": (width,),
    }
    for index in range(config["num_hidden_layers"]):
        layer = f"model.layers.{index}"
        shapes |= {
            f"{layer}.input_layernorm.weight": (width,),
            f"{layer}.post_attention_layernorm.weight": (width,),
            f"{layer}.self_attn.q_proj.weight": (heads, width),
            f"{layer}.self_attn.k_proj.weight": (kv, width),
            f"{layer}.self_attn.v_proj.weight": (kv, width),
            f"{layer}.self_attn.o_proj.weight": (width, heads),
            f"{layer}.mlp.gate_proj.weight": (inner, width),
            f"{layer}.mlp.up_proj.weight": (inner, width),
            f"{layer}.mlp.down_proj.weight": (width, inner),
        }
    last = {"lm_head.weight", "model.norm.weight"}
    shards = {
        "model-00001-of-00002.safetensors": sorted(set(shapes) - last),
        "model-00002-of-00002.safetensors": sorted(last),
    }
    folder.mkdir(parents=True, exist_ok=True)
    weight_map = {}
    total = 0
    for file, names in shards.items():
        tensors = {}
        for name in names:
            values = _random(name, shapes[name], seed)
            if len(shapes[name]) == 1:
                values = values + 1  # around the norms' usual scale
            elif name.startswith("model.layers."):
                values = values * 4  # large enough for the state to move the answers
            tensors[name] = mx.array(values)
        mx.save_safetensors(str(folder / file), tensors, metadata={"format": "pt"})
        weight_map.update(dict.fromkeys(names, file))
        total += sum(t.nbytes for t in tensors.values())
    index = {"metadata": {"total_size": total}, "weight_map": dict(sorted(weight_map.items()))}
    (folder / "model.safetensors.index.json").write_text(json.dumps(index, indent=2) + "\n")
    (folder / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    if files_from is None:
        _write_nemotron_files(folder)
        return folder
    for name in NEMOTRON_FILES:
        shutil.copy(Path(files_from) / name, folder / name)
    return folder


MODERNBERT = {
    "vocab_size": 64,
    "hidden_size": 64,
    "intermediate_size": 96,
    "num_hidden_layers": 3,
    "num_attention_heads": 4,
    "global_attn_every_n_layers": 3,
    "global_rope_theta": 160000.0,
    "local_rope_theta": 10000.0,
    "local_attention": 8,
    "max_position_embeddings": 128,
    "pad_token_id": 0,
}
MARKER_WORDS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "question", ":", "choice"]
MARKER_WORDS += ["score", "noul", "level", "false", "true", "billing", "technical", "other"]
MARKER_WORDS += ["refund", "please", "crash", "now", "0", "1", "2"]
MARKER_TOKENS = {"cls_token": "[CLS]", "sep_token": "[SEP]", "mask_token": "[MASK]"}
MARKER_TOKENS["pad_token"] = "[PAD]"


def write_marker(folder: Path, family: str, seed: int = 0, max_length: int = 48) -> Path:
    """A Laya or Julia release folder: tiny encoder and head, word-level tokenizer.

    The question and its options get 24 tokens, the whole sequence ``max_length``.
    """
    from mlx.utils import tree_flatten

    from mlx_decision.backbones.modernbert import Model as Encoder
    from mlx_decision.backbones.modernbert import ModelArgs as EncoderArgs
    from mlx_decision.models.marker.head import MarkerHead

    mx.random.seed(seed)
    encoder = Encoder(EncoderArgs.from_config(MODERNBERT))
    head = MarkerHead(MODERNBERT["hidden_size"], 1)
    mx.eval(encoder.parameters(), head.parameters())
    weights = {f"encoder.{k}": v for k, v in tree_flatten(encoder.parameters())}
    for key, value in tree_flatten(head.parameters()):
        # The release names, as PyTorch writes them.
        key = key.replace("self_attn.in_proj.", "self_attn.in_proj_")
        key = key.replace("layers.", "head.layers.", 1) if key.startswith("layers.") else key
        for ours, theirs in (("scorer_norm", "scorer.0"), ("scorer_in", "scorer.1")):
            key = key.replace(ours, theirs)
        weights[key.replace("scorer_out", "scorer.3")] = value
    weights["temperature"] = mx.ones(3)
    folder.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(folder / "model.safetensors"), weights)
    (folder / "encoder").mkdir(exist_ok=True)
    (folder / "encoder" / "config.json").write_text(json.dumps(MODERNBERT))
    (folder / "tokenizer").mkdir(exist_ok=True)
    tokenizer = Tokenizer(
        models.WordLevel({w: i for i, w in enumerate(MARKER_WORDS)}, unk_token="[UNK]")
    )
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.save(str(folder / "tokenizer" / "tokenizer.json"))
    (folder / "tokenizer" / "tokenizer_config.json").write_text(json.dumps(MARKER_TOKENS))
    if family == "laya":
        config = {
            "head_layers": 1,
            "max_len": max_length,
            "head_max_len": 24,
            "temperature": [2.0, 1.0, 0.5],
            "temperature_by_options": {"choice:3-5": 1.5},
        }
        (folder / "rl_agent_config.json").write_text(json.dumps(config))
    else:
        config = {"format_version": 1, "head_layers": 1, "n_act": 2}
        (folder / "julia_config.json").write_text(json.dumps(config))
        policy = {"max_length": max_length, "head_length": 24, "strict_encoding": True}
        (folder / "inference-policy.json").write_text(json.dumps(policy))
    return folder


D1_SPECIAL = ["<|startoftext|>", "<|im_start|>", "<|im_end|>", "<|pad|>"]
D1_CODES = [chr(c) for c in range(ord("A"), ord("Z") + 1)]
D1_CODES += [chr(c) for c in range(ord("a"), ord("z") + 1)]
D1_CODES += [str(i) for i in range(10)] + [f"{i:02d}" for i in range(100)]
D1_CODES += [str(i) for i in range(100, 256)]
D1_WORDS = ["[UNK]", "yes", "Yes", "YES", "no", "No", "NO", "user", "assistant", "QUESTION"]
D1_WORDS += [":", ".", ",", "-", "Options", "Reply", "with", "the", "option", "code", "only"]
D1_WORDS += ["or", "a", "single", "digit", "billing", "technical", "sales", "refund", "angry"]
D1_TEXT = {
    "model_type": "lfm2",
    "hidden_size": 64,
    "num_hidden_layers": 4,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "max_position_embeddings": 32768,
    "norm_eps": 1e-5,
    "conv_bias": False,
    "conv_L_cache": 3,
    "block_dim": 64,
    "block_multiple_of": 16,
    "block_ffn_dim_multiplier": 1.0,
    "block_auto_adjust_ff_dim": False,
    "intermediate_size": 96,
    "rope_parameters": {"rope_theta": 1000000.0, "rope_type": "default"},
    "layer_types": ["conv", "conv", "full_attention", "conv"],
    "tie_word_embeddings": True,
}
D1_VISION = {
    "model_type": "siglip2_vision_model",
    "hidden_size": 32,
    "intermediate_size": 64,
    "num_hidden_layers": 1,
    "num_attention_heads": 2,
    "num_patches": 16,
    "patch_size": 16,
    "num_channels": 3,
    "vision_use_head": False,
}
# The release's tokenizer and its settings, copied by ``write_d1(files_from=...)``.
D1_FILES = ("tokenizer.json", "tokenizer_config.json")


def write_d1_tokenizer(folder: Path) -> int:
    """A word-level tokenizer with the prompt's special tokens and every option code;
    returns its vocabulary size."""
    words = D1_WORDS + D1_SPECIAL + [code for code in D1_CODES if code not in D1_WORDS]
    tokenizer = Tokenizer(
        models.WordLevel({word: i for i, word in enumerate(words)}, unk_token="[UNK]")
    )
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.add_special_tokens(D1_SPECIAL)
    tokenizer.save(str(folder / "tokenizer.json"))
    return len(words)


def write_d1(folder: Path, seed: int = 0, files_from: Path | None = None) -> Path:
    """A d1-3B release folder: tiny LFM2 text model, float32.

    As the release: an LFM2-VL ``config.json`` whose ``auto_map`` names the
    d1 model, one ``model.safetensors`` with the text model under
    ``model.language_model.*`` (PyTorch's convolution kernels, tied
    embeddings) next to a vision tower and projector (a few tensors; d1 is
    text only here, so they are never read). ``files_from`` (a release
    folder) supplies the tokenizer, with the release's vocabulary size;
    without it the folder gets a word-level tokenizer (``D1_WORDS``, the
    special tokens and every option code).
    """
    import shutil

    from mlx.utils import tree_flatten

    from mlx_decision.backbones.lfm2.lfm2 import Model as Lfm2Model
    from mlx_decision.backbones.lfm2.lfm2 import ModelArgs as Lfm2Args

    folder.mkdir(parents=True, exist_ok=True)
    if files_from:
        for name in D1_FILES:
            shutil.copy(Path(files_from) / name, folder / name)
        vocab = json.loads((Path(files_from) / "config.json").read_text())["text_config"][
            "vocab_size"
        ]
    else:
        vocab = write_d1_tokenizer(folder)
    text = {**D1_TEXT, "vocab_size": vocab}
    # Lazily built: only the names and shapes are used, nothing is allocated.
    model = Lfm2Model(Lfm2Args.from_dict(text))
    shapes = {}
    for name, value in tree_flatten(model.parameters()):
        shape = tuple(value.shape)
        if name.endswith("conv.conv.weight"):
            shape = (shape[0], shape[2], shape[1])
        shapes["model.language_model." + name[len("model.") :]] = shape
    shapes["model.vision_tower.vision_model.post_layernorm.weight"] = (32,)
    shapes["model.multi_modal_projector.linear_1.weight"] = (64, 128)
    tensors = {name: mx.array(_random(name, shape, seed)) for name, shape in sorted(shapes.items())}
    mx.save_safetensors(str(folder / "model.safetensors"), tensors, metadata={"format": "pt"})
    config = {
        "architectures": ["Lfm2VlForConditionalGeneration"],
        "auto_map": {"AutoModel": "modeling_d1.D1Model"},
        "model_type": "lfm2_vl",
        "text_config": text,
        # Small enough for transformers to build the release's class around it.
        "vision_config": D1_VISION,
        "downsample_factor": 2,
        "projector_hidden_size": 64,
        "projector_bias": True,
        "projector_hidden_act": "gelu",
        "projector_use_layernorm": False,
        "tie_word_embeddings": True,
    }
    (folder / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    (folder / "LICENSE").write_text("test licence\n")
    return folder


LFM3_TEXT = {
    "model_type": "lfm3",
    "vocab_size": 320,
    "hidden_size": 64,
    "intermediate_size": 96,
    "num_hidden_layers": 6,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "norm_eps": 1e-5,
    "conv_L_cache": 7,
    "conv_bias": False,
    "layer_types": [
        "conv",
        "full_attention",
        "sliding_attention",
        "conv",
        "full_attention",
        "sliding_attention",
    ],
    "rope_parameters": {
        "full_attention": {"partial_rotary_factor": 0.5, "rope_theta": 1e6, "rope_type": "default"},
        "sliding_attention": {"rope_theta": 1e4, "rope_type": "default"},
    },
    # Small, so the window matters at the tests' lengths.
    "sliding_window": 8,
    "use_sandwich_norm": True,
    "tie_word_embeddings": True,
    "max_position_embeddings": 128000,
    "pad_token_id": 0,
    "bos_token_id": 1,
    "eos_token_id": 2,
}
LFM3_VISION = {
    "model_type": "lfm3_vl_vision",
    "hidden_size": 32,
    "intermediate_size": 48,
    "num_hidden_layers": 4,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "in_channels": 3,
    "patch_size": 4,
    "temporal_patch_size": 2,
    "spatial_merge_size": 2,
    "conv_kernel_size": 3,
    "norm_eps": 1e-5,
    "layer_types": ["conv", "full_attention", "conv", "full_attention"],
    "rope_parameters": {"rope_theta": 1e6, "rope_type": "axial"},
}


def lfm3_vl_config(text: dict | None = None, vision: dict | None = None) -> dict:
    """A tiny LFM3-VL ``config.json`` in the release's layout."""
    return {
        "architectures": ["Lfm3VlForConditionalGeneration"],
        "model_type": "lfm3_vl",
        "text_config": text or LFM3_TEXT,
        "vision_config": vision or LFM3_VISION,
        "downsample_factor": 2,
        "projector_hidden_size": 48,
        "projector_hidden_act": "gelu",
        "projector_bias": True,
        "projector_layer_norm_eps": 1e-6,
        "image_token_id": 300,
        "video_token_id": 301,
        "tie_word_embeddings": True,
    }


def write_lfm3_vl(
    folder: Path, seed: int = 0, text: dict | None = None, config: dict | None = None
) -> Path:
    """An LFM3-VL folder: tiny text model, vision tower and projector, float32,
    under the release's names (PyTorch's convolution kernels, tied embeddings).
    ``config`` replaces the whole ``config.json`` (its sizes must be tiny)."""
    from mlx.utils import tree_flatten

    from mlx_decision.backbones.lfm3.language import Model as Lfm3Model
    from mlx_decision.backbones.lfm3.lfm3_vl import Vision
    from mlx_decision.backbones.lfm3.vl_config import ModelConfig as Lfm3VlConfig
    from mlx_decision.backbones.lfm3.vl_config import TextConfig as Lfm3TextConfig

    folder.mkdir(parents=True, exist_ok=True)
    config = config or lfm3_vl_config(text)
    shapes = {}
    # Lazily built: only the names and shapes are used, nothing is allocated.
    for name, value in tree_flatten(
        Lfm3Model(Lfm3TextConfig.from_dict(config["text_config"])).parameters()
    ):
        shape = tuple(value.shape)
        if name.endswith("conv.conv.weight"):
            shape = (shape[0], shape[2], shape[1])
        shapes["model.language_model." + name[len("model.") :]] = shape
    for name, value in tree_flatten(Vision(Lfm3VlConfig.from_dict(config)).parameters()):
        shape = tuple(value.shape)
        if name.endswith("spatial_conv.weight"):
            shape = (shape[0], shape[3], shape[1], shape[2])
        shapes["model." + name] = shape
    tensors = {name: mx.array(_random(name, shape, seed)) for name, shape in sorted(shapes.items())}
    mx.save_safetensors(str(folder / "model.safetensors"), tensors, metadata={"format": "pt"})
    (folder / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    return folder


D1LFM3_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "processor_config.json",
    "calibration.json",
)


D1LFM3_SPECIAL = [
    "<|pad|>",
    "<|startoftext|>",
    "<|im_start|>",
    "<|im_end|>",
    "<|vision_start|>",
    "<|image|>",
    "<|vision_end|>",
    "<|video|>",
]
D1LFM3_WORDS = ["[UNK]", "user", "assistant", "QUESTION", ":", "Reply", "with", "yes", "no"]
D1LFM3_WORDS += ["Yes", "No", "YES", "NO", "the", "option", "code", "only", "Options", "think"]
D1LFM3_WORDS += ["<", ">", "/", ".", "-", "a", "single", "digit", "or", "billing", "technical"]
# The training tests' states and questions.
D1LFM3_WORDS += ["please", "refund", "crash", "now", "Is", "it", "urgent", "?", "team"]
D1LFM3_SETTINGS = {
    "d1_attention": "set",
    "d1_codes": 2,
    "d1_set_size": 16,
    "d1_vision_max_pixels": 1638400,
    "auto_map": {"AutoModel": "modeling_d1_lfm3_vl.D1Model"},
}


def write_d1lfm3_tokenizer(folder: Path) -> dict[str, int]:
    """A word-level tokenizer for a d1 LFM3 folder without release files; the
    special tokens' ids."""
    codes = [chr(c) for c in range(65, 91)] + [chr(c) for c in range(97, 123)]
    codes += [str(i) for i in range(10)] + [f"{i:02d}" for i in range(100)]
    words = list(dict.fromkeys(D1LFM3_WORDS + codes + D1LFM3_SPECIAL))
    vocab = {word: i for i, word in enumerate(words)}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.add_special_tokens(D1LFM3_SPECIAL)
    tokenizer.save(str(folder / "tokenizer.json"))
    return {token: vocab[token] for token in D1LFM3_SPECIAL} | {"vocab": len(vocab)}


def write_d1lfm3(folder: Path, files_from: Path | None = None, seed: int = 0) -> Path:
    """A d1-2B release folder: tiny LFM3 text model and vision tower, float32.

    ``files_from`` (a release folder, or its small files) supplies
    ``config.json`` and the tokenizer, processor and calibration files; the
    config keeps the release's settings (the ``d1_*`` fields, special and image
    token ids, the 128,000-token vocabulary, the processor's 16-pixel patches)
    with the text model, tower and projector shrunk to ``LFM3_TEXT`` and
    ``LFM3_VISION`` sizes. Without it: a word-level tokenizer
    (``D1LFM3_WORDS``, the codes and special tokens), the release's settings
    (``D1LFM3_SETTINGS``), its temperature and a processor for the tiny tower.
    """
    import shutil

    folder.mkdir(parents=True, exist_ok=True)
    if files_from is None:
        ids = write_d1lfm3_tokenizer(folder)
        text = {**LFM3_TEXT, "vocab_size": ids["vocab"], "pad_token_id": ids["<|pad|>"]}
        text |= {"bos_token_id": ids["<|startoftext|>"], "eos_token_id": ids["<|im_end|>"]}
        config = lfm3_vl_config(text) | D1LFM3_SETTINGS
        config |= {"image_token_id": ids["<|image|>"], "video_token_id": ids["<|video|>"]}
        config |= {
            "vision_start_token_id": ids["<|vision_start|>"],
            "vision_end_token_id": ids["<|vision_end|>"],
            "architectures": ["D1Model"],
        }
        calibration = {"default": 1.337398453966105, "temperatures": {}, "tables": {}}
        (folder / "calibration.json").write_text(json.dumps(calibration) + "\n")
        processor = {
            "image_processor": {
                "patch_size": LFM3_VISION["patch_size"],
                "merge_size": 2,
                "temporal_patch_size": 2,
                "size": {"longest_edge": 16777216, "shortest_edge": 1024},
                "image_mean": [0.5, 0.5, 0.5],
                "image_std": [0.5, 0.5, 0.5],
                "rescale_factor": 1 / 255,
            }
        }
        (folder / "processor_config.json").write_text(json.dumps(processor) + "\n")
        (folder / "LICENSE").write_text("test licence\n")
        return write_lfm3_vl(folder, seed=seed, config=config)
    for name in D1LFM3_FILES:
        shutil.copy(Path(files_from) / name, folder / name)
    config = json.loads((Path(files_from) / "config.json").read_text())
    release = config["text_config"]
    keep = ("vocab_size", "pad_token_id", "bos_token_id", "eos_token_id", "max_position_embeddings")
    config["text_config"] = {**LFM3_TEXT, **{key: release[key] for key in keep if key in release}}
    config["vision_config"] = {**LFM3_VISION, "patch_size": config["vision_config"]["patch_size"]}
    config["projector_hidden_size"] = 48
    return write_lfm3_vl(folder, seed=seed, config=config)
