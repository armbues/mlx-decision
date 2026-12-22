"""Write a decision model on Qwen3.5 (Clef, pplx, d3, GLiDE, Base Labs, H2O-Lightning)
or on another backbone of the same shape (Nemotron's Ministral 3) as MLX.

The backbone is optionally quantized, uniformly or in mixed precision, a
LoRA fit's adapters fused into it first when given (the export of a fitted
model, ``export``); the family's own files (Clef's joint schema head, the letter readout of pplx,
d3 and GLiDE, Base Labs' readout settings, H2O-Lightning's serve config) are
copied as released. The vision
tower, when the release has one, is kept in its stored precision (bf16): it
is small next to the text model and not worth the risk.
"""

import json
import shutil
from collections.abc import Callable, Iterable
from pathlib import Path

import mlx.core as mx

from ..backbones.qwen3_5.load import (
    convert_text_weights,
    has_vision_weights,
    keeping_vision_weights,
    output_embeddings_path,
    quantizable_layers,
    quantize_text_model,
    read_vision_weights,
    save_text_model,
    source_shards,
    vision_shards,
    write_vision_weights,
)
from ..calibration import calibration_requests
from ..mixed import (
    allocate,
    average_bits,
    base_bits,
    group_units,
    measure_sensitivity,
)
from ..registry import MARKER_FILE
from ..types import parse_request

FORMAT_VERSION = 1
SENSITIVITY_FILE = "quantization_sensitivity.json"
CALIBRATION = "builtin-1"


def convert_qwen(
    family: str,
    copied: Iterable[str],
    load_for_sweep: Callable[[Path], object] | None,
    path: Path,
    output: Path,
    source: str,
    bits: int | None = None,
    group_size: int = 64,
    quantize_output_embeddings: bool = True,
    target_bits: float | None = None,
    progress: Callable[[int, int, object, float], None] | None = None,
    shards: Iterable[Path] | None = None,
    revision: str | None = None,
    lm_head: bool = True,
    on_step: Callable[[int, int], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
    fit_weights: Path | None = None,
    build: Callable[[dict], object] | None = None,
) -> None:
    """Convert; ``target_bits`` switches to mixed precision (``bits`` is then ignored).

    ``family`` goes into the marker, ``copied`` are the family's files taken
    as they are, ``load_for_sweep(path)`` loads the release as a backend whose
    answers the mixed-precision sweep compares (no prefix reuse); without it
    the family has no mixed precision. ``lm_head=False``: the release has no
    output embeddings (pplx, d3), so there are none to keep unquantized.

    Uniform and unquantized output is written one source shard at a time
    (``convert_text_weights``); mixed precision loads the whole model, since
    choosing the bits runs it. ``shards`` are the weight files in the order
    of the index (default: those in ``path``); a generator may fetch each one
    just before it is read and delete it after. ``revision`` is the Hub
    commit the weights came from, recorded in the marker. ``on_step(done,
    total)`` hears each tensor written and ``cancelled()`` stops the
    conversion between tensors (``Cancelled``); mixed precision reports and
    stops through ``progress`` instead. ``fit_weights`` is a LoRA fit's
    ``fit.safetensors``: its adapters are fused into the weights before
    anything is quantized (the mixed-precision sweep answers with them, and
    for Clef with the fit's head), and the marker's ``fused`` holds their
    rank and scale. ``build(config)`` makes the empty text model of a family
    that is not on Qwen3.5 (``convert_text_weights``).
    """
    if target_bits is not None and load_for_sweep is None:
        raise ValueError(f"{family} models have no mixed precision; use --bits")
    if not lm_head and not quantize_output_embeddings:
        raise ValueError(f"{family} models have no output embeddings to keep")
    config = json.loads((path / "config.json").read_text())
    if "quantization" in config:
        raise ValueError(f"{path} is already quantized; convert the original release")
    if shards is not None and target_bits is not None:
        raise ValueError("mixed precision needs the whole model; it cannot read shards in turn")
    vision = has_vision_weights(path)
    if not vision:
        config.pop("vision_config", None)
    vision_weights: dict[str, mx.array] = {}
    mixed = None
    fused = None
    if fit_weights is not None:
        changed, unused, fused = _fusing(Path(fit_weights))
    if target_bits is None:
        quantization = convert_text_weights(
            config,
            output,
            keeping_vision_weights(
                source_shards(path) if shards is None else shards,
                vision_shards(path) if vision else set(),
                vision_weights,
            ),
            bits,
            group_size,
            output_embeddings=quantize_output_embeddings,
            lm_head=lm_head,
            on_step=on_step,
            cancelled=cancelled,
            changed=changed if fused else None,
            build=build,
        )
        if fused and unused:
            raise ValueError(
                f"{fit_weights}: its adapters do not fit this model (none of its weights is "
                f"{sorted(unused)[0]})"
            )
        if quantization is not None:
            config["quantization"] = quantization
    else:
        backend = load_for_sweep(path)
        if fused:
            _apply_fit(backend, Path(fit_weights))
        backbone, mixed = _mixed_plan(
            backend, target_bits, group_size, quantize_output_embeddings, progress
        )
        bits = mixed["base_bits"]
        config["quantization"] = quantize_text_model(
            backbone,
            bits,
            group_size,
            output_embeddings=quantize_output_embeddings,
            layer_bits=mixed["layer_bits"],
        )
        mx.eval(backbone.parameters())
        save_text_model(backbone, output, config)
        del backbone
    if vision:
        # Copied as stored, without building the tower (which needs NumPy).
        # Mixed precision did not stream: read them from the folder.
        write_vision_weights(vision_weights or read_vision_weights(path), output)
    for name in copied:
        if (path / name).exists():
            shutil.copy2(path / name, output / name)
    marker = {
        "family": family,
        "format": FORMAT_VERSION,
        "source": source,
        **({"revision": revision} if revision else {}),
        "quantization": (
            {k: config["quantization"][k] for k in ("group_size", "bits", "mode")}
            if bits is not None
            else None
        ),
        **(
            {"quantized_output_embeddings": bits is not None and quantize_output_embeddings}
            if lm_head
            else {}
        ),
        "vision": vision,
        **({"fused": fused} if fused else {}),
    }
    if mixed:
        marker["mixed"] = {
            "target_bits": target_bits,
            "average_bits": mixed["report"]["average_bits"],
            "calibration": CALIBRATION,
        }
        (output / SENSITIVITY_FILE).write_text(json.dumps(mixed["report"], indent=2) + "\n")
    (output / MARKER_FILE).write_text(json.dumps(marker, indent=2) + "\n")


def _fusing(fit_weights: Path):
    """For a LoRA fit's ``fit.safetensors``: ``changed`` (``convert_text_weights``'s:
    the adapted projections' weights with their update added), the adapted
    layers it has not seen yet, and the adapters' rank and scale."""
    from ..adapters import fused_weight, read_adapters

    pairs, scale = read_adapters(fit_weights)
    if not pairs:
        raise ValueError(f"{fit_weights}: holds no adapters to fuse")
    unused = set(pairs)
    prefix = "language_model.model."

    def changed(name: str, value: mx.array) -> mx.array:
        layer = name.removeprefix(prefix).removesuffix(".weight")
        if not name.startswith(prefix) or not name.endswith(".weight") or layer not in unused:
            return value
        a, b = pairs[layer]
        if value.shape != (b.shape[1], a.shape[0]):
            raise ValueError(f"{fit_weights}: the adapter for {layer} has other shapes")
        unused.discard(layer)
        return fused_weight(value, a, b, scale)

    rank = next(iter(pairs.values()))[0].shape[1]
    return changed, unused, {"rank": rank, "scale": scale}


def _apply_fit(backend, fit_weights: Path) -> None:
    """A LoRA fit's adapters fused into a loaded backend's backbone, and its head
    (Clef) over the release's, so the mixed-precision sweep answers as the fit."""
    from .qwen import load_fit_adapters

    load_fit_adapters(backend.backbone, fit_weights)
    if hasattr(backend, "load_head") and any(
        name.startswith("head.") for name in mx.load(str(fit_weights))
    ):
        backend.load_head(fit_weights)


def _mixed_plan(backend, target_bits, group_size, quantize_output_embeddings, progress):
    """Measure sensitivity with the whole model, then choose bits per layer."""
    backbone = backend.backbone
    base = base_bits(target_bits)
    layers = quantizable_layers(backbone, group_size)
    if not quantize_output_embeddings:
        layers.pop(output_embeddings_path(backbone), None)
    units, small = group_units(layers)
    requests = [parse_request(request) for request in calibration_requests()]

    def evaluate() -> list[list[float]]:
        vectors = []
        for request in requests:
            for probabilities in backend.score(request).probabilities.values():
                vectors.append(list(probabilities.values()))
        return vectors

    sensitivity = measure_sensitivity(
        backbone, units, base, group_size, evaluate, progress=progress
    )
    unit_bits = allocate(units, sensitivity, base, target_bits)
    layer_bits = {path: unit_bits[unit.name] for unit in units for path in unit.layers}
    layer_bits.update(dict.fromkeys(small, 8))
    report = {
        "calibration": CALIBRATION,
        "base_bits": base,
        "target_bits": target_bits,
        "average_bits": round(average_bits(units, unit_bits), 3),
        "small_layers": {"bits": 8, "layers": small},
        "units": [
            {
                "name": unit.name,
                "params": unit.params,
                "sensitivity": sensitivity[unit.name],
                "bits": unit_bits[unit.name],
            }
            for unit in units
        ],
    }
    return backbone, {"base_bits": base, "layer_bits": layer_bits, "report": report}
