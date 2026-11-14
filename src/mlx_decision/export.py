"""A LoRA-fitted model as a folder that answers without its base (``convert`` on a fitted model).

The fit's adapters are fused into a copy of the base's weights, quantized
as asked or kept as stored: ``weights/``, a plain model folder of the
base's family. Beside it go the fit's other parts: the readout rows and
biases, the closing calibration and Clef's head (``fit.safetensors``), the
fit's report, and a marker whose base is that folder, named by a relative
path so the export moves as one, and whose ``export`` names the fit and the
base it came from. The export is so a fitted model itself: what is left of
the fit (``readout`` or ``head``, then ``calibrate``) on the fused weights.
"""

import json
import shutil
from collections.abc import Callable
from pathlib import Path

import mlx.core as mx

from .adapters import fused_weight, read_adapters
from .events import Cancelled
from .fitted import (
    FIT_FILE,
    REPORT_FILE,
    FittedFolder,
    fingerprint,
    is_embedded,
    read_fit,
    write_files,
)
from .memory import read_header
from .registry import resolve

# The folder inside an export that holds the fused model.
WEIGHTS = "weights"
# Stored tensors that are not the text model's (the LFM-VL releases' names).
NOT_TEXT = ("model.vision_tower.", "model.multi_modal_projector.")


def check_exportable(folder: FittedFolder) -> None:
    """``ValueError`` saying why, unless ``folder`` is a LoRA fit."""
    name = folder.path.resolve().name
    if "lora" in folder.kinds:
        return
    if is_embedded(folder.marker["base"]):
        raise ValueError(
            f"{name} is an export already: its adapters are fused into its weights "
            f"({folder.base}); convert that folder to quantize it another way"
        )
    kinds = ", then ".join(folder.kinds) or "nothing"
    raise ValueError(
        f"{name} was fitted with {kinds}: only a lora fit changes its base's weights, so "
        "there is nothing to fuse (it answers on its base as that is; for a quantized "
        "fitted model, convert the base and fit the copy)"
    )


def export_fitted(
    folder: FittedFolder,
    output: Path,
    *,
    on_step: Callable[[int, int], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
    **options,
) -> None:
    """Write the export of the LoRA fit ``folder`` into ``output`` (made here).

    ``options`` are the family converter's (``bits``, ``group_size``,
    ``quantize_output_embeddings``, or ``target_bits`` and ``progress``). A
    family without a converter (d1 LFM3, d1) is exported as stored: its
    weights with the adapters fused, quantizing refused.
    """
    check_exportable(folder)
    family = folder.family
    fit_file = folder.path / FIT_FILE
    reference = folder.marker["base"]
    source = reference.get("repo_id") or folder.base.resolve().name
    output.mkdir(parents=True, exist_ok=True)
    weights = output / WEIGHTS
    if family.converter is not None:
        revision = {"revision": reference["revision"]} if reference.get("revision") else {}
        resolve(family.converter)(
            folder.base,
            weights,
            source=source,
            fit_weights=fit_file,
            on_step=on_step,
            cancelled=cancelled,
            **revision,
            **options,
        )
    else:
        if options.get("bits") is not None or options.get("target_bits") is not None:
            raise ValueError(
                f"{family.name} models cannot be quantized: export without -q, --bits or "
                "--target-bits (the fused weights are written as they are stored)"
            )
        fuse_copy(folder.base, weights, fit_file, on_step=on_step, cancelled=cancelled)

    fit = read_fit(folder.path, folder.marker)
    head = {
        name: value for name, value in mx.load(str(fit_file)).items() if name.startswith("head.")
    }
    # What is left of the fit on the fused weights.
    trained = ["head"] if head else ["readout"] if fit.readouts else []
    origin = {
        "fit": folder.path.resolve().name,
        "kinds": folder.kinds,
        "base": dict(reference),
        "fingerprint": folder.marker.get("fingerprint"),
    }
    if "lora" in fit.meta:
        origin["lora"] = fit.meta.pop("lora")
    fit.kinds = trained + [kind for kind in fit.kinds if kind == "calibrate"]
    report = None
    if (folder.path / REPORT_FILE).exists():
        report = json.loads((folder.path / REPORT_FILE).read_text())
    write_files(
        output,
        family=family.name,
        base={"path": WEIGHTS},
        base_fingerprint=fingerprint(weights),
        fit=fit,
        tensors=head,
        report=report,
        extra={"export": origin},
    )


def fuse_copy(
    base: Path,
    output: Path,
    fit_weights: Path,
    *,
    on_step: Callable[[int, int], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> None:
    """A copy of the model folder ``base`` with a LoRA fit's adapters fused into
    its weights: every file as it is, the adapted projections' tensors in the
    weight files with their update added (names, dtypes and metadata kept).
    ``on_step(done, total)`` hears each tensor; ``Cancelled`` between them once
    ``cancelled()`` is true."""
    pairs, scale = read_adapters(fit_weights)
    if not pairs:
        raise ValueError(f"{fit_weights}: holds no adapters to fuse")
    files = sorted(base.glob("model*.safetensors"))
    names = {file: list(read_header(file)) for file in files}
    # The stored tensor of each adapted layer: the text model's ``<...><layer>.weight``.
    adapted: dict[tuple[Path, str], str] = {}
    for layer in pairs:
        found = [
            (file, name)
            for file, stored in names.items()
            for name in stored
            if (name == f"{layer}.weight" or name.endswith(f".{layer}.weight"))
            and not name.startswith(NOT_TEXT)
        ]
        if len(found) != 1:
            raise ValueError(
                f"{fit_weights}: its adapters do not fit {base.name} "
                f"({len(found)} of its weights are {layer})"
            )
        adapted[found[0]] = layer
    output.mkdir(parents=True)
    for item in sorted(base.iterdir()):
        if item.name.startswith(".") or item in files:
            continue
        if item.is_dir():
            shutil.copytree(item, output / item.name)
        else:
            shutil.copy2(item, output / item.name)
    total = sum(map(len, names.values()))
    done = 0
    for file in files:
        tensors, metadata = mx.load(str(file), return_metadata=True)
        for name in names[file]:
            if cancelled is not None and cancelled():
                raise Cancelled()
            layer = adapted.get((file, name))
            if layer is not None:
                a, b = pairs[layer]
                if tensors[name].shape != (b.shape[1], a.shape[0]):
                    raise ValueError(f"{fit_weights}: the adapter for {layer} has other shapes")
                tensors[name] = fused_weight(tensors[name], a, b, scale)
            done += 1
            if on_step is not None:
                on_step(done, total)
        mx.save_safetensors(str(output / file.name), tensors, metadata=metadata)
        del tensors
