"""Run d3.1-nano's own runtime on the parity set: token ids, state blocks, tiny-model answers.

usage: python scripts/make_d31_reference.py [--release PATH] [--only ID,ID]
       python scripts/make_d31_reference.py --model PATH [--only ID,ID]

d3.1-nano reads each question in its own prompt, as d3 does, but with the
attention mode ``prefix_bidir``: the prompt's state block (every token up to
the end of the state text; a token straddling that end belongs to the
question) is read once per request, and each question's block continues
from it. The parity set is tests/parity/requests.json,
tests/parity/marker/requests.json, tests/parity/d3/requests.json and
tests/parity/d3/d3.1-requests.json (where the state block's end matters:
states ending in punctuation, whitespace or an emoji, an empty state, many
questions, images). Needs torch, torchvision, transformers and Pillow (not
dependencies of the package) and the release's small files: without
--release they are fetched into the Hugging Face cache at the pinned
revision (code, configs and tokenizer, about 25 MB; no weights). The
release's runtime (``d3_runtime.py``) is imported from that folder.

A tiny random model in the release layout (tests/tiny_models.py,
``write_d3`` with the release's small files; d3.1-nano's shape is
d3-nano's) is loaded with the release's ``D3`` on the CPU, its backbone in
float32 (the runtime loads bfloat16). Each request is prepared whole, as the
runtime serves it, and answered by its default path (``run``: the state
block once, then the question blocks on it). As a cross-check every
question is also answered by the runtime's reference path, its whole
prompt with the block mask (``logits`` / ``image_logits`` with the state
block); the two must agree to float precision. Questions are taken as
mlx-decision parses them; a request the wire format refuses is recorded as
refused, and so is a request or question the release refuses.

Writes tests/parity/d3/reference-d3.1.json with, per request: the state
block's token count and digest (its ids when the request is short), the
image grids, the input tokens the runtime counts, and per question the
prompt's token count and digest, its block's ids (when short), the option
count and the tiny model's probabilities from the default path. Existing
entries are kept, so a run can be continued with --only.

With --model (the release folder with its weights, at the pinned revision)
the real model runs instead, as the release runs it: its backbone in
bfloat16 on MPS (--device), its readout in float32, the default path. It
answers every request whose prompts are at most --max-tokens long and
writes tests/parity/d3/reference-d3.1-bf16.json (digests and
probabilities).
"""

import argparse
import hashlib
import json
import re
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PARITY = ROOT / "tests" / "parity"
REPO_ID = "vllm-sr/d3.1-nano"
REVISION = "2235850e24a41221d669e87578e87f845dd3388b"
RELEASE_FILES = ["*.json", "*.py", "*.jinja", "LICENSE", "NOTICE"]
TINY_TOKENS = 4096
# Longer, but the only requests with all 255 options.
TINY_ALSO = {"choice_255_options", "d31_255_options_with_others"}
SEED = 0
MEMORY_FRACTION = 0.7  # of the GPU's working set, on MPS
# The default and the reference path on the tiny model, float32 on the CPU.
PATHS_AGREE = 1e-4


def parity_set() -> list[dict]:
    cases = []
    for name in (
        "requests.json",
        "marker/requests.json",
        "d3/requests.json",
        "d3/d3.1-requests.json",
    ):
        cases += json.loads((PARITY / name).read_text())
    return cases


def dump(data: dict) -> str:
    """JSON with one level per line, but lists of numbers on one line."""
    text = json.dumps(data, indent=1)
    return re.sub(r"\[[-0-9.e,\s]+\]", lambda m: re.sub(r"\s+", "", m[0]).replace(",", ", "), text)


def ids_digest(ids: list[int]) -> str:
    return hashlib.sha256(json.dumps(ids).encode()).hexdigest()


def fetch_release() -> Path:
    import os

    from dotenv import load_dotenv
    from huggingface_hub import snapshot_download

    load_dotenv(ROOT / ".env")
    return Path(
        snapshot_download(
            REPO_ID,
            revision=REVISION,
            allow_patterns=RELEASE_FILES,
            token=os.environ.get("HF_TOKEN"),
        )
    )


class Reference:
    """The release's runtime for the model in ``folder``.

    ``real``: the release's own weights in bfloat16 on ``device``; otherwise
    the tiny model in float32 on the CPU.
    """

    def __init__(self, release: Path, folder: Path, real: bool = False, device: str = "cpu"):
        sys.path.insert(0, str(release))
        import d3_runtime
        import torch

        self.torch = torch
        self.real = real
        if real:
            self.runtime = d3_runtime.D3(folder, device=device)
        else:
            stock = d3_runtime.backbone_class

            def float32_backbone(kind):
                class Backbone(stock(kind)):
                    @classmethod
                    def from_pretrained(cls, *args, **kwargs):
                        return super().from_pretrained(*args, **{**kwargs, "dtype": torch.float32})

                return Backbone

            d3_runtime.backbone_class = float32_backbone
            self.runtime = d3_runtime.D3(folder, device="cpu")
        if self.runtime.attention_mode != "prefix_bidir" or self.runtime.state_once is None:
            raise SystemExit("not a prefix_bidir runtime on its state-once path")

    def prompt_ids(self, prepared, key: str) -> list[int]:
        """A question's whole prompt, images expanded as the processor does."""
        if prepared.images:
            text = prepared.texts[key]
            encoded = self.runtime.processor(
                text=[text], images=list(prepared.images), return_tensors="pt"
            )
            return encoded["input_ids"][0].tolist()
        return list(prepared.sequences[key])

    def reference_path(self, prepared, key: str) -> list[float]:
        """One question's probabilities from its whole prompt with the block mask."""
        runtime = self.runtime
        count = len(prepared.questions[key].keys)
        state = prepared.states[key]
        if prepared.images:
            length = prepared.lengths[key]
            logits = runtime.image_logits(
                [prepared.texts[key]], prepared.images, [count], length, [length], [state]
            )
        else:
            logits = runtime.logits([prepared.sequences[key]], [count], [state])
        values = (logits[0, :count] / runtime.temperature).softmax(-1)
        return values.float().tolist()

    def request(self, case_id: str, state, questions: dict, images: list, limit: int) -> dict:
        runtime = self.runtime
        try:
            prepared = runtime.prepare(state, questions, images or None)
        except ValueError as error:
            return {"refused": str(error)}
        result: dict = {}
        found = {}
        for key in prepared.keys:
            if key in prepared.errors:
                found[key] = {"refused": prepared.errors[key]["message"]}
                continue
            ids = self.prompt_ids(prepared, key)
            found[key] = {
                "tokens": len(ids),
                "ids_sha256": ids_digest(ids),
                "options": len(prepared.questions[key].keys),
                "ids": ids,
            }
        runnable = prepared.runnable
        if runnable:
            sizes = {prepared.states[k] for k in runnable}
            assert len(sizes) == 1, sizes
            (size,) = sizes
            first = found[runnable[0]]["ids"][:size]
            assert all(found[k]["ids"][:size] == first for k in runnable)
            result["state_tokens"] = size
            result["state_sha256"] = ids_digest(first)
            if prepared.images:
                encoded = runtime.processor(
                    text=[prepared.texts[runnable[0]]],
                    images=list(prepared.images),
                    return_tensors="pt",
                )
                result["image_grids"] = encoded["image_grid_thw"].tolist()
        longest = max((found[k]["tokens"] for k in runnable), default=0)
        answer = runnable and (self.real or longest <= limit or case_id in TINY_ALSO)
        short = longest <= TINY_TOKENS and not self.real
        if short and runnable:
            result["state_ids"] = first
        for key in runnable:
            ids = found[key].pop("ids")
            if short:
                found[key]["block_ids"] = ids[size:]
        for entry in found.values():
            entry.pop("ids", None)
        if answer:
            probabilities, tokens = runtime.run(prepared)
            result["input_tokens"] = tokens
            assert tokens == size + sum(found[k]["tokens"] - size for k in runnable)
            for key in runnable:
                found[key]["probabilities"] = probabilities[key]
            if not self.real:
                worst = 0.0
                for key in runnable:
                    reference = self.reference_path(prepared, key)
                    worst = max(
                        worst,
                        max(abs(a - b) for a, b in zip(reference, probabilities[key], strict=True)),
                    )
                assert worst < PATHS_AGREE, f"{case_id}: the two paths differ by {worst:.2e}"
                result["paths_max_difference"] = worst
        result["questions"] = found
        return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--release", type=Path, help="release folder (default: fetch)")
    parser.add_argument("--model", type=Path, help="run the real model in this release folder")
    parser.add_argument("--device", default="mps", help="device for --model (default: mps)")
    parser.add_argument("--max-tokens", type=int, default=4096, help="with --model: longest prompt")
    parser.add_argument("--only", help="comma-separated request ids")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    name = "reference-d3.1-bf16.json" if args.model else "reference-d3.1.json"
    args.out = args.out or PARITY / "d3" / name
    import torch
    import transformers

    sys.path.insert(0, str(ROOT / "tests"))
    sys.path.insert(0, str(PARITY))
    from parity_images import open_image

    from mlx_decision.errors import DecisionError
    from mlx_decision.types import parse_request
    from tiny_models import write_d3

    torch.set_grad_enabled(False)
    if args.model and args.device == "mps":
        torch.mps.set_per_process_memory_fraction(MEMORY_FRACTION)
    release = (args.model or args.release or fetch_release()).resolve()
    existing = json.loads(args.out.read_text())["results"] if args.out.exists() else {}
    cases = parity_set()
    if args.only:
        wanted = set(args.only.split(","))
        cases = [c for c in cases if c["id"] in wanted]

    results = dict(existing)
    with tempfile.TemporaryDirectory() as folder:
        if args.model:
            reference = Reference(release, release, real=True, device=args.device)
            limit = args.max_tokens
        else:
            tiny = write_d3(Path(folder), seed=SEED, files_from=release)
            reference = Reference(release, tiny)
            limit = TINY_TOKENS
        for case in cases:
            start = time.perf_counter()
            try:
                request = parse_request({"state": case["state"], "questions": case["questions"]})
            except DecisionError as error:
                if not args.model:
                    results[case["id"]] = {"refused": str(error)}
                continue
            images = [open_image(spec) for spec in case.get("images", [])]
            questions = {qid: q.model_dump() for qid, q in request.questions.items()}
            result = reference.request(case["id"], case["state"], questions, images, limit)
            if args.model and "input_tokens" not in result:
                continue
            results[case["id"]] = result
            print(f"{case['id']}: {time.perf_counter() - start:.1f} s", flush=True)
        runtime = reference.runtime
        meta = {
            "repo_id": REPO_ID,
            "revision": REVISION,
            **({"model": "release", "max_tokens": limit} if args.model else {"seed": SEED}),
            "temperature": runtime.temperature,
            "attention_mode": runtime.attention_mode,
            "path": "state-once",
            **({} if args.model else {"tiny_tokens": TINY_TOKENS}),
            "device": str(runtime.device),
            "dtype": str(next(runtime.backbone.parameters()).dtype),
            "readout_dtype": runtime.readout_dtype,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(dump({"meta": meta, "results": results}) + "\n")
    print(f"wrote {len(results)} results to {args.out}")


if __name__ == "__main__":
    main()
