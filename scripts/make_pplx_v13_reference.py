"""Run pplx-decider v1.3's own code on the parity set and store token ids and tiny-model answers.

usage: python scripts/make_pplx_v13_reference.py [--only ID,ID]
       python scripts/make_pplx_v13_reference.py --model FOLDER [--max-tokens N]

For pplx-decider-v1.3 (27B) and pplx-decider-flash-v1.3, which share the
request format version 4 (`joint-chunked-readout-v1`) and its default
`separate` layout: one sequence per question, the request's context (the
system turn and the open user turn with the images and the state, then the
separator) followed by that question's chunk and its marker. The requests
are tests/parity/requests.json, tests/parity/marker/requests.json,
tests/parity/pplx/v1.2-requests.json and tests/parity/pplx/v1.3-requests.json.
Needs torch, torchvision, transformers and Pillow (not dependencies of the
package); both releases' small files are fetched into the Hugging Face cache
at the pinned revisions (no weights, no Locate adapter). The release's code
is imported from the flash release's `source/src` (both ship the same code).

Each request is sent whole, as the release's `Decider` takes it, parsed by
mlx-decision first (a request the wire format refuses is recorded as
refused). The release's `Encoder.plan(request, limit, "separate")` makes
the sequences at the input limit: 32,768 tokens (the release's default), or
the case's `max_input_tokens`. Two tiny random models (tests/tiny_models.py,
`write_pplx(joint=..., version="1.3")`) in the shapes of the two releases,
with their tokenizer, processor and configs, are run by the release's
`reference_logits` on the CPU in float32 (as its code does off CUDA), one
sequence at a time (the release's batches pad on the left, which moves its
own numbers slightly).

Writes tests/parity/pplx/reference-v1.3.json with, per request: the
context (token count, SHA-256 of its ids, image grids, and the ids
themselves when at most 2,048 tokens), the sequences (question id, token
count, SHA-256 of the whole sequence's ids, the marker position, and the
question's own ids after the context when the sequence has at most 2,048
tokens) and the usage the release reports,
or the release's refusal; and, when every sequence is that short, each
shape's raw readout logits and probabilities per question. Existing
entries are kept, so a run can be continued with --only.

With --model (a release folder of pplx-decider-flash-v1.3 with its
weights), the release's `Decider` runs the real weights instead, on MPS,
loaded in bf16 with its readout in bf16 (as its code runs on CUDA; off
CUDA it would load float32), on every request whose sequences all have at
most --max-tokens tokens (default 4,096). Writes
tests/parity/pplx/reference-flash-v1.3-bf16.json after every request, so an
interrupted run continues where it stopped.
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
RELEASES = {
    "27b": ("perplexity-ai/pplx-decider-v1.3", "1e8da83870a39a7213293b152d895c69ca8182e1"),
    "flash": ("perplexity-ai/pplx-decider-flash-v1.3", "3df8d577c17facbdc995536bfb65785f1582a1e6"),
}
# The weights and the Locate adapter (half a gigabyte for flash) stay on the Hub.
IGNORE = ["model-*.safetensors", "locate-span/*.safetensors"]
MAX_INPUT_TOKENS = 32768
TINY_TOKENS = 2048
SEED = 0


def parity_set() -> list[dict]:
    cases = json.loads((PARITY / "requests.json").read_text())
    cases += json.loads((PARITY / "marker" / "requests.json").read_text())
    cases += json.loads((PARITY / "pplx" / "v1.2-requests.json").read_text())
    return cases + json.loads((PARITY / "pplx" / "v1.3-requests.json").read_text())


def dump(data: dict) -> str:
    """JSON with one level per line, but lists of numbers on one line."""
    text = json.dumps(data, indent=1, ensure_ascii=False)
    return re.sub(r"\[[-0-9.e,\s]+\]", lambda m: re.sub(r"\s+", "", m[0]).replace(",", ", "), text)


def ids_digest(ids: list[int]) -> str:
    return hashlib.sha256(json.dumps(ids).encode()).hexdigest()


def fetch(repo_id: str, revision: str) -> Path:
    import os

    from dotenv import load_dotenv
    from huggingface_hub import snapshot_download

    load_dotenv(ROOT / ".env")
    return Path(
        snapshot_download(
            repo_id,
            revision=revision,
            ignore_patterns=IGNORE,
            token=os.environ.get("HF_TOKEN"),
        )
    )


def sequence_record(sequence, full: bool = True) -> dict:
    """One question's sequence; with ``full`` its own ids after the context
    (the context, the same in every sequence of a request, is stored once)."""
    ids = sequence.input_ids.tolist()
    (question,) = sequence.keys
    record = {"question": question, "tokens": len(ids), "ids_sha256": ids_digest(ids)}
    if full:
        record["marker"] = int(sequence.markers[0])
        if len(ids) <= TINY_TOKENS:
            record["question_ids"] = ids[sequence.context_length :]
    return record


def context_record(sequences) -> dict:
    """The request's context: template, images, state and separator."""
    first = sequences[0]
    ids = first.input_ids[: first.context_length].tolist()
    assert all(s.input_ids[: s.context_length].tolist() == ids for s in sequences)
    record = {"tokens": len(ids), "ids_sha256": ids_digest(ids)}
    if first.image_grid_thw is not None:
        record["image_grids"] = first.image_grid_thw.tolist()
    if len(ids) <= TINY_TOKENS:
        record["ids"] = ids
    return record


def request_body(case: dict, parse_request, open_image) -> dict:
    """The request as the release takes it, from mlx-decision's parse (raises if refused)."""
    parsed = parse_request({"state": case["state"], "questions": case["questions"]})
    return {
        "state": case["state"],
        "questions": {qid: q.model_dump() for qid, q in parsed.questions.items()},
        "images": [open_image(spec) for spec in case.get("images", [])],
    }


def answers_of(decider, sequences, torch) -> dict:
    """Each question's raw logits and probabilities, one sequence at a time."""
    answers = {}
    for sequence in sequences:
        (rows,) = decider.reference_logits([sequence])
        for key, logits in zip(sequence.keys, rows, strict=True):
            values = torch.tensor(logits, dtype=torch.float32)
            probabilities = (values / decider.temperature).softmax(-1)
            answers[key] = {"logits": logits, "probabilities": probabilities.tolist()}
    return answers


def real_reference(args) -> None:
    """The release's code on the real flash weights (bf16, MPS)."""
    import torch
    import transformers

    sys.path.insert(0, str(PARITY))
    from parity_images import open_image

    from mlx_decision.errors import DecisionError
    from mlx_decision.types import parse_request

    torch.set_grad_enabled(False)
    release = args.model.resolve()
    sys.path.insert(0, str(release / "source" / "src"))
    from pplx_decider import LengthError, RequestError
    from pplx_decider import model as code

    def bf16_backbone(checkpoint, config, dtype):
        # The release's loader, straight onto the GPU in bf16: loading on the
        # CPU first would hold two copies of the weights for a moment.
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Model

        model_type = code.load_json(checkpoint / "config.json").get("model_type")
        assert model_type == config.get("model_type", model_type) == "qwen3_5", model_type
        return Qwen3_5Model.from_pretrained(
            str(checkpoint), dtype=torch.bfloat16, attn_implementation="sdpa", device_map="mps"
        )

    code._backbone = bf16_backbone
    decider = code.Decider(release, device="mps", max_length=None)
    decider.readout.to(torch.bfloat16)
    out = args.out or PARITY / "pplx" / "reference-flash-v1.3-bf16.json"
    results = json.loads(out.read_text())["results"] if out.exists() else {}
    meta = {
        "release": {"repo_id": RELEASES["flash"][0], "revision": RELEASES["flash"][1]},
        "temperature": decider.temperature,
        "max_input_tokens": MAX_INPUT_TOKENS,
        "max_tokens": args.max_tokens,
        "device": "mps",
        "dtype": str(next(decider.backbone.parameters()).dtype),
        "readout_dtype": str(decider.readout.weight.dtype),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
    }
    cases = parity_set()
    if args.only:
        wanted = set(args.only.split(","))
        cases = [c for c in cases if c["id"] in wanted]
    for case in cases:
        if case["id"] in results:
            continue
        try:
            request = request_body(case, parse_request, open_image)
        except DecisionError:
            continue
        limit = case.get("max_input_tokens", MAX_INPUT_TOKENS)
        try:
            sequences = decider.encoder.plan(request, limit, "separate")
        except (LengthError, RequestError, ValueError):
            continue
        if any(s.length > args.max_tokens for s in sequences):
            continue
        start = time.perf_counter()
        answers = answers_of(decider, sequences, torch)
        torch.mps.empty_cache()
        results[case["id"]] = {
            "sequences": [sequence_record(s, full=False) for s in sequences],
            "answers": answers,
        }
        out.write_text(dump({"meta": meta, "results": results}) + "\n")
        print(f"{case['id']}: {time.perf_counter() - start:.1f} s", flush=True)
    print(f"{len(results)} results in {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", help="comma-separated request ids")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--model", type=Path, help="flash release folder: run its real weights")
    parser.add_argument("--max-tokens", type=int, default=4096, help="with --model: longest one")
    args = parser.parse_args()
    if args.model:
        real_reference(args)
        return
    args.out = args.out or PARITY / "pplx" / "reference-v1.3.json"
    import torch
    import transformers

    sys.path.insert(0, str(ROOT / "tests"))
    sys.path.insert(0, str(PARITY))
    from parity_images import open_image

    from mlx_decision.errors import DecisionError
    from mlx_decision.types import parse_request
    from tiny_models import write_pplx

    torch.set_grad_enabled(False)
    releases = {shape: fetch(*RELEASES[shape]) for shape in RELEASES}
    sys.path.insert(0, str(releases["flash"] / "source" / "src"))
    from pplx_decider import Decider, LengthError, RequestError

    existing = json.loads(args.out.read_text())["results"] if args.out.exists() else {}
    cases = parity_set()
    if args.only:
        wanted = set(args.only.split(","))
        cases = [c for c in cases if c["id"] in wanted]

    results = dict(existing)
    with tempfile.TemporaryDirectory() as folder:
        deciders = {}
        for shape, release in releases.items():
            tiny = write_pplx(
                Path(folder) / shape, seed=SEED, files_from=release, joint=shape, version="1.3"
            )
            deciders[shape] = Decider(tiny, device="cpu", max_length=None)
        encoder = deciders["flash"].encoder
        escapes = encoder._escapes
        assert escapes == deciders["27b"].encoder._escapes
        for case in cases:
            start = time.perf_counter()
            limit = case.get("max_input_tokens", MAX_INPUT_TOKENS)
            try:
                request = request_body(case, parse_request, open_image)
            except DecisionError as error:
                results[case["id"]] = {"refused": str(error)}
                print(f"{case['id']}: refused by the wire format", flush=True)
                continue
            try:
                # Both releases' chat templates and system prompts are the same.
                assert encoder.context_text(request) == deciders["27b"].encoder.context_text(
                    request
                )
                sequences = encoder.plan(request, limit, "separate")
            except (LengthError, RequestError, ValueError) as error:
                results[case["id"]] = {
                    "limit": limit,
                    "refused": str(error),
                    "error": type(error).__name__,
                }
                print(f"{case['id']}: refused by the release ({type(error).__name__})", flush=True)
                continue
            result = {
                "limit": limit,
                "context": context_record(sequences),
                "sequences": [sequence_record(s) for s in sequences],
                "input_tokens": sum(s.length for s in sequences),
            }
            if all(s.length <= TINY_TOKENS for s in sequences):
                result["answers"] = {
                    shape: answers_of(decider, sequences, torch)
                    for shape, decider in deciders.items()
                }
            results[case["id"]] = result
            print(f"{case['id']}: {time.perf_counter() - start:.1f} s", flush=True)
        decider = deciders["flash"]
        meta = {
            "releases": {
                shape: {"repo_id": repo, "revision": revision}
                for shape, (repo, revision) in RELEASES.items()
            },
            "seed": SEED,
            "temperatures": {shape: d.temperature for shape, d in deciders.items()},
            "max_input_tokens": MAX_INPUT_TOKENS,
            "tiny_tokens": TINY_TOKENS,
            "escapes": sorted(escapes),
            "marker_id": encoder.marker_id,
            "separator_id": encoder.separator_id,
            "max_pixels": decider.max_pixels,
            "device": "cpu",
            "dtype": str(next(decider.backbone.parameters()).dtype),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(dump({"meta": meta, "results": results}) + "\n")
    print(f"wrote {len(results)} results to {args.out}")


if __name__ == "__main__":
    main()
